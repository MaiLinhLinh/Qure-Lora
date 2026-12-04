"""Shared helpers: config, model construction, evaluation, checkpoints."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from model import Option2Model, build_backbone, caption_processor, setup_third_party

FUSION_KEYS = ("topk", "score_dim", "mlp_hidden", "num_heads", "dropout",
               "rare_boost", "rare_gamma", "rare_eta", "rare_momentum", "rare_warmup_steps")


def load_config(path, overrides: dict):
    with open(path, encoding="utf-8") as stream:
        config = json.load(stream)
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    for key in ("fashioniq_root", "blip2_checkpoint", "clip_checkpoint"):
        if not config.get(key):
            raise ValueError(f"Config value '{key}' is required (set it in the JSON or on the command line)")
    return config


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config, device):
    base = build_backbone(config["blip2_checkpoint"], config["clip_checkpoint"],
                          vit_precision=config.get("vit_precision", "fp16"),
                          max_txt_len=config["max_txt_len"], hf_cache=config.get("hf_cache"))
    fusion_kwargs = {key: config[key] for key in FUSION_KEYS if key in config}
    model = Option2Model(base, max_txt_len=config["max_txt_len"], summary=config.get("summary", "qformer"),
                         **fusion_kwargs)
    return model.to(device)


def image_transform(config):
    setup_third_party()
    from data.utils import targetpad_transform  # official QuRe transform (third_party)
    return targetpad_transform(config["target_ratio"], config["image_size"])


def parameter_summary(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fusion = sum(p.numel() for p in model.fusion.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable,
            "fusion_parameters": fusion, "trainable_backbone_parameters": trainable - fusion}


@torch.no_grad()
def evaluate(model, loaders, text_processor, device, amp: bool):
    """QuRe FashionIQ protocol: rank the validation gallery, report R@10/R@50."""
    model.eval()
    metrics, r10s, r50s = {}, [], []
    autocast = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda")
    for dress_type, pair in loaders.items():
        gallery, names = [], []
        for images, batch_names in tqdm(pair["gallery"], desc=f"{dress_type} gallery", leave=False):
            with autocast:
                gallery.append(model.target_features(images.to(device, non_blocking=True)).float())
            names.extend(batch_names)
        gallery = torch.cat(gallery)
        queries, targets = [], []
        for references, captions, batch_targets in tqdm(pair["queries"], desc=f"{dress_type} queries", leave=False):
            captions = [text_processor(c) for c in captions]
            with autocast:
                queries.append(model.query_features(references.to(device, non_blocking=True), captions).float())
            targets.extend(batch_targets)
        queries = torch.cat(queries)
        order = model.score(queries, gallery).argsort(dim=-1, descending=True).cpu().numpy()
        labels = np.asarray(names)[order] == np.asarray(targets)[:, None]
        if not np.all(labels.sum(axis=1) == 1):
            raise RuntimeError(f"Every query needs exactly one target in the {dress_type} gallery")
        r10 = float(labels[:, :10].any(axis=1).mean() * 100)
        r50 = float(labels[:, :50].any(axis=1).mean() * 100)
        metrics[f"fashionIQ_{dress_type}_recall@10"] = r10
        metrics[f"fashionIQ_{dress_type}_recall@50"] = r50
        r10s.append(r10)
        r50s.append(r50)
    metrics["average_recall_at10"] = float(np.mean(r10s))
    metrics["average_recall_at50"] = float(np.mean(r50s))
    metrics["average_recall"] = (metrics["average_recall_at10"] + metrics["average_recall_at50"]) / 2
    model.train()
    return metrics


def cosine_factor(epoch: int, max_epochs: int, min_ratio: float):
    """QuRe per-epoch cosine: init_lr -> min_lr over the run."""
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * epoch / max_epochs))


def trainable_state(model):
    state = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    for name, buffer in model.fusion.named_buffers():
        state[f"fusion.{name}"] = buffer.detach().cpu()
    return state


def load_trainable_state(model, state):
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys[:5]}")
    params = dict(model.named_parameters())
    missing_trainable = [k for k in result.missing_keys if k in params and params[k].requires_grad]
    if missing_trainable:
        raise RuntimeError(f"Checkpoint misses trainable weights: {missing_trainable[:5]}")


def caption_fn():
    return caption_processor()


def save_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

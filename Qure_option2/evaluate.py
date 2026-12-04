"""Evaluate a trained Option 2 checkpoint on FashionIQ validation."""

from __future__ import annotations

import argparse
import json

import torch

import engine
from fiq_data import make_validation_loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="best.pt or last.pt written by train.py")
    parser.add_argument("--fashioniq-root", dest="fashioniq_root")
    parser.add_argument("--blip2-checkpoint", dest="blip2_checkpoint")
    parser.add_argument("--clip-checkpoint", dest="clip_checkpoint")
    parser.add_argument("--hf-cache", dest="hf_cache")
    parser.add_argument("--device", default=None)
    parser.add_argument("--val-query-limit", dest="val_query_limit", type=int)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    for key in ("fashioniq_root", "blip2_checkpoint", "clip_checkpoint", "hf_cache", "val_query_limit"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(config.get("amp", True)) and device.type == "cuda"

    model = engine.build_model(config, device)
    engine.load_trainable_state(model, state["model"])
    loaders = make_validation_loaders(config["fashioniq_root"], engine.image_transform(config),
                                      config["eval_batch_size"], config["num_workers"],
                                      query_limit=config.get("val_query_limit"))
    metrics = engine.evaluate(model, loaders, engine.caption_fn(), device, amp)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

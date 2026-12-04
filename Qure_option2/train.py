"""Train Option 2 on FashionIQ (positive triplets, in-batch InfoNCE)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

import engine
from fiq_data import make_train_loader, make_validation_loaders


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/option2.json")
    parser.add_argument("--fashioniq-root", dest="fashioniq_root")
    parser.add_argument("--blip2-checkpoint", dest="blip2_checkpoint")
    parser.add_argument("--clip-checkpoint", dest="clip_checkpoint")
    parser.add_argument("--hf-cache", dest="hf_cache")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: cuda if available)")
    parser.add_argument("--resume", default=None, help="path to last.pt")
    parser.add_argument("--max-steps", dest="max_steps", type=int, help="stop each epoch after N steps (smoke test)")
    parser.add_argument("--train-limit", dest="train_limit", type=int, help="use only N train triplets (smoke test)")
    parser.add_argument("--val-query-limit", dest="val_query_limit", type=int,
                        help="use only N validation queries per category (smoke test)")
    return parser.parse_args()


def selection_summary(counts: torch.Tensor):
    probs = counts / counts.sum().clamp_min(1)
    entropy = float(-(probs[probs > 0] * probs[probs > 0].log()).sum())
    top = counts.argsort(descending=True)[:5].tolist()
    return {"selected_token_entropy": entropy, "most_selected_tokens": top}


def main():
    args = parse_args()
    overrides = {k: getattr(args, k) for k in ("fashioniq_root", "blip2_checkpoint", "clip_checkpoint",
                                               "hf_cache", "output_dir", "max_steps", "train_limit",
                                               "val_query_limit")}
    config = engine.load_config(args.config, overrides)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(config.get("amp", True)) and device.type == "cuda"
    engine.seed_everything(config["seed"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    engine.save_json(output_dir / "config.json", config)

    model = engine.build_model(config, device)
    text_processor = engine.caption_fn()
    transform = engine.image_transform(config)
    train_loader = make_train_loader(config["fashioniq_root"], transform, config["batch_size"],
                                     config["num_workers"], limit=config.get("train_limit"))
    val_loaders = make_validation_loaders(config["fashioniq_root"], transform, config["eval_batch_size"],
                                          config["num_workers"], query_limit=config.get("val_query_limit"))

    params = engine.parameter_summary(model)
    print("[PARAMS]", params, flush=True)
    fusion_params = [p for p in model.fusion.parameters() if p.requires_grad]
    fusion_ids = {id(p) for p in fusion_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in fusion_ids]
    groups = [
        {"params": backbone_params, "lr": config["init_lr"], "base_lr": config["init_lr"]},
        {"params": fusion_params, "lr": config["fusion_lr"], "base_lr": config["fusion_lr"]},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    min_ratio = config["min_lr"] / config["init_lr"]

    start_epoch, best, history, global_step = 0, float("-inf"), [], 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        engine.load_trainable_state(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = state["epoch"], state["best_metric"]
        history, global_step = state.get("history", []), state.get("global_step", 0)
        print(f"[RESUME] from epoch {start_epoch}", flush=True)

    started = time.time()
    epochs = config["epochs"]
    for epoch in range(start_epoch, epochs):
        factor = engine.cosine_factor(epoch, epochs, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        model.train()
        total_loss, steps = 0.0, 0
        gate_sum, edit_sum, rare_sum, samples = 0.0, 0.0, 0.0, 0
        counts = torch.zeros(model.num_query_tokens)
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}")
        for references, targets, captions, names in progress:
            captions = [text_processor(c) for c in captions]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                output = model(references.to(device, non_blocking=True), targets.to(device, non_blocking=True),
                               captions, names)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(output["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()

            stats = output["stats"]
            batch = references.shape[0]
            total_loss += float(output["loss"].detach())
            gate_sum += float(stats["gate_selected_mean"].sum())
            edit_sum += float(stats["edit_ratio"].sum())
            counts += stats["selected"].float().sum(0).cpu()
            if "rare" in stats:
                rare_sum += float(stats["rare"].float().sum())
            samples += batch
            steps += 1
            global_step += 1
            progress.set_postfix(loss=total_loss / steps, lr=optimizer.param_groups[0]["lr"])
            if config.get("max_steps") and steps >= config["max_steps"]:
                break

        record = {
            "epoch": epoch + 1, "global_step": global_step, "loss": total_loss / max(steps, 1),
            "lr_backbone": optimizer.param_groups[0]["lr"], "lr_fusion": optimizer.param_groups[1]["lr"],
            "temperature": float(model.base.temp),
            "gate_selected_mean": gate_sum / max(samples, 1), "edit_ratio": edit_sum / max(samples, 1),
            **selection_summary(counts),
        }
        if model.fusion.rare_boost:
            record["rare_fraction"] = rare_sum / max(samples, 1)
            record["rare_eta"] = float(model.fusion.rare_eta)
        record.update(engine.evaluate(model, val_loaders, text_processor, device, amp))
        history.append(record)
        engine.save_json(output_dir / "history.json", history)
        # Keep the most recent epoch metrics in the same lightweight format as
        # the other experiments; unlike history this file is overwritten.
        engine.save_json(output_dir / "latest_metrics.json", record)
        print(f"[EPOCH {epoch + 1}] loss={record['loss']:.4f} avg_recall={record['average_recall']:.2f} "
              f"R@10={record['average_recall_at10']:.2f} R@50={record['average_recall_at50']:.2f} "
              f"gate={record['gate_selected_mean']:.3f} edit={record['edit_ratio']:.4f}", flush=True)

        is_best = record["average_recall"] > best
        if is_best:
            best = record["average_recall"]
            torch.save({"model": engine.trainable_state(model), "epoch": epoch + 1, "metrics": record,
                        "config": config}, output_dir / "best.pt")
        torch.save({"model": engine.trainable_state(model), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "best_metric": best,
                    "global_step": global_step, "history": history, "config": config}, output_dir / "last.pt")

    best_record = max(history, key=lambda r: r["average_recall"]) if history else {}
    engine.save_json(output_dir / "run_summary.json", {
        **params, "best_epoch": best_record.get("epoch"), "best_metric": best_record.get("average_recall"),
        "elapsed_seconds": time.time() - started, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    print(f"[DONE] best average_recall={best:.2f} -> {output_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()

# Positive-only QuRe experiments for FashionIQ

This directory implements the three architectures specified in `../kientruc.md`,
plus Exp4 and Exp5 loss ablations on the Exp1 architecture.
It deliberately imports the author's `QuRe` checkout for every unchanged component: BLIP-2 loading, pretrained checkpoint, ViT-L, Q-Former weights, tokenizer, image preprocessing behaviour, and FashionIQ evaluation rule.

## Layout expected on the server

Keep this directory and the original QuRe repository available, then point `--qure-root` to that checkout:

On your existing server, `Code-ablation` can be this checkout because it
contains both `lavis/` and `checkpoints/blip2_pretrained_vitL.pth`. The script
automatically uses `<qure-root>/checkpoints`; do not upload or duplicate that
pretrained checkpoint.

```text
workspace/
├── QuRe/                         # author's repository, unchanged
└── Code/                         # this directory
```

## Run

```bash
python train.py --config configs/exp1.json \
  --qure-root /path/to/QuRe \
  --fashioniq-root /path/to/fashionIQ
```

Use `exp2.json` or `exp3.json` to change only `experiment`. `exp4.json` keeps
the Exp1 architecture but selects the separate pairwise KL preference model.
`exp5.json` also keeps Exp1, then adds a text-only auxiliary contrastive loss.

The supplied configs use in-batch contrastive/InfoNCE loss: each query competes
with every target image already present in its batch. It introduces no sampled
negative-image branch or hard-negative mining. The default is contrastive-only
(`use_variance: false`); variance can be enabled later as a separate ablation.

`exp4.json` is intentionally separate from this contrastive path. It applies
the QuRe-style binary KL preference objective to every valid pair of an
in-batch positive target and an in-batch negative target. A repeated FashionIQ
target ID is treated as an additional positive, never as a negative. Exp4
does not read a negative-image branch or invoke hard-negative mining.

`exp5.json` has two in-batch contrastive objectives: the main Exp1
reference-text-to-target loss and a text-only-to-target auxiliary loss. Both
reuse the same Q-Former, query-token parameter, projections, and target
features. Its optimized objective is `L_reference_text + lambda_text * L_text`
with `lambda_text: 1.0` by default; it also has no negative-image branch.

The default training baseline follows the released QuRe FashionIQ setup for
model/hyperparameters: BLIP-2 `pretrain_vitL`, frozen ViT-L, 32 query tokens,
image size 224, AdamW, 30 epochs, LR `5e-6` with cosine decay to `5e-8`,
weight decay `5e-2`, seed 1000, and target padding ratio 1.25. To match the
server-safe `Code-ablation` runs, the supplied configs use training batch 16,
validation batch 8, and 4 DataLoader workers.

## What changes from QuRe

- Train samples are `(reference_image, target_image, relative_caption)` only. No negative image is read or sampled.
- Hard-negative/reranking code is not invoked.
- `exp1`, `exp2`, and `exp3` change only the query construction.
- The training objective is in-batch contrastive loss on the exact QuRe
  max-over-32-token retrieval score. Other targets in the batch are implicit
  competitors; no negative image is sampled or encoded in a separate branch.

`exp3` uses the selected architecture in `kientruc.md`: text feature tokens enter self-attention with the same query-token parameter, while reference visual tokens remain cross-attention memory. The local runner implements this without editing files in the original QuRe checkout.

## Important

`fashioniq_root` must contain the original FashionIQ layout:

```text
fashioniq_root/
├── images/
├── captions/cap.{dress,shirt,toptee}.{train,val}.json
└── image_splits/split.{dress,shirt,toptee}.{train,val}.json
```

Every epoch runs FashionIQ validation (the provided configs set
`evaluate_every: 1`) and prints the same R@10/R@50 field names used by
`Chay_Thu_Lora/Code-ablation`. Under `output_dir`, it writes `last.pt`,
`best.pt`, `latest_metrics.json`, `history.json`, `run_summary.json`, and the
resolved `config.json`. `last.pt` and `best.pt` contain model, optimizer,
per-epoch cosine scheduler, AMP scaler, and Python/NumPy/PyTorch/CUDA RNG
states, so `--resume` continues the training state rather than only the model
weights.

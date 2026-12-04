"""Option 2: text selects and edits the relevant reference-image tokens.

Architecture (see ``kien truc.docx``, section 4.2, idea from MELT 2026):

    reference image -> shared Q-Former -> R  [B, 32, 768]
    modification    -> shared Q-Former -> T  [B, L, 768]  (text-only mode)
    1. relevance  s_i  = mean_j (W_q T_j) . (W_k R_i) / sqrt(d)
    2. top-k      g_i  = sigmoid(s_i) * [i in top-k]
    3. edit       c_i  = CrossAttn(R_i -> T),  Delta_i = MLP([R_i ; c_i])
                  R'_i = R_i + g_i * Delta_i
    4. summary    G    = Q-Former(query_tokens, memory = LN(W_m [R' ; T]))
    5. vector     q    = norm(text_proj(mean(G)))
    target image  -> shared Q-Former -> vision_proj -> mean -> norm -> z
    loss          InfoNCE(q, z) over the batch (no negative-image branch)

Unchanged BLIP-2 / QuRe modules come from ``third_party`` (a verbatim copy of
the official QuRe repository's ``lavis`` package and ``data/utils.py``).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
THIRD_PARTY = ROOT / "third_party"


# --------------------------------------------------------------------------
# Loading the unchanged BLIP-2 / QuRe backbone
# --------------------------------------------------------------------------
def setup_third_party(hf_cache: str | None = None):
    """Make ``lavis`` and ``data.utils`` importable, optionally offline."""
    if hf_cache:
        hf_cache = str(Path(hf_cache).resolve())
        hub = Path(hf_cache) / "hub"
        os.environ.setdefault("HF_HOME", hf_cache)
        os.environ.setdefault("HF_HUB_CACHE", str(hub if hub.is_dir() else hf_cache))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    path = str(THIRD_PARTY)
    if path not in sys.path:
        sys.path.insert(0, path)
    # ``lavis.models/__init__.py`` and ``lavis.processors/__init__.py`` import
    # every LAVIS model/processor (OPT, T5, audio, video...), pulling optional
    # dependencies such as torchaudio.  Option 2 only needs the BLIP-2 files,
    # so register the two sub-packages as plain packages without running
    # their __init__.  The files themselves stay untouched.
    import types
    import lavis  # light: omegaconf + registry
    for name in ("lavis.models", "lavis.processors"):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(THIRD_PARTY.joinpath(*name.split(".")))]
            sys.modules[name] = package
            setattr(lavis, name.split(".")[1], package)
    # The registry decorators import these two names from the packages.
    from lavis.models.base_model import BaseModel
    from lavis.processors.base_processor import BaseProcessor
    sys.modules["lavis.models"].BaseModel = BaseModel
    sys.modules["lavis.processors"].BaseProcessor = BaseProcessor


def build_backbone(blip2_checkpoint: str, clip_checkpoint: str, vit_precision: str = "fp16",
                   max_txt_len: int = 32, hf_cache: str | None = None):
    """Build QuRe's ``Blip2QuRe`` exactly as ``from_config`` does for pretrain_vitL.

    The official code downloads ``clip_vit_L.pth`` and the BLIP-2 checkpoint
    from URLs.  To stay offline and keep ``third_party`` byte-identical, the
    download helper used by ``create_clip_vit_L`` is redirected to the local
    file only while the model is constructed.
    """
    for path in (blip2_checkpoint, clip_checkpoint):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
    setup_third_party(hf_cache)
    import lavis.models.clip_vit as clip_vit

    original_download = clip_vit.download_cached_file
    clip_vit.download_cached_file = lambda *args, **kwargs: str(clip_checkpoint)
    try:
        from lavis.models.blip2_models.blip2_qure import Blip2QuRe
        base = Blip2QuRe(
            vit_model="clip_L", img_size=224, drop_path_rate=0, use_grad_checkpoint=False,
            vit_precision=vit_precision, freeze_vit=True, num_query_token=32,
            cross_attention_freq=2, embed_dim=256, max_txt_len=max_txt_len,
        )
    finally:
        clip_vit.download_cached_file = original_download
    # Same call as Blip2Base.load_checkpoint_from_config for arch "pretrain".
    base.load_from_pretrained(str(blip2_checkpoint))
    return base


def caption_processor():
    """QuRe applies LAVIS ``blip_caption`` (eval) to every caption."""
    setup_third_party()
    from lavis.processors.blip_processors import BlipCaptionProcessor
    return BlipCaptionProcessor(prompt="", max_words=50)


# --------------------------------------------------------------------------
# Option 2 fusion module
# --------------------------------------------------------------------------
class Option2Fusion(nn.Module):
    def __init__(self, hidden_size: int = 768, memory_width: int = 1024, num_heads: int = 12,
                 topk: int = 8, score_dim: int = 256, mlp_hidden: int = 768, dropout: float = 0.1,
                 rare_boost: bool = False, rare_gamma: float = 2.2, rare_eta: float = 0.8,
                 rare_momentum: float = 0.99, rare_eps: float = 1e-3, rare_warmup_steps: int = 500):
        super().__init__()
        self.topk = topk
        self.score_dim = score_dim
        # 1. relevance score: text tokens (query) look at image tokens (key)
        self.score_text = nn.Linear(hidden_size, score_dim)
        self.score_image = nn.Linear(hidden_size, score_dim)
        # 3. per-token text context c_i and edit Delta_i
        self.context_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.delta_mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # Zero-init the last layer: at step 0, R' == R (pretrained features kept).
        nn.init.zeros_(self.delta_mlp[-1].weight)
        nn.init.zeros_(self.delta_mlp[-1].bias)
        # 4. map [R' ; T] (768-D) to the Q-Former cross-attention width (1024 for ViT-L)
        self.memory_proj = nn.Linear(hidden_size, memory_width)
        self.memory_norm = nn.LayerNorm(memory_width)

        # Optional MELT rarity correction (Eqs. 6-9 of MELT), off by default.
        self.rare_boost = rare_boost
        self.rare_gamma = rare_gamma
        self.rare_momentum = rare_momentum
        self.rare_eps = rare_eps
        # The 768x768 EMA covariance is near-singular for the first batches;
        # no sample is flagged as rare until it has seen enough updates.
        self.rare_warmup_steps = rare_warmup_steps
        if rare_boost:
            self.rare_eta = nn.Parameter(torch.tensor(float(rare_eta)))  # learnable (MELT)
            self.register_buffer("res_mean", torch.zeros(hidden_size))
            self.register_buffer("res_cov", torch.eye(hidden_size))
            self.register_buffer("fit_mean", torch.zeros(()))
            self.register_buffer("fit_var", torch.ones(()))
            self.register_buffer("rare_initialized", torch.zeros((), dtype=torch.bool))
            self.register_buffer("rare_updates", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _masked_mean(tokens, mask):
        weights = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * weights).sum(1) / weights.sum(1).clamp_min(1.0)

    def relevance(self, image_tokens, text_tokens, text_mask):
        text_key = self.score_text(text_tokens)          # [B, L, d]
        image_key = self.score_image(image_tokens)       # [B, N, d]
        logits = torch.einsum("bld,bnd->bln", text_key, image_key) / math.sqrt(self.score_dim)
        weights = text_mask.to(logits.dtype).unsqueeze(-1)  # [B, L, 1]
        return (logits * weights).sum(1) / weights.sum(1).clamp_min(1.0)  # [B, N]

    @torch.no_grad()
    def _update_rare_stats(self, residual, fit):
        self.rare_updates.add_(1)
        m = self.rare_momentum
        if not bool(self.rare_initialized):
            self.res_mean.copy_(residual.mean(0))
            centered = residual - self.res_mean
            self.res_cov.copy_(centered.T @ centered / max(residual.shape[0] - 1, 1))
            self.fit_mean.copy_(fit.mean())
            self.fit_var.copy_(fit.var(unbiased=False))
            self.rare_initialized.fill_(True)
            return
        self.res_mean.mul_(m).add_((1 - m) * residual.mean(0))
        centered = residual - self.res_mean
        self.res_cov.mul_(m).add_((1 - m) * (centered.T @ centered / max(residual.shape[0] - 1, 1)))
        self.fit_mean.mul_(m).add_((1 - m) * fit.mean())
        self.fit_var.mul_(m).add_((1 - m) * fit.var(unbiased=False))

    def _rare_delta(self, image_tokens, text_tokens, text_mask, scores, selected):
        """MELT Eqs. 5-9: push selected tokens of rare samples towards the text."""
        with torch.autocast(device_type=image_tokens.device.type, enabled=False):
            image_tokens = image_tokens.float()
            weight = torch.sigmoid(scores.float()) * selected.float()             # Eq. 5
            focus = (weight.unsqueeze(-1) * image_tokens).sum(1)                  # f_r [B, D]
            # MELT subtracts a Q x D text matrix from a D vector (Eq. 7); the
            # text side is pooled to a vector here to make the shapes agree.
            text_vec = self._masked_mean(text_tokens.float(), text_mask)
            residual = text_vec - focus                                           # r
            cov =self.res_cov + self.rare_eps * torch.eye(residual.shape[1], device=residual.device)
            solved = torch.linalg.solve(cov, residual.detach().T).T
            energy = (residual.detach() * solved).sum(-1).clamp_min(0).sqrt()      # Eq. 7
            fit = energy * (1 - torch.sigmoid(F.cosine_similarity(text_vec, focus, dim=-1).detach()))  # Eq. 8
            if self.training:
                self._update_rare_stats(residual.detach(), fit)
            threshold = self.fit_mean + self.rare_gamma * self.fit_var.clamp_min(0).sqrt()
            ready = self.rare_initialized & (self.rare_updates >= self.rare_warmup_steps)
            rare = (fit > threshold) & ready                                       # rare samples
            delta = self.rare_eta * residual                                       # Eq. 9
            mask = (rare.unsqueeze(-1) & selected).unsqueeze(-1).float()
        return mask * delta.unsqueeze(1), rare

    def forward(self, image_tokens, text_tokens, text_mask):
        scores = self.relevance(image_tokens, text_tokens, text_mask)              # [B, N]
        k = min(self.topk, scores.shape[1])
        indices = scores.topk(k, dim=1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter(1, indices, True)
        gate = torch.sigmoid(scores) * selected                                    # g_i

        context, _ = self.context_attn(
            image_tokens, text_tokens, text_tokens,
            key_padding_mask=~text_mask.bool(), need_weights=False,
        )                                                                          # c_i
        delta = self.delta_mlp(torch.cat([image_tokens, context], dim=-1))         # Delta_i
        edit = gate.unsqueeze(-1) * delta
        edited = image_tokens + edit                                               # R'

        rare = None
        if self.rare_boost:
            rare_edit, rare = self._rare_delta(image_tokens, text_tokens, text_mask, scores, selected)
            edited = edited + rare_edit.to(edited.dtype)

        stats = {
            "gate_selected_mean": (gate.sum(1) / k).detach(),
            "edit_ratio": (edit.norm(dim=-1).sum(1) / image_tokens.norm(dim=-1).sum(1).clamp_min(1e-6)).detach(),
            "selected": selected.detach(),
        }
        if rare is not None:
            stats["rare"] = rare.detach()
        return edited, stats

    def memory(self, edited_tokens, text_tokens, text_mask):
        tokens = torch.cat([edited_tokens, text_tokens], dim=1)
        memory = self.memory_norm(self.memory_proj(tokens))
        image_mask = torch.ones(edited_tokens.shape[:2], dtype=torch.long, device=edited_tokens.device)
        return memory, torch.cat([image_mask, text_mask.long()], dim=1)


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------
class Option2Model(nn.Module):
    def __init__(self, base, max_txt_len: int = 32, summary: str = "qformer", **fusion_kwargs):
        super().__init__()
        if summary not in {"qformer", "mean"}:
            raise ValueError("summary must be 'qformer' or 'mean'")
        self.base = base
        self.max_txt_len = max_txt_len
        self.summary = summary
        self.num_query_tokens = base.query_tokens.shape[1]
        hidden = base.Qformer.config.hidden_size
        memory_width = base.Qformer.config.encoder_width
        self.fusion = Option2Fusion(hidden_size=hidden, memory_width=memory_width, **fusion_kwargs)

    @property
    def device(self):
        return self.base.query_tokens.device

    # ---- encoders (all share one Q-Former and one query_tokens) ----------
    def _queries(self, batch_size):
        return self.base.query_tokens.expand(batch_size, -1, -1)

    def image_tokens(self, images):
        """Q-Former image encoding, identical to QuRe's target branch."""
        with self.base.maybe_autocast():
            visual = self.base.ln_vision(self.base.visual_encoder(images))
        visual = visual.float()
        visual_mask = torch.ones(visual.shape[:2], dtype=torch.long, device=visual.device)
        output = self.base.Qformer.bert(
            query_embeds=self._queries(visual.shape[0]),
            encoder_hidden_states=visual, encoder_attention_mask=visual_mask, return_dict=True,
        )
        return output.last_hidden_state[:, :self.num_query_tokens, :]

    def text_tokens(self, captions):
        """Q-Former in text-only (BERT) mode, as BLIP-2 extracts text features."""
        text = self.base.tokenizer(
            captions, padding="max_length", truncation=True,
            max_length=self.max_txt_len, return_tensors="pt",
        ).to(self.device)
        output = self.base.Qformer.bert(text.input_ids, attention_mask=text.attention_mask, return_dict=True)
        return output.last_hidden_state, text.attention_mask

    # ---- features ----------------------------------------------------------
    def query_features(self, reference_images, captions, return_stats: bool = False):
        reference = self.image_tokens(reference_images)                            # R
        text, text_mask = self.text_tokens(captions)                               # T, m
        edited, stats = self.fusion(reference, text, text_mask)                    # R'
        if self.summary == "qformer":
            memory, memory_mask = self.fusion.memory(edited, text, text_mask)
            summary = self.base.Qformer.bert(
                query_embeds=self._queries(edited.shape[0]),
                encoder_hidden_states=memory, encoder_attention_mask=memory_mask, return_dict=True,
            ).last_hidden_state[:, :self.num_query_tokens, :]                      # G
        else:  # ablation: no second Q-Former pass
            summary = edited
        q = F.normalize(self.base.text_proj(summary.mean(dim=1)), dim=-1)
        return (q, stats) if return_stats else q

    def target_features(self, target_images):
        tokens = self.base.vision_proj(self.image_tokens(target_images))           # [B, 32, 256]
        return F.normalize(tokens.mean(dim=1), dim=-1)                             # z

    # ---- training objective -------------------------------------------------
    @staticmethod
    def positive_mask(target_names, device):
        """Repeated FashionIQ target IDs inside a batch are all positives."""
        return torch.tensor([[a == b for b in target_names] for a in target_names],
                            dtype=torch.bool, device=device)

    def temperature(self):
        with torch.no_grad():  # same clamp range as BLIP-2 ITC
            self.base.temp.clamp_(0.001, 0.5)
        return self.base.temp

    def forward(self, reference_images, target_images, captions, target_names):
        q, stats = self.query_features(reference_images, captions, return_stats=True)
        z = self.target_features(target_images)
        logits = q @ z.T / self.temperature()                                      # [B, B]
        positives = self.positive_mask(target_names, logits.device)
        positive_logit = torch.logsumexp(logits.masked_fill(~positives, float("-inf")), dim=1)
        loss = (torch.logsumexp(logits, dim=1) - positive_logit).mean()
        return {"loss": loss, "stats": stats}

    @torch.no_grad()
    def score(self, query_features, gallery_features):
        return query_features @ gallery_features.T

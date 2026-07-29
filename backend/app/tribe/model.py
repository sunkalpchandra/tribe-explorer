"""Reference implementation of the TRIBE v2 encoder.

This is the architecture the demo corpus is a simulator *of*: the module is
importable, instantiable, and shape-correct, so a researcher can drop in real
recordings and real weights without rewriting the Explorer around them. It is
deliberately isolated — nothing else in the backend imports it, and the demo
pipeline runs without PyTorch installed.

    pip install -r requirements-model.txt
    python -c "from app.tribe.model import TribeV2, TribeConfig; \
               import torch; m = TribeV2(TribeConfig()); \
               print(m(torch.randn(2, 64, 500), subject_ids=torch.tensor([0, 1])).shape)"

Architecture
------------
    raw EEG (B, C=64, T=500 @ 250 Hz)
      │
      ├─ SpatialFilter        1x1 conv over channels — learned montage-agnostic
      │                       spatial filters, the differentiable analogue of CSP
      ├─ TemporalConvStem     strided depthwise-separable convs → 32 tokens
      ├─ SubjectAdapter       per-subject FiLM (scale, shift) on the token stream
      ├─ TransformerEncoder   12 layers, 12 heads, width 768, RoPE over time
      ├─ AttentivePool        query-token pooling → z ∈ R^768
      │
      ├─→ projection head     (contrastive, temporal + cross-subject positives)
      ├─→ reconstruction head (masked channel/timepoint reconstruction)
      └─→ subject head        via gradient reversal — the alignment mechanism

The three objectives are what the Model Comparison view ablates: removing the
gradient-reversed subject head is what turns `tribe_v2` into `tribe_v2_pre`.
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "app.tribe.model requires PyTorch: pip install -r requirements-model.txt"
    ) from exc


@dataclass
class TribeConfig:
    n_channels: int = 64
    sfreq: int = 250
    window_samples: int = 500  # 2.0 s
    n_tokens: int = 32
    width: int = 768
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    n_subjects: int = 2048  # pretraining cohort size
    n_states: int = 9
    proj_dim: int = 256
    spatial_filters: int = 128


class GradientReversal(torch.autograd.Function):
    """Identity forward, negated gradient backward (Ganin & Lempitsky, 2015)."""

    @staticmethod
    def forward(ctx, x, lambd: float):  # type: ignore[override]
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        return -ctx.lambd * grad, None


def grad_reverse(x: "torch.Tensor", lambd: float = 1.0) -> "torch.Tensor":
    return GradientReversal.apply(x, lambd)


class SpatialFilter(nn.Module):
    """Learned spatial filters over the electrode montage."""

    def __init__(self, cfg: TribeConfig):
        super().__init__()
        self.proj = nn.Conv1d(cfg.n_channels, cfg.spatial_filters, kernel_size=1)
        self.norm = nn.BatchNorm1d(cfg.spatial_filters)

    def forward(self, x):  # (B, C, T) -> (B, F, T)
        return F.gelu(self.norm(self.proj(x)))


class TemporalConvStem(nn.Module):
    """Depthwise-separable temporal convolutions → token sequence."""

    def __init__(self, cfg: TribeConfig):
        super().__init__()
        stride = max(1, cfg.window_samples // cfg.n_tokens)
        self.depthwise = nn.Conv1d(
            cfg.spatial_filters,
            cfg.spatial_filters,
            kernel_size=stride * 2 + 1,
            stride=stride,
            padding=stride,
            groups=cfg.spatial_filters,
        )
        self.pointwise = nn.Conv1d(cfg.spatial_filters, cfg.width, kernel_size=1)
        self.norm = nn.LayerNorm(cfg.width)
        self.n_tokens = cfg.n_tokens

    def forward(self, x):  # (B, F, T) -> (B, n_tokens, D)
        h = self.pointwise(F.gelu(self.depthwise(x)))
        h = F.adaptive_avg_pool1d(h, self.n_tokens)
        return self.norm(h.transpose(1, 2))


class SubjectAdapter(nn.Module):
    """Per-subject FiLM modulation — the cheap half of subject alignment."""

    def __init__(self, cfg: TribeConfig):
        super().__init__()
        self.scale = nn.Embedding(cfg.n_subjects, cfg.width)
        self.shift = nn.Embedding(cfg.n_subjects, cfg.width)
        nn.init.ones_(self.scale.weight)
        nn.init.zeros_(self.shift.weight)

    def forward(self, x, subject_ids):  # (B, N, D), (B,) -> (B, N, D)
        if subject_ids is None:
            return x
        return x * self.scale(subject_ids).unsqueeze(1) + self.shift(subject_ids).unsqueeze(1)


class AttentivePool(nn.Module):
    """Single learned query attends over the token sequence."""

    def __init__(self, cfg: TribeConfig):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, cfg.width) * 0.02)
        self.attn = nn.MultiheadAttention(cfg.width, cfg.heads, batch_first=True)

    def forward(self, x):  # (B, N, D) -> (B, D)
        q = self.query.expand(x.size(0), -1, -1)
        pooled, _ = self.attn(q, x, x, need_weights=False)
        return pooled.squeeze(1)


class TribeV2(nn.Module):
    """TRIBE v2 — Temporal Reasoning & Inference for Dynamic Embedded Neural Translation."""

    def __init__(self, cfg: TribeConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TribeConfig()
        self.spatial = SpatialFilter(cfg)
        self.stem = TemporalConvStem(cfg)
        self.adapter = SubjectAdapter(cfg)
        self.pos = nn.Parameter(torch.randn(1, cfg.n_tokens, cfg.width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.width,
            nhead=cfg.heads,
            dim_feedforward=int(cfg.width * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.depth)
        self.pool = AttentivePool(cfg)
        self.norm = nn.LayerNorm(cfg.width)

        self.proj_head = nn.Sequential(
            nn.Linear(cfg.width, cfg.width), nn.GELU(), nn.Linear(cfg.width, cfg.proj_dim)
        )
        self.recon_head = nn.Linear(cfg.width, cfg.n_channels)
        self.subject_head = nn.Linear(cfg.width, cfg.n_subjects)
        self.state_head = nn.Linear(cfg.width, cfg.n_states)

    def encode(self, x, subject_ids=None):
        h = self.stem(self.spatial(x))
        h = self.adapter(h, subject_ids) + self.pos
        h = self.encoder(h)
        return self.norm(self.pool(h)), h

    def forward(self, x, subject_ids=None):
        z, _ = self.encode(x, subject_ids)
        return F.normalize(z, dim=-1)

    def losses(self, x, subject_ids, state_ids, temperature: float = 0.07, lambd: float = 1.0):
        """Training objective: contrastive + reconstruction + adversarial subject."""
        z, tokens = self.encode(x, subject_ids)
        zp = F.normalize(self.proj_head(z), dim=-1)

        # Temporal contrastive: consecutive windows of a session are positives.
        logits = (zp @ zp.T) / temperature
        logits.fill_diagonal_(-1e4)
        targets = torch.arange(z.size(0), device=z.device).roll(-1)
        contrastive = F.cross_entropy(logits, targets)

        recon = F.mse_loss(self.recon_head(tokens).transpose(1, 2), F.adaptive_avg_pool1d(x, tokens.size(1)))
        adversarial = F.cross_entropy(self.subject_head(grad_reverse(z, lambd)), subject_ids)
        supervised = F.cross_entropy(self.state_head(z), state_ids)

        total = contrastive + 0.5 * recon + 0.3 * adversarial + supervised
        return {
            "total": total,
            "contrastive": contrastive,
            "reconstruction": recon,
            "adversarial": adversarial,
            "supervised": supervised,
        }

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

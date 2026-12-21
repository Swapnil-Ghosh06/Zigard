"""Small trainable head on frozen XLS-R features: learned layer weighting -> MLP -> fake logit."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from zigard.models.base import Detector
from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder


class LayerWeightedHead(nn.Module):
    """Input [B, L, F] (per-layer mean/std features) -> fake logit [B]."""

    def __init__(self, n_layers: int = 25, feat_dim: int = 2048, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        # per-(layer, dim) standardisation fitted on the training set; saved with the head
        self.register_buffer("feat_mean", torch.zeros(n_layers, feat_dim))
        self.register_buffer("feat_std", torch.ones(n_layers, feat_dim))
        self.mlp = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-5))

    def normalized(self, feats: torch.Tensor) -> torch.Tensor:
        feats = feats[..., :self.feat_mean.shape[0], :]  # F41: a half-size head reads only the encoder's first layers
        return (feats - self.feat_mean) / self.feat_std

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def pooled(self, feats: torch.Tensor) -> torch.Tensor:
        return (self.layer_weights()[None, :, None] * self.normalized(feats)).sum(dim=1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.pooled(feats)).squeeze(-1)


class OCHead(LayerWeightedHead):
    """One-class head (OC-softmax, Zhang et al. 2021): score = -cos(embedding, learned real-speech centre).

    Higher = more likely fake, in [-1, 1]. Train with OCSoftmaxLoss.
    """

    def __init__(self, n_layers: int = 25, feat_dim: int = 2048, hidden: int = 256, dropout: float = 0.2,
                 emb_dim: int = 128) -> None:
        super().__init__(n_layers, feat_dim, hidden, dropout)
        self.mlp[-1] = nn.Linear(hidden, emb_dim)
        self.center = nn.Parameter(torch.randn(emb_dim))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return -nn.functional.cosine_similarity(self.mlp(self.pooled(feats)), self.center[None], dim=-1)


class EnsembleHead(nn.Module):
    """Mean of member heads' z-scored scores; z-score mean/std per member are fixed (from validation) and saved."""

    def __init__(self, heads: list[nn.Module], mean: torch.Tensor | None = None, std: torch.Tensor | None = None) -> None:
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.register_buffer("score_mean", torch.zeros(len(heads)) if mean is None else mean.float())
        self.register_buffer("score_std", torch.ones(len(heads)) if std is None else std.float())

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        s = torch.stack([h(feats) for h in self.heads], dim=-1)
        return ((s - self.score_mean) / self.score_std).mean(-1)


class OCSoftmaxLoss(nn.Module):
    """Pull real (y=0) to cos > m_real, push fake (y=1) to cos < m_fake. Takes OCHead scores (= -cos)."""

    def __init__(self, m_real: float = 0.9, m_fake: float = 0.2, alpha: float = 20.0) -> None:
        super().__init__()
        self.m_real, self.m_fake, self.alpha = m_real, m_fake, alpha

    def forward(self, score: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cos = -score
        margin = torch.where(y > 0.5, cos - self.m_fake, self.m_real - cos)
        return nn.functional.softplus(self.alpha * margin).mean()


class XLSRDetector(Detector):
    """Raw audio -> encoder -> head. Rounds features to float16 exactly like the training cache."""

    def __init__(self, encoder: SSLEncoder, head: LayerWeightedHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.encode(wav).half().float()
        dev = next(self.head.parameters()).device
        return self.head(feats.to(dev)).to(wav.device)


def run_encoder_name(run_dir: Path) -> str:
    """The run's own fine-tuned encoder folder (F36: "encoder": "encoder"), else the frozen encoder its config names
    (F40: XLS-R 1B), else XLS-R 300M."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg.get("model") != "xlsr-ft":
        return cfg.get("encoder", DEFAULT_ENCODER)
    enc = run_dir / cfg["encoder"]
    if not enc.is_dir():  # never fall back to the frozen encoder: the head would score silently wrong
        raise FileNotFoundError(f"{enc} missing: this run's head was trained with its own fine-tuned encoder")
    return str(enc)


def load_head(run_dir: Path) -> nn.Module:
    """The trained head of a run (`head.pt` + `hidden`/`dropout`/`loss`/`ensemble` from `config.json`), in eval mode."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    state = torch.load(run_dir / "head.pt", map_location="cpu")
    n = cfg.get("ensemble", 0)
    n_layers, feat_dim = state["heads.0.feat_mean" if n else "feat_mean"].shape
    cls = OCHead if cfg.get("loss") == "ocsoftmax" else LayerWeightedHead
    members = [cls(n_layers, feat_dim, cfg.get("hidden", 256), cfg.get("dropout", 0.2)) for _ in range(max(n, 1))]
    head = EnsembleHead(members) if n else members[0]
    head.load_state_dict(state)
    return head.eval()

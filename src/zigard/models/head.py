"""Small trainable head on frozen XLS-R features: learned layer weighting -> MLP -> fake logit."""

from __future__ import annotations

import torch
from torch import nn

from zigard.models.base import Detector
from zigard.models.ssl import SSLEncoder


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
        return (feats - self.feat_mean) / self.feat_std

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        z = (self.layer_weights()[None, :, None] * self.normalized(feats)).sum(dim=1)
        return self.mlp(z).squeeze(-1)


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

"""Every Zigard model is a Detector: raw 16 kHz audio in, one fake logit per clip out."""

from __future__ import annotations

import torch
from torch import nn

from zigard.eval.harness import ScoreFn


class Detector(nn.Module):
    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T] -> [B], higher = more likely fake
        raise NotImplementedError


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def detector_score_fn(model: Detector, device: str | None = None) -> ScoreFn:
    """Adapt a Detector for the harness. Only `batch["wav"]` reaches the model: never labels."""
    device = device or default_device()
    model = model.to(device).eval()

    def score(batch: dict) -> torch.Tensor:
        with torch.no_grad():
            return model(batch["wav"].to(device)).float().cpu()

    return score

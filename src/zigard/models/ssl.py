"""Frozen self-supervised speech encoder (XLS-R) -> per-layer mean/std pooled features."""

from __future__ import annotations

import torch
from torch import nn
from transformers import Wav2Vec2Model

from zigard.models.base import default_device

DEFAULT_ENCODER = "facebook/wav2vec2-xls-r-300m"


class SSLEncoder(nn.Module):
    def __init__(self, name: str = DEFAULT_ENCODER, device: str | None = None, model: nn.Module | None = None) -> None:
        super().__init__()
        self.name = name
        self.device = device or default_device()
        self.model = (model or Wav2Vec2Model.from_pretrained(name)).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, T] 16 kHz audio -> [B, n_layers + 1, 2 * hidden] (time-mean ++ time-std of each hidden state)."""
        x = wav.to(self.device, torch.float32)
        x = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True) + 1e-7)  # XLS-R's do_normalize
        hidden = self.model(x, output_hidden_states=True).hidden_states
        h = torch.stack(hidden, dim=1)  # [B, L, T', D]
        return torch.cat([h.mean(dim=2), h.std(dim=2)], dim=-1).float().cpu()

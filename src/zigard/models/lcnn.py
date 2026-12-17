"""LFCC-LCNN: the ASVspoof 2021 baseline (Wang & Yamagishi 2021), as a trained-in-domain baseline for Zigard.

LFCC: 20 ms frames, 10 ms hop, 512-point FFT, 20 linear filters -> 20 coefficients, plus deltas and
delta-deltas (60 dims). LCNN: Max-Feature-Map CNN (Lavrentyeva et al. 2019), then two BLSTM layers,
average pooling over time and one logit (higher = more likely fake).
"""

from __future__ import annotations

import torch
import torchaudio.functional as AF
from torch import nn
from torchaudio.transforms import LFCC

SR = 16000


def lfcc_extractor() -> LFCC:
    """Static 20-dim LFCC; `with_deltas` adds the dynamic coefficients."""
    return LFCC(sample_rate=SR, n_filter=20, n_lfcc=20,
                speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160, "window_fn": torch.hann_window})


def with_deltas(x: torch.Tensor) -> torch.Tensor:
    """(B, 20, T) static LFCC -> (B, 60, T) with deltas and delta-deltas."""
    d = AF.compute_deltas(x)
    return torch.cat([x, d, AF.compute_deltas(d)], dim=1)


class MFM(nn.Module):
    """Max-Feature-Map: max over the two halves of the channels."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def _conv(cin: int, cout: int, k: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, 2 * cout, k, padding=k // 2), MFM()]


class LCNN(nn.Module):
    def __init__(self, n_feat: int = 60, dropout: float = 0.7) -> None:
        super().__init__()
        bn = nn.BatchNorm2d
        self.cnn = nn.Sequential(
            *_conv(1, 32, 5), nn.MaxPool2d(2),
            *_conv(32, 32, 1), bn(32), *_conv(32, 48, 3), nn.MaxPool2d(2), bn(48),
            *_conv(48, 48, 1), bn(48), *_conv(48, 64, 3), nn.MaxPool2d(2),
            *_conv(64, 64, 1), bn(64), *_conv(64, 32, 3), bn(32),
            *_conv(32, 32, 1), bn(32), *_conv(32, 32, 3), nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )
        width = 32 * (n_feat // 16)
        self.lstm = nn.LSTM(width, width // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(width, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, 60, T) LFCC with deltas -> (B,) fake logits."""
        h = self.cnn(feats.unsqueeze(1))  # (B, 32, F/16, T/16)
        h = h.flatten(1, 2).transpose(1, 2)  # (B, T/16, 32*F/16)
        h = h + self.lstm(h)[0]  # residual BLSTM, as in the baseline
        return self.out(h.mean(dim=1)).squeeze(1)

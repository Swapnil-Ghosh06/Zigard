"""Published AASIST (clovaai/aasist, MIT) as a Zigard Detector.

The weights were trained on English ASVspoof 2019 LA. In AASIST's output, class 1 is bona fide,
so the fake logit is out[:, 0] - out[:, 1].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from zigard.models._aasist_vendored import Model
from zigard.models.base import Detector

WEIGHTS_PATH = Path("data/weights/AASIST.pth")
WEIGHTS_URL = "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST.pth"
CONFIG = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


NB_SAMP = CONFIG["nb_samp"]


def raw_clip(path: Path | str, n: int = NB_SAMP) -> np.ndarray:
    """AASIST's own input recipe (clovaai data_utils): first `n` samples at 16 kHz, tiled if short.
    No silence trim, band-limit or normalisation: a control for Zigard's preprocessing."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        x = AF.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, 16000).numpy()
    return np.resize(x, n) if len(x) < n else x[:n]


class AASISTDetector(Detector):
    def __init__(self, weights: Path | str | None = WEIGHTS_PATH) -> None:
        super().__init__()
        self.net = Model(CONFIG)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.net.load_state_dict(state, strict=True)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        _, out = self.net(wav)
        return out[:, 0] - out[:, 1]

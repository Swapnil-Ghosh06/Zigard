"""Outside Hugging Face audio-classification detectors (wav2vec2 family) as Zigard Detectors.

Used only for the external benchmark (zero-shot, no training). Each checkpoint names its own
labels in `config.id2label`; the fake logit is logit[fake] - logit[real], so label order does not
matter. Input gets the checkpoint's `do_normalize` (per-clip zero mean, unit variance).
"""

from __future__ import annotations

import torch
from torch import nn

from zigard.models.base import Detector

# Benchmark detectors: name -> Hugging Face repo id (licence per model card).
HF_DETECTORS = {
    "gustking_xlsr": "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",  # Apache-2.0
    "melody_w2v2": "MelodyMachine/Deepfake-audio-detection-V2",  # Apache-2.0
}


def fake_real_indices(id2label: dict) -> tuple[int, int]:
    """(fake index, real index) from a checkpoint's id2label; raises if the labels are not fake/real."""
    names = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
    fake = next((i for n, i in names.items() if n in ("fake", "spoof", "deepfake")), None)
    real = next((i for n, i in names.items() if n in ("real", "bonafide", "bona-fide", "genuine")), None)
    if fake is None or real is None or len(names) != 2:
        raise ValueError(f"cannot map labels {id2label} to fake/real")
    return fake, real


class HFClassifierDetector(Detector):
    def __init__(self, repo: str, model: nn.Module | None = None, normalize: bool | None = None) -> None:
        super().__init__()
        if model is None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            model = AutoModelForAudioClassification.from_pretrained(repo)
            if normalize is None:
                normalize = bool(getattr(AutoFeatureExtractor.from_pretrained(repo), "do_normalize", True))
        self.net = model
        self.normalize = True if normalize is None else normalize
        self.fake_idx, self.real_idx = fake_real_indices(model.config.id2label)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav.float()
        if self.normalize:
            x = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True) + 1e-7)
        logits = self.net(x).logits
        return logits[:, self.fake_idx] - logits[:, self.real_idx]

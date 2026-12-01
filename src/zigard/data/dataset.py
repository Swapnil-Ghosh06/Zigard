"""PyTorch dataset over a manifest split, with phone-channel simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from zigard.channel.simulator import PRESETS, apply_channel, random_channel
from zigard.data.audio import load_clip

SR = 16000


class ClipDataset(Dataset):
    """Items: dict(wav=FloatTensor[clip_seconds*16000], label=int, preset=str, idx=int).

    `idx` indexes the split-filtered manifest (`self.df`). Train items are randomly cropped
    with a fresh random channel each read; other splits (or `deterministic=True`) are
    cropped from speech onset and repeatable. Clips shorter than `clip_seconds` are tiled.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str,
        channel: str = "random",
        clip_seconds: float = 4.0,
        seed: int = 0,
        deterministic: bool | None = None,
    ) -> None:
        if channel != "random" and channel not in PRESETS:
            raise KeyError(f"unknown channel {channel!r}")
        self.df = manifest[manifest.split == split].reset_index(drop=True)
        self.split = split
        self.channel = channel
        self.n = int(clip_seconds * SR)
        self.seed = seed
        # random crop + fresh channel randomness on train; fixed on other splits or when caching features
        self.deterministic = split != "train" if deterministic is None else deterministic

    def __len__(self) -> int:
        return len(self.df)

    def _rng(self, idx: int) -> np.random.Generator:
        if not self.deterministic:
            return np.random.default_rng()
        return np.random.default_rng([self.seed, idx])

    def _crop(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if len(wav) <= self.n:  # tile (not zero-pad) so clip length can't leak through a silent tail
            return np.resize(wav, self.n)
        extra = len(wav) - self.n
        # fixed crops start at speech onset for every clip (a centre crop gave short reals their
        # utterance edges and long fakes mid-speech: a length cue)
        start = 0 if self.deterministic else int(rng.integers(0, extra + 1))
        return wav[start : start + self.n]

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        rng = self._rng(idx)
        wav = self._crop(load_clip(row.path), rng)
        if self.channel == "random":
            wav, preset = random_channel(wav, rng)
        else:
            wav, preset = apply_channel(wav, self.channel, rng=rng), self.channel
        return {"wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)), "label": int(row.label), "preset": preset, "idx": idx}

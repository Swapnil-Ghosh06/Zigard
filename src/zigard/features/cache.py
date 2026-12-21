"""On-disk cache of encoder features, one file per (split, channel preset).

`meta.json` pins the encoder, the manifest's sha256 and the clip length; opening a cache built
from anything else raises StaleCacheError instead of silently mixing old and new features.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


class StaleCacheError(RuntimeError):
    """The cache was built from a different encoder, manifest or clip length."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FeatureStore:
    def __init__(self, root: Path, meta: dict) -> None:
        self.root = Path(root)
        self.meta = meta

    @classmethod
    def open(cls, root: Path, encoder: str, manifest_path: Path, clip_seconds: float) -> FeatureStore:
        root = Path(root)
        from zigard.channel.simulator import presets_fingerprint
        from zigard.data import audio

        meta = {"encoder": encoder, "manifest_sha256": file_sha256(manifest_path), "clip_seconds": clip_seconds,
                "preprocess_version": audio.PREPROCESS_VERSION, "presets_fingerprint": presets_fingerprint()}
        meta_file = root / "meta.json"
        if meta_file.exists():
            old = json.loads(meta_file.read_text())
            if old != meta:
                diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
                raise StaleCacheError(f"feature cache {root} was built differently: {diff}. Delete it or use another --out.")
        else:
            root.mkdir(parents=True, exist_ok=True)
            meta_file.write_text(json.dumps(meta, indent=1))
        return cls(root, meta)

    @classmethod
    def open_old(cls, root: Path, encoder: str, manifest_path: Path, clip_seconds: float) -> FeatureStore:
        """Open an existing cache read-only for reuse; `manifest_path` must be the manifest it was built from."""
        root = Path(root)
        from zigard.channel.simulator import presets_fingerprint
        from zigard.data import audio

        want = {"encoder": encoder, "manifest_sha256": file_sha256(manifest_path), "clip_seconds": clip_seconds,
                "preprocess_version": audio.PREPROCESS_VERSION, "presets_fingerprint": presets_fingerprint()}
        old = json.loads((root / "meta.json").read_text())
        if old != want:
            diff = {k: (old.get(k), v) for k, v in want.items() if old.get(k) != v}
            raise StaleCacheError(f"cannot reuse {root}: {diff}")
        return cls(root, old)

    def _path(self, split: str, preset: str) -> Path:
        return self.root / split / f"{preset}.npz"

    def has(self, split: str, preset: str) -> bool:
        return self._path(split, preset).exists()

    def write(self, split: str, preset: str, feats: np.ndarray, idx: np.ndarray) -> None:
        path = self._path(split, preset)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez(tmp, feats=feats.astype(np.float16), idx=np.asarray(idx, dtype=np.int64))
        os.replace(tmp, path)

    def write_failures(self, split: str, preset: str, failures: pd.DataFrame) -> None:
        """Clips left out of (split, preset) because they failed to load or encode; written only if any."""
        if len(failures):
            path = self.root / split / f"{preset}.failures.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            failures.to_csv(path, index=False)

    def read_idx(self, split: str, preset: str) -> np.ndarray:
        """Only the idx array: npz members load lazily, so the features stay on disk."""
        with np.load(self._path(split, preset)) as z:
            return z["idx"]

    def read(self, split: str, preset: str) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self._path(split, preset)) as z:
            return z["feats"], z["idx"]

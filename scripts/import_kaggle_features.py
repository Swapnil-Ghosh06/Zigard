"""Turn Kaggle feature output (F40, scripts/kaggle/xlsr1b_features.py) into a FeatureStore that train_head.py reads.

    uv run python scripts/import_kaggle_features.py --src <kaggle output dir> [--src <another>] \
        --manifest data/manifests/hindi_v5.csv --out data/features/xlsr1b_v5 --encoder facebook/wav2vec2-xls-r-1b

Each --src holds feats_<preset>.npy, k_<preset>.npy and rows.csv (split, path, ..., k). A row's features are
feats[position of its k]; FeatureStore idx is its position in the split-filtered manifest, matched by path.
Train/val hold only commercially licensed rows (the kernel skips the rest), which train_head --commercial-only masks anyway.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from zigard.data.manifest import read_manifest
from zigard.features.cache import FeatureStore


def store_rows(sub: pd.DataFrame, rows: pd.DataFrame, ks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (manifest positions, feature rows) for every row of `rows` (one split) whose k was encoded."""
    pos = pd.Series(np.arange(len(sub)), index=sub.path)
    if not pos.index.is_unique:
        raise ValueError("a path appears twice in one split of the manifest")
    rows = rows[rows.k.isin(ks)]
    missing = set(rows.path) - set(pos.index)
    if missing:
        raise ValueError(f"{len(missing)} Kaggle rows are not in this manifest split, e.g. {sorted(missing)[0]}")
    feat_row = pd.Series(np.arange(len(ks)), index=ks)
    return pos[rows.path].to_numpy(), feat_row[rows.k].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, action="append", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--encoder", required=True)
    args = ap.parse_args()
    manifest = read_manifest(args.manifest)
    store = FeatureStore.open(args.out, args.encoder, args.manifest, clip_seconds=4.0)
    parts: dict[tuple[str, str], list] = {}  # (split, preset) -> memmap + rows from each --src that holds some of it
    for src in args.src:
        rows = pd.read_csv(src / "rows.csv")
        for preset_file in sorted(src.glob("k_*.npy")):
            preset = preset_file.stem[2:]
            ks = np.load(preset_file)
            feats = np.load(src / f"feats_{preset}.npy", mmap_mode="r")
            assert len(feats) == len(ks), (preset, len(feats), len(ks))
            for split, r in rows.groupby("split"):
                if not r.k.isin(ks).any():
                    continue  # e.g. val has no opus_nb
                sub = manifest[manifest.split == split].reset_index(drop=True)
                idx, fr = store_rows(sub, r, ks)
                order = np.argsort(fr)  # read the memmap in file order
                parts.setdefault((split, preset), []).append((feats, fr[order], idx[order], len(sub)))
    for (split, preset), ps in parts.items():
        idx = np.concatenate([i for _, _, i, _ in ps])
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"{split}/{preset}: two --src folders hold the same clip")
        store.write(split, preset, np.concatenate([f[fr] for f, fr, _, _ in ps]), idx)
        print(f"{split}/{preset}: {len(idx)} of {ps[0][3]} clips", flush=True)


if __name__ == "__main__":
    main()

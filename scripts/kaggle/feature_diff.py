"""Zigard F41 diagnosis on Kaggle (CPU, no internet): copy out the Kaggle 300M features of a few clips, so the Mac can
compare them with its own cache (data/features/xlsr300m_v5) for the same paths.

Inputs: kernel outputs zigard-xlsr300m-fit and -eval. Picks up to PER clips per (split, source) across all four splits.
Output: /kaggle/working/diff_<preset>.npz (feats float16 [n, 25, 2048], paths, splits), ~20 MB each.
"""

from pathlib import Path

import numpy as np
import pandas as pd

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
PRESETS = ["clean", "g711_mulaw", "opus_nb"]
PER = 25


def main() -> None:
    srcs = sorted({p.parent for p in IN.rglob("rows.csv") if "xlsr300m" in str(p) and list(p.parent.glob("feats_*.npy"))})
    assert len(srcs) == 2, srcs
    for preset in PRESETS:
        feats, paths, splits = [], [], []
        for s in srcs:
            if not (s / f"feats_{preset}.npy").exists():
                continue
            rows = pd.read_csv(s / "rows.csv")
            pick = rows.groupby(["split", "source"], group_keys=False).apply(lambda g: g.head(PER))
            ks = np.load(s / f"k_{preset}.npy")
            row_of = {int(k): r for r, k in enumerate(ks)}
            f = np.load(s / f"feats_{preset}.npy", mmap_mode="r")
            pick = pick[pick.k.isin(row_of)]
            feats.append(np.asarray(f[[row_of[int(k)] for k in pick.k]]))
            paths += pick.path.tolist()
            splits += pick.split.tolist()
        np.savez(OUT / f"diff_{preset}.npz", feats=np.concatenate(feats), paths=np.array(paths), splits=np.array(splits))
        print(preset, len(paths), "clips", flush=True)


if __name__ == "__main__":
    main()

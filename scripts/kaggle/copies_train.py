"""Zigard F44 on Kaggle (CPU): do machine-touched copies help on cloning tools the model never trained on?

Inputs: kernel outputs zigard-xlsr300m-fit (Open train/val features) and zigard-f44-features (copies + practice exam),
and the zigard-xlsr1b-bundle dataset. test and test_unseen are NOT attached: this round is judged on the practice exam only.
Every arm: Zigard 2.2 Open's recipe with SWA (epochs 8-19), one-class, --commercial-only, 9 seeds, then the 9-seed average.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
SEEDS = range(9)
CODECS, VOCODERS = ["copies/snac", "copies/mimi"], ["copies/bigvgan", "copies/hifigan"]
ARMS = {"base": ["copies/"], "copies": [], "codecs": VOCODERS, "vocoders": CODECS}  # what each arm leaves out
ONLY = None  # one arm per kernel (set by build_xlsr1b_bundle.py), so the four run side by side


def extend_manifest(manifest: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    new = rows.assign(language="hi")[list(manifest.columns)]
    return pd.concat([manifest, new], ignore_index=True)


def main() -> None:
    root = next(p for p in IN.rglob("distill_train.py") if "xlsr1b" in str(p.parent)).parent
    sys.path.insert(0, str(root))
    from distill_train import MANIFEST, PRESETS, feature_dirs, repo, sh

    r = repo()
    srcs = feature_dirs("xlsr300m-fit") + feature_dirs("f44-features")
    if len(srcs) != 2:
        sys.exit(f"need the zigard-xlsr300m-fit and zigard-f44-features outputs, found {srcs}")
    man = extend_manifest(pd.read_csv(r / MANIFEST, dtype=str, keep_default_na=False),
                          pd.read_csv(srcs[1] / "rows.csv", dtype=str, keep_default_na=False))
    m = r / "data/manifests/hindi_v5_f44.csv"
    man.to_csv(m, index=False)
    print(man.groupby(["split", "label"]).size(), flush=True)
    store = Path("/tmp/f44_store")
    sh([sys.executable, "scripts/import_kaggle_features.py", *[a for s in srcs for a in ("--src", s)], "--manifest", m,
        "--out", store, "--encoder", "facebook/wav2vec2-xls-r-300m"], r)
    for arm, out in ARMS.items():
        if ONLY and arm != ONLY:
            continue
        runs = []
        for s in SEEDS:
            name = f"f44-{arm}-seed{s}"
            sh([sys.executable, "scripts/train_head.py", "--features", store, "--manifest", m, "--loss", "ocsoftmax",
                "--commercial-only", "--epochs", "20", "--swa-from", "8", "--seed", s, "--presets", *PRESETS,
                "--score-splits", "practice", "--run-name", name, "--runs-dir", OUT / "runs",
                *(["--exclude-paths", *out] if out else [])], r)
            runs.append(next((OUT / "runs").glob(f"*-{name}")))
        avg = OUT / "runs" / f"{runs[0].name.split('-f44')[0]}-f44-{arm}-avg{len(runs)}"
        sh([sys.executable, "scripts/average_runs.py", "--runs", *runs, "--out", avg], r)
    print("done:", sorted(p.name for p in (OUT / "runs").iterdir()), flush=True)


if __name__ == "__main__":
    main()

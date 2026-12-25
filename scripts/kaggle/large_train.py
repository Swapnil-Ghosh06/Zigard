"""Zigard F46 on Kaggle (CPU): the accurate second model, one fixed recipe on frozen XLS-R 1B features.

PART "a", "b", "c" (set by build_xlsr1b_bundle.py): three of the nine seeds each, so the kernels run side by side.
  Inputs: outputs of zigard-xlsr1b-fit and zigard-xlsr1b-eval, and the zigard-xlsr1b-bundle dataset.
  Trains Zigard 2.2 Open's recipe with SWA (epochs 8-19) and scores test and test_unseen.
PART "practice": scores the practice exam with the nine 1B heads and with the three heads of Zigard 2.2 Open.
  Inputs: outputs of the three training kernels, zigard-f46-practice (1B) and zigard-f44-features (300M), and the bundle.
Averages (average_runs.py) and intervals (bootstrap_ci.py) are made afterwards from the small scores.csv files.
"""

import sys
from pathlib import Path

import pandas as pd

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
PART = "a"
SEEDS = {"a": [0, 1, 2], "b": [3, 4, 5], "c": [6, 7, 8]}
LARGE, SMALL = "facebook/wav2vec2-xls-r-1b", "facebook/wav2vec2-xls-r-300m"


def practice_manifest(manifest: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """hindi_v5 plus the clips a feature kernel encoded under splits or paths of its own (practice exam, copies)."""
    return pd.concat([manifest, rows.assign(language="hi")[list(manifest.columns)]], ignore_index=True)


def main() -> None:
    root = next(p for p in IN.rglob("distill_train.py") if "xlsr1b-bundle" in str(p.parent)).parent
    sys.path.insert(0, str(root))
    from distill_train import MANIFEST, PRESETS, feature_dirs, repo, sh

    def store(srcs: list[Path], manifest, out: Path, encoder: str) -> None:
        sh([sys.executable, "scripts/import_kaggle_features.py", *[a for s in srcs for a in ("--src", s)],
            "--manifest", manifest, "--out", out, "--encoder", encoder], r)

    r = repo()
    if PART != "practice":
        srcs = feature_dirs("xlsr1b-fit") + feature_dirs("xlsr1b-eval")
        if len(srcs) != 2:
            sys.exit(f"need the zigard-xlsr1b-fit and -eval outputs, found {srcs}")
        store(srcs, MANIFEST, Path("/tmp/large"), LARGE)
        for s in SEEDS[PART]:
            sh([sys.executable, "scripts/train_head.py", "--features", "/tmp/large", "--manifest", MANIFEST, "--encoder", LARGE,
                "--loss", "ocsoftmax", "--commercial-only", "--epochs", "20", "--swa-from", "8", "--seed", s,
                "--presets", *PRESETS, "--score-splits", "test", "test_unseen",
                "--run-name", f"f46-large-seed{s}", "--runs-dir", OUT / "runs"], r)
        return
    heads = sorted({p.parent for p in IN.rglob("head.pt") if "f46-large-seed" in p.parent.name}, key=lambda p: p.name)
    if len(heads) != 9:
        sys.exit(f"need nine 1B heads, found {[h.name for h in heads]}")
    jobs = [("f46-practice", LARGE, [(h, h.name[-5:], "f46-large") for h in heads]),
            ("f44-features", SMALL, [(r / f"mac_seed{i}", f"seed{i}", "f46-v2c2") for i in range(3)])]
    for tag, encoder, members in jobs:
        srcs = feature_dirs(tag)
        if len(srcs) != 1:
            sys.exit(f"need one output of zigard-{tag}, found {srcs}")
        m = r / f"data/manifests/{tag}.csv"
        practice_manifest(pd.read_csv(r / MANIFEST, dtype=str, keep_default_na=False),
                          pd.read_csv(srcs[0] / "rows.csv", dtype=str, keep_default_na=False)).to_csv(m, index=False)
        out = Path("/tmp") / tag
        store(srcs, m, out, encoder)
        for head, seed, name in members:
            sh([sys.executable, "scripts/score_cached.py", "--head", head, "--manifest", m, "--features", out,
                "--splits", "practice", "--presets", *PRESETS, "--run-name", f"{name}-practice-{seed}",
                "--runs-dir", OUT / "runs"], r)


if __name__ == "__main__":
    main()

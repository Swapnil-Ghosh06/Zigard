"""Zigard F40, step 2 on Kaggle: train the Zigard 2.2 Open head recipe on frozen XLS-R 1B features, without
bringing ~19 GB of features to the Mac.

Inputs: the outputs of kernels zigard-xlsr1b-fit and zigard-xlsr1b-eval (attached as kernel sources) and the PRIVATE
zigard-xlsr1b-bundle dataset (zigard code, hindi_v5.csv, train_head.py, import_kaggle_features.py, average_runs.py).
Steps: import both feature outputs into one FeatureStore on local disk (scripts/import_kaggle_features.py), train
three one-class --commercial-only seeds (scripts/train_head.py, as F37), average them (scripts/average_runs.py).
Output: /kaggle/working/runs/<date>-xlsr1b-head-v2c-oc-v5-seed{0,1,2} and <date>-v2c-oc-v5-xlsr1b-ens3
(head.pt, scores.csv, config.json, ...): small, for scripts/bootstrap_ci.py on the Mac.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
ENCODER = "facebook/wav2vec2-xls-r-1b"
STORE = Path("/tmp/xlsr1b_v5")
SEEDS = [0, 1, 2]


def sh(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env={**os.environ, "PYTHONPATH": str(cwd / "src"), "PYTHONUNBUFFERED": "1"})


def repo() -> Path:
    """A repo-shaped copy of the bundle: src/zigard, scripts/, data/manifests/hindi_v5.csv (scripts use relative paths)."""
    hits = [p for p in IN.rglob("hindi_v5.csv") if "xlsr1b" in str(p)]
    if not hits:
        sys.exit("hindi_v5.csv not found: attach the zigard-xlsr1b-bundle dataset")
    root = hits[0].parent
    r = Path("/tmp/repo")
    shutil.rmtree(r, ignore_errors=True)
    (r / "data/manifests").mkdir(parents=True)
    shutil.copy(root / "hindi_v5.csv", r / "data/manifests/hindi_v5.csv")
    (r / "scripts").mkdir()
    for name in ["train_head.py", "import_kaggle_features.py", "average_runs.py"]:
        shutil.copy(root / name, r / "scripts" / name)
    tars = list(root.rglob("zigard_src.tar"))
    if tars:
        import tarfile
        with tarfile.open(tars[0]) as t:
            t.extractall(r / "src")
    else:  # Kaggle unpacked the tar
        shutil.copytree(next(root.rglob("zigard/channel/simulator.py")).parents[1], r / "src/zigard")
    return r


def main() -> None:
    r = repo()
    srcs = sorted({p.parent for p in IN.rglob("rows.csv") if "xlsr1b" in str(p) and list(p.parent.glob("feats_*.npy"))})
    print("feature outputs:", srcs, "| /tmp free GB:", shutil.disk_usage("/tmp").free // 2**30, flush=True)
    if len(srcs) != 2:
        sys.exit(f"need the fit and eval kernel outputs attached, found {len(srcs)}")
    sh([sys.executable, "scripts/import_kaggle_features.py", *[a for s in srcs for a in ("--src", s)],
        "--manifest", "data/manifests/hindi_v5.csv", "--out", STORE, "--encoder", ENCODER], r)
    runs = []
    for s in SEEDS:
        sh([sys.executable, "scripts/train_head.py", "--features", STORE, "--manifest", "data/manifests/hindi_v5.csv",
            "--encoder", ENCODER, "--loss", "ocsoftmax", "--commercial-only", "--seed", str(s),
            "--run-name", f"xlsr1b-head-v2c-oc-v5-seed{s}", "--runs-dir", OUT / "runs"], r)
        runs.append(next((OUT / "runs").glob(f"*-xlsr1b-head-v2c-oc-v5-seed{s}")))
    ens = OUT / "runs" / (runs[0].name.split("-xlsr1b")[0] + "-v2c-oc-v5-xlsr1b-ens3")
    sh([sys.executable, "scripts/average_runs.py", "--runs", *runs, "--out", ens], r)
    print("done:", sorted(p.name for p in (OUT / "runs").iterdir()), flush=True)


if __name__ == "__main__":
    main()

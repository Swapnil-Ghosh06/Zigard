"""Zigard F41 on Kaggle (CPU): can the 300M product model get better (distillation) or faster (half-size)?

Inputs (attached): kernel outputs zigard-xlsr1b-fit (1B train-split features), zigard-xlsr1b-train (the three 1B
seed heads), zigard-xlsr300m-fit + -eval (300M features, same Kaggle ffmpeg) and the PRIVATE zigard-xlsr1b-bundle.
Steps:
  1. teacher: score the train split with each 1B seed head (scripts/score_cached.py), z-average (average_runs.py)
  2. import the 300M features; train three one-class --commercial-only seeds of each arm (scripts/train_head.py):
     plain (baseline on Kaggle's ffmpeg), distil (pull towards the teacher), half (layers 0..12 only),
     half-distil (both); average each arm's seeds.
Output: /kaggle/working/runs/<date>-f41-<arm>-seed{0,1,2} and <date>-f41-<arm>-ens3: small, for bootstrap_ci.py.

SEED_CHECK = True (kernel zigard-seed-check, set by build_xlsr1b_bundle.py): no teacher; scores the Mac-trained Zigard 2.2
seed heads (bundle: mac_seed<i>_head.pt + mac_seed_config.json) on the Kaggle features, then trains seeds 3-8 of
plain and half, to tell a feature difference from seed noise.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
MANIFEST = "data/manifests/hindi_v5.csv"
PRESETS = ["clean", "g711_mulaw", "opus_nb"]
SEEDS = [0, 1, 2]
HALF = "12"  # hidden states 0..12 = CNN output + the first 12 of 24 transformer layers
DISTILL = "1.0"
SEED_CHECK = False
ROUND = None  # "f42" (zigard-f42: minimum epochs, weight averaging) or "f43" (zigard-f43: longer / later averaging); 9 seeds per arm
PIN_TORCH = None  # zigard-torch-check: e.g. "2.15.0", the Mac's version; retrains plain seeds 0-2 with it
if SEED_CHECK:
    SEEDS = [3, 4, 5, 6, 7, 8]
if PIN_TORCH:
    SEEDS = [0, 1, 2]
if ROUND:
    SEEDS = list(range(9))
ROUND_ARMS = {
    "f42": {"min10": ["--min-epochs", "10"], "swa": ["--epochs", "20", "--swa-from", "8"],
            "half-min10": ["--layers", HALF, "--min-epochs", "10"],
            "half-swa": ["--layers", HALF, "--epochs", "20", "--swa-from", "8"]},
    "f43": {"swa-long": ["--epochs", "30", "--swa-from", "8"], "swa-late": ["--epochs", "30", "--swa-from", "18"],
            "half-swa-long": ["--layers", HALF, "--epochs", "30", "--swa-from", "8"],
            "half-swa-late": ["--layers", HALF, "--epochs", "30", "--swa-from", "18"]}}
ARMS = {"plain": [], "distil": ["--distill-weight", DISTILL], "half": ["--layers", HALF],
        "half-distil": ["--layers", HALF, "--distill-weight", DISTILL]}


def sh(cmd: list, cwd: Path) -> None:
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True,
                   env={**os.environ, "PYTHONPATH": str(cwd / "src"), "PYTHONUNBUFFERED": "1"})


def repo() -> Path:
    """A repo-shaped copy of the bundle: src/zigard, scripts/, data/manifests/hindi_v5.csv (scripts use relative paths)."""
    hits = [p for p in IN.rglob("hindi_v5.csv") if "xlsr1b" in str(p)]
    if not hits:
        sys.exit("hindi_v5.csv not found: attach the zigard-xlsr1b-bundle dataset")
    root = hits[0].parent
    r = Path("/tmp/repo")
    shutil.rmtree(r, ignore_errors=True)
    (r / "data/manifests").mkdir(parents=True)
    shutil.copy(root / "hindi_v5.csv", r / MANIFEST)
    (r / "scripts").mkdir()
    for name in ["train_head.py", "import_kaggle_features.py", "average_runs.py", "score_cached.py",
                 "build_ensemble.py", "calibrate.py"]:
        shutil.copy(root / name, r / "scripts" / name)
    for i in range(3):  # the Mac-trained Zigard 2.2 members, for SEED_CHECK
        if (root / f"mac_seed{i}_head.pt").exists():
            d = r / f"mac_seed{i}"
            d.mkdir()
            shutil.copy(root / f"mac_seed{i}_head.pt", d / "head.pt")
            shutil.copy(root / "mac_seed_config.json", d / "config.json")
    tars = list(root.rglob("zigard_src.tar"))
    if tars:
        import tarfile
        with tarfile.open(tars[0]) as t:
            t.extractall(r / "src")
    else:  # Kaggle unpacked the tar
        shutil.copytree(next(root.rglob("zigard/channel/simulator.py")).parents[1], r / "src/zigard")
    return r


def feature_dirs(tag: str) -> list[Path]:
    return sorted({p.parent for p in IN.rglob("rows.csv") if tag in str(p) and list(p.parent.glob("feats_*.npy"))})


def teacher(r: Path) -> Path:
    store = Path("/tmp/xlsr1b_fit")
    srcs = feature_dirs("xlsr1b-fit")
    heads = sorted({p.parent for p in IN.rglob("head.pt") if "xlsr1b-head-v2c-oc-v5-seed" in p.parent.name})
    print("1B features:", srcs, "| 1B heads:", [h.name for h in heads], flush=True)
    if len(srcs) != 1 or len(heads) != 3:
        sys.exit("need the zigard-xlsr1b-fit output and the three seed heads of zigard-xlsr1b-train attached")
    sh([sys.executable, "scripts/import_kaggle_features.py", "--src", srcs[0], "--manifest", MANIFEST, "--out", store,
        "--encoder", "facebook/wav2vec2-xls-r-1b"], r)
    runs = []
    for h in heads:
        sh([sys.executable, "scripts/score_cached.py", "--head", h, "--manifest", MANIFEST, "--features", store,
            "--splits", "train", "--presets", *PRESETS, "--run-name", f"teacher-{h.name[-5:]}", "--runs-dir", "/tmp/t"], r)
        runs.append(next(Path("/tmp/t").glob(f"*-teacher-{h.name[-5:]}")))
    sh([sys.executable, "scripts/average_runs.py", "--runs", *runs, "--out", OUT / "teacher"], r)
    shutil.rmtree(store)  # ~10 GB, not needed again
    return OUT / "teacher/scores.csv"


def main() -> None:
    r = repo()
    if PIN_TORCH:  # Kaggle's own environment, not the project's: the scripts below run in this interpreter
        sh([sys.executable, "-m", "pip", "install", "-q", f"torch=={PIN_TORCH}", "torchaudio==2.11.1", "--index-url",
            "https://download.pytorch.org/whl/cpu"], r)  # torchaudio as in the Mac's uv.lock
        # Kaggle's torchvision pins its own torch and breaks transformers' import; Zigard does not use it
        sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchvision"], r)
        sh([sys.executable, "-c", "import torch, torchaudio, transformers; print('torch', torch.__version__, torchaudio.__version__)"], r)
    t = None if SEED_CHECK or ROUND else teacher(r)
    store = Path("/tmp/xlsr300m_v5")
    srcs = feature_dirs("xlsr300m")
    print("300M features:", srcs, "| /tmp free GB:", shutil.disk_usage("/tmp").free // 2**30, flush=True)
    if len(srcs) != 2:
        sys.exit(f"need the zigard-xlsr300m-fit and -eval outputs attached, found {len(srcs)}")
    sh([sys.executable, "scripts/import_kaggle_features.py", *[a for s in srcs for a in ("--src", s)],
        "--manifest", MANIFEST, "--out", store, "--encoder", "facebook/wav2vec2-xls-r-300m"], r)
    if SEED_CHECK and not PIN_TORCH:  # done once by zigard-seed-check
        for i in range(3):
            sh([sys.executable, "scripts/score_cached.py", "--head", r / f"mac_seed{i}", "--manifest", MANIFEST,
                "--features", store, "--splits", "test", "test_unseen", "--presets", *PRESETS,
                "--run-name", f"f41-mac-seed{i}-on-kaggle", "--runs-dir", OUT / "runs"], r)
    tag = ROUND or "f41"
    for arm, extra in (ROUND_ARMS[ROUND] if ROUND else ARMS).items():
        if SEED_CHECK and "--distill-weight" in extra or PIN_TORCH and arm != "plain":
            continue
        runs = []
        for s in SEEDS:
            name = f"{tag}-{arm}-seed{s}"
            sh([sys.executable, "scripts/train_head.py", "--features", store, "--manifest", MANIFEST,
                "--loss", "ocsoftmax", "--commercial-only", "--seed", s, "--run-name", name, "--runs-dir", OUT / "runs",
                *extra, *(["--teacher", t] if "--distill-weight" in extra else [])], r)
            runs.append(next((OUT / "runs").glob(f"*-{name}")))
        ens = OUT / "runs" / (runs[0].name.split(f"-{tag}")[0] + f"-{tag}-{arm}-avg{len(runs)}")
        sh([sys.executable, "scripts/average_runs.py", "--runs", *runs, "--out", ens], r)
    print("done:", sorted(p.name for p in (OUT / "runs").iterdir()), flush=True)


if __name__ == "__main__":
    main()

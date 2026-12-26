"""Zigard F46 on Kaggle (CPU): the accurate second model, one fixed recipe on frozen XLS-R 1B features.

PART "a", "b", "c" (set by build_xlsr1b_bundle.py): three of the nine seeds each, so the kernels run side by side.
  Inputs: outputs of zigard-xlsr1b-fit and zigard-xlsr1b-eval, and the zigard-xlsr1b-bundle dataset.
  Trains Zigard 2.2 Open's recipe with SWA (epochs 8-19) and scores test and test_unseen.
NEW = True (F48) with PART "a", "b", "c": the same training plus the clips of zigard-f48-features, scored on the practice exam only.
PART "practice": scores the practice exam with the nine 1B heads and with the three heads of Zigard 2.2 Open.
  Inputs: outputs of the three training kernels, zigard-f46-practice (1B) and zigard-f44-features (300M), and the bundle.
PART "exam" (F45): the same twelve heads on the final exam: its fakes (zigard-f45-features) and the real test_unseen clips
  (zigard-xlsr1b-eval, zigard-xlsr300m-eval), all as split "exam". Also writes exam_manifest.csv for bootstrap_ci.py.
PART "exam2" (F49): the same on the second exam (zigard-f49-features), with the nine F48 heads as well.
PART "f48-test": the nine F48 heads on test and test_unseen, once, after the practice rule passed.
  Inputs: the three F48 training kernels, zigard-xlsr1b-eval, and the bundle.
PART "pack": the nine heads as one release candidate (build_ensemble.py), calibrated on the validation reals (G.711), like
  Zigard 2.2 Open. Inputs: the three training kernels, zigard-xlsr1b-fit and -eval, and the bundle.
  With NEW = True (after F49 passed) it packs the nine F48 heads instead, from the three F48 training kernels.
Averages (average_runs.py) and intervals (bootstrap_ci.py) are made afterwards from the small scores.csv files.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
PART = "a"
SEEDS = {"a": [0, 1, 2], "b": [3, 4, 5], "c": [6, 7, 8]}
NEW = False
LARGE, SMALL = "facebook/wav2vec2-xls-r-1b", "facebook/wav2vec2-xls-r-300m"
PACKED = "xlsr1b-head-v2c2l-oc-ens9"  # Zigard 2.2 Open Large


def practice_manifest(manifest: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """hindi_v5 plus the clips a feature kernel encoded under splits or paths of its own (practice exam, copies)."""
    return pd.concat([manifest, rows.assign(language="hi")[list(manifest.columns)]], ignore_index=True)


def exam_reals(src: Path, dst: Path) -> Path:
    """A view of a feature output holding only its real test_unseen clips, renamed to split "exam"."""
    dst.mkdir(parents=True)
    rows = pd.read_csv(src / "rows.csv", dtype=str, keep_default_na=False)
    rows[(rows.split == "test_unseen") & (rows.label == "0")].assign(split="exam").to_csv(dst / "rows.csv", index=False)
    for f in [*src.glob("k_*.npy"), *src.glob("feats_*.npy")]:
        (dst / f.name).symlink_to(f)
    return dst


def main() -> None:
    root = next(p for p in IN.rglob("distill_train.py") if "xlsr1b-bundle" in str(p.parent)).parent
    sys.path.insert(0, str(root))
    from distill_train import MANIFEST, PRESETS, feature_dirs, repo, sh

    def store(srcs: list[Path], manifest, out: Path, encoder: str) -> None:
        sh([sys.executable, "scripts/import_kaggle_features.py", *[a for s in srcs for a in ("--src", s)],
            "--manifest", manifest, "--out", out, "--encoder", encoder], r)

    r = repo()
    if PART in SEEDS:
        tags = ["xlsr1b-fit", "f48-features", "f46-practice"] if NEW else ["xlsr1b-fit", "xlsr1b-eval"]
        srcs, m = [d for t in tags for d in feature_dirs(t)], MANIFEST
        if len(srcs) != len(tags):
            sys.exit(f"need one output of each of {tags}, found {srcs}")
        if NEW:
            man, m = pd.read_csv(r / MANIFEST, dtype=str, keep_default_na=False), r / "data/manifests/hindi_v5_f48.csv"
            for d in srcs[1:]:
                man = practice_manifest(man, pd.read_csv(d / "rows.csv", dtype=str, keep_default_na=False))
            man.to_csv(m, index=False)
            print(man.groupby(["split", "label"]).size(), flush=True)
        store(srcs, m, Path("/tmp/large"), LARGE)
        for s in SEEDS[PART]:
            sh([sys.executable, "scripts/train_head.py", "--features", "/tmp/large", "--manifest", m, "--encoder", LARGE,
                "--loss", "ocsoftmax", "--commercial-only", "--epochs", "20", "--swa-from", "8", "--seed", s,
                "--presets", *PRESETS, "--score-splits", *(["practice"] if NEW else ["test", "test_unseen"]),
                "--run-name", f"{'f48-new' if NEW else 'f46-large'}-seed{s}", "--runs-dir", OUT / "runs"], r)
        return
    member = "f48-new-seed" if PART == "f48-test" or (PART == "pack" and NEW) else "f46-large-seed"
    heads = sorted({p.parent for p in IN.rglob("head.pt") if member in p.parent.name}, key=lambda p: p.name)
    if len(heads) != 9:
        sys.exit(f"need nine 1B heads, found {[h.name for h in heads]}")
    if PART == "f48-test":
        srcs = feature_dirs("xlsr1b-eval")
        if len(srcs) != 1:
            sys.exit(f"need one zigard-xlsr1b-eval output, found {srcs}")
        store(srcs, MANIFEST, Path("/tmp/large"), LARGE)
        for h in heads:
            sh([sys.executable, "scripts/score_cached.py", "--head", h, "--manifest", MANIFEST, "--features", "/tmp/large",
                "--splits", "test", "test_unseen", "--presets", *PRESETS, "--run-name", f"f48-test-{h.name[-5:]}",
                "--runs-dir", OUT / "runs"], r)
        return
    if PART == "pack":
        srcs = feature_dirs("xlsr1b-fit") + feature_dirs("xlsr1b-eval")
        if len(srcs) != 2:
            sys.exit(f"need the zigard-xlsr1b-fit and -eval outputs, found {srcs}")
        store(srcs, MANIFEST, Path("/tmp/large"), LARGE)
        members = [shutil.copytree(h, r / "runs" / h.name).relative_to(r) for h in heads]
        sh([sys.executable, "scripts/build_ensemble.py", "--runs", *members, "--manifest", MANIFEST, "--features", "/tmp/large",
            "--encoder", LARGE, "--commercial-only", "--run-name", PACKED], r)
        run = next((r / "runs").glob(f"*-{PACKED}")).relative_to(r)
        sh([sys.executable, "scripts/score_cached.py", "--head", run, "--manifest", MANIFEST, "--features", "/tmp/large",
            "--splits", "val", "--presets", "g711_mulaw", "--run-name", "v2c2l-on-v5-val"], r)
        val = next((r / "runs").glob("*-v2c2l-on-v5-val")).relative_to(r)
        sh([sys.executable, "scripts/calibrate.py", "--run", run, "--scores", val / "scores.csv", "--presets", "g711_mulaw"], r)
        for d in (run, val):
            shutil.copytree(r / d, OUT / d)
        return
    small_heads = [(r / f"mac_seed{i}", f"seed{i}", "f46-v2c2") for i in range(3)]
    if PART in ("exam", "exam2"):
        x, new = ("f45", []) if PART == "exam" else ("f49", sorted({p.parent for p in IN.rglob("head.pt") if "f48-new-seed" in p.parent.name}, key=lambda p: p.name))
        if len(new) != (9 if PART == "exam2" else 0):
            sys.exit(f"need nine F48 heads, found {[h.name for h in new]}")
        for tag, enc_dir, encoder, members in [("xlsr1b-eval", "1b", LARGE, [(h, h.name[-5:], f"{x}-large") for h in heads] + [(h, h.name[-5:], f"{x}-new") for h in new]),
                                               ("xlsr300m-eval", "300m", SMALL, [(h, s, f"{x}-v2c2") for h, s, _ in small_heads])]:
            fakes = [d for d in feature_dirs(f"{x}-features") if d.name == enc_dir]
            reals = feature_dirs(tag)
            if len(fakes) != 1 or len(reals) != 1:
                sys.exit(f"need the zigard-{x}-features and zigard-{tag} outputs, found {fakes} {reals}")
            real_dir = exam_reals(reals[0], Path("/tmp") / f"reals_{enc_dir}")
            rows = pd.concat([pd.read_csv(d / "rows.csv", dtype=str, keep_default_na=False) for d in (fakes[0], real_dir)])
            m = OUT / "exam_manifest.csv"
            practice_manifest(pd.read_csv(r / MANIFEST, dtype=str, keep_default_na=False).iloc[:0], rows).to_csv(m, index=False)
            store([fakes[0], real_dir], m, Path("/tmp") / f"exam_{enc_dir}", encoder)
            for head, seed, name in members:
                sh([sys.executable, "scripts/score_cached.py", "--head", head, "--manifest", m, "--features", Path("/tmp") / f"exam_{enc_dir}",
                    "--splits", "exam", "--presets", *PRESETS, "--run-name", f"{name}-exam-{seed}", "--runs-dir", OUT / "runs"], r)
        return
    jobs = [("f46-practice", LARGE, [(h, h.name[-5:], "f46-large") for h in heads]),
            ("f44-features", SMALL, small_heads)]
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

"""Before/after table: per-real-source metrics of several runs on the clips *all* of them scored.

    uv run python scripts/compare_runs.py --runs runs/A runs/B runs/C --labels v0-pp1 v0-pp2 v1-pp2 \
        --out runs/2026-12-03-v12-before-after
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from zigard.eval.harness import summarize_by_real_source

KEY = ["split", "preset", "path"]


def compare(runs: list[Path], labels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (long: one block per run with a `model` column, wide: eer_/fpr_at_val_threshold_ per label)."""
    scores = [pd.read_csv(Path(r) / "scores.csv") for r in runs]
    common = scores[0][KEY]
    for s in scores[1:]:
        common = common.merge(s[KEY], on=KEY)
    long = []
    for label, s in zip(labels, scores):
        kept = s.merge(common, on=KEY)
        print(f"{label}: {len(s) - len(kept)} of {len(s)} scored rows dropped (not scored by every run)")
        long.append(summarize_by_real_source(kept).assign(model=label))
    long = pd.concat(long, ignore_index=True)
    long = long[["model", *[c for c in long.columns if c != "model"]]]
    if "val" not in set(long.split):
        print("warning: no val rows in every run, so fpr_at_val_threshold is NaN")
    wide = long.pivot_table(index=["split", "preset", "source"], columns="model",
                            values=["eer", "fpr_at_val_threshold"], sort=False, dropna=False)
    wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
    wide = wide[[f"{m}_{label}" for m in ("eer", "fpr_at_val_threshold") for label in labels]].reset_index()
    return long, wide


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.runs) != len(args.labels):
        ap.error("give one label per run")
    long, wide = compare(args.runs, args.labels)
    args.out.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out / "before_after.csv", index=False)
    wide.to_csv(args.out / "before_after_wide.csv", index=False)
    print(wide.to_string(index=False))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()

"""Compare several heads on the clips all of them scored (F21): overall, per system, per real source.

    uv run python scripts/fair_compare.py --runs runs/<v1-on-v4> runs/<oldv2-on-v4> runs/<v2-v4> runs/<v2c-v4> \\
        --labels v1 v2-old v2-new v2c-new --exclude-unseen mlaad/OmniVoice --out runs/<date>-f21-compare

--exclude-unseen: fakes left out of the overall test_unseen rows (kept as subset "all" too) and of the per-real-source
table, e.g. a newly held-out tool that some of the compared heads trained on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from zigard.eval.fair import fair_compare


def wide(long: pd.DataFrame, index: list[str], labels: list[str]) -> pd.DataFrame:
    w = long.pivot_table(index=index, columns="model", values=["eer", "fpr_at_fnr5"], sort=False)
    w.columns = [f"{m}_{label}" for m, label in w.columns]
    return (w[[f"{m}_{label}" for m in ("eer", "fpr_at_fnr5") for label in labels]] * 100).round(2).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--exclude-unseen", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.runs) != len(args.labels):
        ap.error("give one label per run")
    scores = {label: pd.read_csv(run / "scores.csv") for label, run in zip(args.labels, args.runs)}
    for label, s in scores.items():
        print(f"{label}: {len(s)} scored rows")
    overall, by_system, by_source = fair_compare(scores, args.exclude_unseen)
    args.out.mkdir(parents=True, exist_ok=True)
    overall.to_csv(args.out / "overall.csv", index=False)
    by_system.to_csv(args.out / "by_system.csv", index=False)
    by_source.to_csv(args.out / "by_real_source.csv", index=False)
    pd.set_option("display.width", 250)
    counts = overall.groupby(["split", "preset", "subset"], sort=False)[["n_real", "n_fake"]].first()
    print("\nOVERALL (%):\n" + wide(overall, ["split", "preset", "subset"], args.labels)
          .merge(counts.reset_index(), on=["split", "preset", "subset"]).to_string(index=False))
    print("\nPER SYSTEM (%):\n" + wide(by_system[by_system.split != "val"], ["split", "system", "preset"], args.labels)
          .sort_values(["split", "system", "preset"]).to_string(index=False))
    print("\nPER REAL SOURCE (%):\n" + wide(by_source[by_source.split != "val"], ["split", "source", "preset"],
                                           args.labels).sort_values(["split", "source", "preset"]).to_string(index=False))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()

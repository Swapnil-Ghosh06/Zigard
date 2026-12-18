"""Average several runs' scores (e.g. seeds) into one run: mean of each run's z-scored scores.

    uv run python scripts/average_runs.py --runs runs/A runs/B runs/C --out runs/<date>-avg

Z-scoring uses each run's own score mean/std over all its rows (no labels), so runs on different
scales (BCE logits, OC-softmax cosines) weigh equally.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

KEY = ["split", "preset", "path"]


def average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    base = frames[0].set_index(KEY)
    zs = []
    for f in frames:
        s = f.set_index(KEY).score
        if not s.index.sort_values().equals(base.index.sort_values()):
            raise ValueError("runs score different clips")
        zs.append((s - s.mean()) / s.std())
    return base.assign(score=sum(zs) / len(zs)).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    frames = [pd.read_csv(r / "scores.csv") for r in a.runs]
    out = average(frames)
    # self-check: one run averaged alone keeps its exact ranking
    assert (average(frames[:1]).score.rank().to_numpy() == frames[0].set_index(KEY).reset_index().score.rank().to_numpy()).all()
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out / "scores.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({"model": "score-average", "runs": [str(r) for r in a.runs],
                                                   "method": "mean of per-run z-scored scores"}, indent=2))
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()

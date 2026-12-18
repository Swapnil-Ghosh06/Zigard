"""Score-level fusion of two detectors: z-normalise each with its validation scores, then a weighted mean.

    uv run python scripts/fuse_scores.py --runs runs/A runs/B --val-runs runs/A runs/B_val --labels v2 aasist-ft \\
        --out runs/<date>-fusion-v2-aasist

Two fused runs are written, each a scores.csv like any other run (so scripts/bootstrap_ci.py can compare them):
  <out>-equal: weight 0.5, fixed in advance (no tuning at all);
  <out>-val:   the weight (0, 0.05, ..., 1 on the first model) with the lowest mean validation EER over the presets
               both validation runs hold. Validation has only seen tools, so this weight can over-trust the model
               that fits seen tools best; report it next to the equal one, never alone.
Never tuned on test scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zigard.eval.metrics import compute_eer

KEY = ["split", "preset", "path"]
COLS = ["split", "preset", "path", "label", "system", "source", "score"]


def znorm_stats(val: pd.DataFrame) -> tuple[float, float]:
    return float(val.score.mean()), float(val.score.std())


def fuse(a: pd.Series, b: pd.Series, w: float) -> pd.Series:
    return w * a + (1 - w) * b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=2, type=Path, required=True, help="runs whose test/test_unseen scores are fused")
    ap.add_argument("--val-runs", nargs=2, type=Path, required=True, help="runs holding each model's val scores")
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tests = [pd.read_csv(r / "scores.csv") for r in a.runs]
    tests = [t[t.split.isin(["test", "test_unseen"])].set_index(KEY) for t in tests]
    vals = [(v := pd.read_csv(r / "scores.csv"))[v.split == "val"].set_index(KEY) for r in a.val_runs]
    if not tests[0].index.sort_values().equals(tests[1].index.sort_values()):
        raise SystemExit("the two runs scored different test clips")
    shared = sorted(set(vals[0].index.get_level_values("preset")) & set(vals[1].index.get_level_values("preset")))
    vals = [v[v.index.get_level_values("preset").isin(shared)] for v in vals]
    common = vals[0].index.intersection(vals[1].index)
    if len(common) < 0.99 * len(vals[0]):
        raise SystemExit(f"validation runs overlap on only {len(common)} of {len(vals[0])} clips")
    stats = [znorm_stats(v) for v in vals]
    z_val = [(v.score.loc[common] - m) / s for v, (m, s) in zip(vals, stats)]
    z_test = [(t.score - m) / s for t, (m, s) in zip(tests, stats)]
    y_val = vals[0].label.loc[common]

    def val_eer(w: float) -> float:
        f = fuse(z_val[0], z_val[1], w)
        return float(np.mean([compute_eer(f.xs(p, level="preset").to_numpy(), y_val.xs(p, level="preset").to_numpy())[0]
                              for p in shared]))

    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    curve = {float(w): val_eer(w) for w in grid}
    best = min(grid, key=lambda w: (round(curve[float(w)], 6), abs(w - 0.5)))  # ties -> closest to equal weights
    for name, w in [("equal", 0.5), ("val", float(best))]:
        out = a.out.with_name(f"{a.out.name}-{name}")
        out.mkdir(parents=True, exist_ok=True)
        frame = tests[0][["label", "system", "source"]].assign(score=fuse(z_test[0], z_test[1].reindex(tests[0].index), w))
        frame.reset_index()[COLS].to_csv(out / "scores.csv", index=False)
        (out / "config.json").write_text(json.dumps({
            "fusion": name, "weight_on_first": w, "labels": a.labels, "runs": [str(r) for r in a.runs],
            "val_runs": [str(r) for r in a.val_runs], "val_presets": shared, "znorm": dict(zip(a.labels, stats)),
            "val_eer_by_weight": curve}, indent=2))
        print(f"{name}: weight on {a.labels[0]} = {w}, mean val EER {100 * curve[round(w, 2)]:.3f} % -> {out}")


if __name__ == "__main__":
    main()

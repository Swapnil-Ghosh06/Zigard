"""Write <run>/calibration.json: verdict thresholds from the run's val real scores (F18).

    uv run python scripts/calibrate.py --run runs/2026-12-02-xlsr-head-v1 --scores runs/2026-12-02-zigard-v1-pp2/scores.csv

--scores defaults to <run>/scores.csv; a training run has no val rows there, so pass an evaluate.py run of the
same head (it also scores through the live path that predict uses).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.predict import calibrate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--scores", type=Path, help="scores.csv with val rows (default: <run>/scores.csv)")
    args = ap.parse_args()
    scores = args.scores or args.run / "scores.csv"
    s = pd.read_csv(scores)
    reals = s[(s.split == "val") & (s.label == 0)]
    if reals.empty:
        raise SystemExit(f"no val real clips in {scores}")
    cal = {**calibrate(reals.score), "presets": sorted(reals.preset.unique()), "scores": str(scores)}
    (args.run / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()

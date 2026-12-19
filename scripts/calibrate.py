"""Write <run>/calibration.json: val real window scores for the verdict (F18), tied to <run>/head.pt.

    uv run python scripts/calibrate.py --run runs/2026-12-02-xlsr-head-v1 --scores runs/2026-12-02-zigard-v1-pp2/scores.csv

--scores defaults to <run>/scores.csv; a training run has no val rows there, so pass an evaluate.py run of the
same head (it also scores through the live path that predict uses). By default only the phone-codec presets are
used: real narrowband-call audio scores higher than clean audio, so clean reals would set thresholds too low.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.predict import calibrate, file_sha256

PHONE_PRESETS = ["g711_mulaw", "opus_nb"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--scores", type=Path, help="scores.csv with val rows (default: <run>/scores.csv)")
    ap.add_argument("--presets", nargs="+", default=PHONE_PRESETS)
    args = ap.parse_args()
    scores = args.scores or args.run / "scores.csv"
    made_by = scores.parent / "config.json"  # evaluate.py records the head it scored with
    head = json.loads(made_by.read_text()).get("head") if made_by.exists() else None
    if head and Path(head).resolve() != args.run.resolve():
        raise SystemExit(f"{scores} was scored with {head}, not {args.run}: calibrate with that run's own scores")
    s = pd.read_csv(scores)
    reals = s[(s.split == "val") & (s.label == 0) & s.preset.isin(args.presets)]
    if reals.empty:
        raise SystemExit(f"no val real clips for presets {args.presets} in {scores}")
    cal = {**calibrate(reals.score, file_sha256(args.run / "head.pt")),
           "presets": sorted(reals.preset.unique()), "scores": str(scores)}
    (args.run / "calibration.json").write_text(json.dumps(cal, indent=1))
    print({k: v for k, v in cal.items() if k != "real_scores"})


if __name__ == "__main__":
    main()

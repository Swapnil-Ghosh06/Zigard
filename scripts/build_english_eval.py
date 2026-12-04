"""Build the Indian English evaluation manifest (English baseline, evaluation only: nothing here is trained on).

Rows:
- Svarah reals (parts/english_svarah.csv) in `test` (for pseudo calls) and again in `test_unseen` (paired with the
  fakes for EER), like hindi_v4 lists its test reals in both splits.
- MLAAD English fakes (parts/english_mlaad.csv) in `test_unseen`: tools neither Zigard 2 nor Zigard 2 Open trained on.
- hindi_v4 `val` rows unchanged, so each head's Hindi `val` 5%-FNR threshold (FPR@val_thr) is available and the
  cache can copy their features from data/features/xlsr300m_v4.

Also writes data/manifests/speaker_split_svarah.json: the F16 speaker split (70 / 15 / 15, seed 0), fixed now so the
baseline can be re-reported on exactly the speakers F16 will hold out for test.

    uv run python scripts/build_english_eval.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zigard.data.build import english_eval_manifest
from zigard.data.manifest import read_manifest, split_speakers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--hindi", type=Path, default=Path("data/manifests/hindi_v4.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/manifests/english_eval_v1.csv"))
    args = ap.parse_args()
    parts = args.data_dir / "manifests/parts"
    svarah = read_manifest(parts / "english_svarah.csv")
    df = english_eval_manifest(svarah, read_manifest(parts / "english_mlaad.csv"), read_manifest(args.hindi))
    df.to_csv(args.out, index=False)

    mapping = split_speakers(sorted(svarah.speaker.unique()), val_frac=0.15, test_frac=0.15, seed=0)
    split_path = args.data_dir / "manifests/speaker_split_svarah.json"
    split_path.write_text(json.dumps(mapping, indent=1, sort_keys=True))

    print(df.groupby(["split", "label"]).size().to_string())
    print(f"\n{args.out} ({len(df)} rows); {split_path}: "
          f"{pd.Series(mapping).value_counts().to_dict()} speakers")


if __name__ == "__main__":
    main()

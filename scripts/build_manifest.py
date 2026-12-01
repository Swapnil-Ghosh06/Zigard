"""Merge unsplit manifest parts into the split manifest.

    uv run python scripts/build_manifest.py --parts data/manifests/parts/*.csv \\
        --speaker-split data/manifests/speaker_split_hi.json \\
        --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral mlaad/tts_models_multilingual_multi-dataset_bark \\
        --out data/manifests/hindi_v1.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zigard.data.build import build_manifest
from zigard.data.manifest import read_manifest

HELDOUT = ["freevc24", "mlaad/IndicF5", "mlaad/VoxCPM2", "mlaad/Voxtral", "mlaad/tts_models_multilingual_multi-dataset_bark"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", type=Path, required=True)
    ap.add_argument("--speaker-split", type=Path, required=True)
    ap.add_argument("--heldout", nargs="+", default=HELDOUT)
    ap.add_argument("--out", type=Path, default=Path("data/manifests/hindi_v1.csv"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    parts = [read_manifest(p) for p in args.parts]
    fixed = json.loads(args.speaker_split.read_text())
    df = build_manifest(parts, args.heldout, fixed, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["system", "split"]).size().unstack(fill_value=0).to_string())
    print(f"\nmanifest: {args.out} ({len(df)} rows, {df.speaker.nunique()} speakers); leak check passed")


if __name__ == "__main__":
    main()

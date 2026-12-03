"""Merge unsplit manifest parts into the split manifest.

    uv run python scripts/build_manifest.py --parts data/manifests/parts/*.csv \\
        --speaker-split data/manifests/speaker_split_hi.json [data/manifests/speaker_split_fleurs.json] \\
        --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral mlaad/tts_models_multilingual_multi-dataset_bark \\
        --out data/manifests/hindi_v1.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zigard.data.build import build_manifest
from zigard.data.manifest import read_manifest
from zigard.data.sources import drop_short

HELDOUT = ["freevc24", "mlaad/IndicF5", "mlaad/VoxCPM2", "mlaad/Voxtral", "mlaad/tts_models_multilingual_multi-dataset_bark",
           "indicf5_own"]  # F13: IndicF5 (own generation) is the held-out tool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", type=Path, required=True)
    ap.add_argument("--speaker-split", nargs="+", type=Path, required=True,
                    help="JSON speaker -> split maps (merged; a speaker mapped to two splits is an error)")
    ap.add_argument("--heldout", nargs="+", default=HELDOUT)
    ap.add_argument("--out", type=Path, default=Path("data/manifests/hindi_v1.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-seconds", type=float, default=4.0,
                    help="drop clips with less speech than the model window after trimming (avoids tiling)")
    args = ap.parse_args()

    parts = []
    for p in args.parts:
        kept, dropped = drop_short(read_manifest(p), args.min_seconds)
        if len(dropped):
            print(f"{p.name}: dropped {len(dropped)} clips under {args.min_seconds}s after trimming:",
                  dropped.groupby("system").size().to_dict())
        parts.append(kept)
    fixed: dict[str, str] = {}
    for path in args.speaker_split:
        for spk, split in json.loads(path.read_text()).items():
            if fixed.setdefault(spk, split) != split:
                raise SystemExit(f"{spk} is mapped to both {fixed[spk]} and {split} ({path})")
    df = build_manifest(parts, args.heldout, fixed, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["system", "split"]).size().unstack(fill_value=0).to_string())
    print(f"\nmanifest: {args.out} ({len(df)} rows, {df.speaker.nunique()} speakers); leak check passed")


if __name__ == "__main__":
    main()

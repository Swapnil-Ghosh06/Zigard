"""Demo-level check (F13): ~60 s pseudo calls -> verdict counts per group, for several heads at once.

Real calls = one test speaker's clips, fake calls = one test_unseen system's clips (zigard.eval.calls), joined and
passed through a phone preset (default g711_mulaw), then windowed exactly as predict does. Each window is encoded
once by XLS-R and scored by every head; each head's verdict uses its own calibration.json.

    uv run python scripts/pseudo_calls.py --manifest data/manifests/hindi_v3.csv \
        --runs runs/2026-12-02-xlsr-head-v1 runs/<v2> runs/<v2c> --labels v1 v2 v2c --out runs/<date>-pseudo-calls

F21: add --fake-test-systems mlaad/Voxtral for calls of a now-seen tool from its (unseen) test speakers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import soundfile as sf

from zigard.channel.simulator import PRESETS
from zigard.data.audio import load_clip
from zigard.data.manifest import read_manifest
from zigard.eval.calls import build_calls, score_calls
from zigard.models.head import load_head
from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder
from zigard.predict import MAX_SECONDS, check_calibration, file_sha256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--preset", default="g711_mulaw", choices=sorted(PRESETS))
    ap.add_argument("--max-per-group", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--fake-test-systems", nargs="*", default=[],
                    help="also make fake calls from these systems' test clips (seen tools, unseen speakers; F21)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.labels) != len(args.runs):
        ap.error("--labels needs one label per --runs entry")

    heads, cals = [], []
    for run in args.runs:
        cal = json.loads((run / "calibration.json").read_text())
        check_calibration(cal, file_sha256(run / "head.pt"))
        heads.append(load_head(run))
        cals.append(cal)
    calls = build_calls(read_manifest(args.manifest), lambda p: sf.info(p).duration, args.seconds, args.max_per_group,
                        fake_test_systems=args.fake_test_systems)
    print(f"{len(calls)} calls: {pd.Series([c.group for c in calls]).value_counts().sort_index().to_dict()}", flush=True)
    encoder = SSLEncoder(DEFAULT_ENCODER)
    df = score_calls(calls, lambda p: load_clip(p, max_seconds=MAX_SECONDS), encoder.encode,
                     list(zip(args.labels, heads, cals)), preset=args.preset)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "calls.csv", index=False)
    counts = df.groupby(["model", "group", "verdict"]).size().unstack(fill_value=0)
    counts.to_csv(args.out / "verdicts.csv")
    print(counts.to_string())


if __name__ == "__main__":
    main()

"""Real-world false-alarm check (F22): how often real people's recordings get "unsure" / "likely cloned".

Scores real recordings the way the demo scores an upload (whole file, 4 s speech windows, max window, each head's
calibration.json), by default with NO phone-channel simulation. One row per recording and model.

    uv run python scripts/realworld_check.py --manifest data/manifests/hindi_v4.csv --split test \\
        --sources lahaja indicvoices --per-source 200 \\
        --runs runs/2026-12-03-xlsr-head-v2-v4 runs/2026-12-02-xlsr-head-v1 --labels v2 v1 \\
        --out runs/<date>-realworld-baseline

--mode calls joins one speaker's clips into ~60 s recordings instead (like scripts/pseudo_calls.py, reals only).
--preset g711_mulaw passes every recording through that phone preset first.
--condition browser_mp3 (or another zigard.channel.recording condition) simulates an everyday recording first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import soundfile as sf

from zigard.channel.recording import RECORDING_CONDITIONS
from zigard.channel.simulator import PRESETS
from zigard.data.audio import load_clip
from zigard.data.manifest import read_manifest
from zigard.eval.calls import build_calls, clip_calls, score_calls
from zigard.models.head import load_head
from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder
from zigard.predict import MAX_SECONDS, check_calibration, file_sha256

VERDICTS = ["likely real", "unsure", "likely cloned", "no speech"]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per model x group: n and % of each verdict, % whose worst window is the first one."""
    rows = []
    for (model, group), g in df.groupby(["model", "group"], sort=True):
        row = dict(model=model, group=group, n=len(g))
        for v in VERDICTS:
            row[f"% {v}"] = round(100 * (g.verdict == v).mean(), 1)
        scored = g[g.verdict != "no speech"]
        row["% worst window first"] = round(100 * (scored.worst_start_s == 0).mean(), 1) if len(scored) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--per-source", type=int, default=200, help="clips (or calls) per source")
    ap.add_argument("--mode", choices=["clips", "calls"], default="clips")
    ap.add_argument("--seconds", type=float, default=60.0, help="call length for --mode calls")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="phone preset to apply first (default: none, as uploaded)")
    ap.add_argument("--condition", choices=sorted(RECORDING_CONDITIONS),
                    help="everyday recording condition to simulate first (F22; default: none)")
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.labels) != len(args.runs):
        ap.error("--labels needs one label per --runs entry")

    heads = []
    for label, run in zip(args.labels, args.runs):
        cal = json.loads((run / "calibration.json").read_text())
        check_calibration(cal, file_sha256(run / "head.pt"))
        heads.append((label, load_head(run), cal))
    manifest = read_manifest(args.manifest)
    if args.mode == "clips":
        calls = clip_calls(manifest, args.split, args.sources, args.per_source, seed=args.seed)
    else:
        m = manifest[(manifest.label == 0) & manifest.source.isin(args.sources)]
        m = m.assign(split=m.split.replace({args.split: "test"})) if args.split != "test" else m
        calls = build_calls(m, lambda p: sf.info(p).duration, args.seconds, args.per_source)
    print(f"{len(calls)} recordings: {pd.Series([c.group for c in calls]).value_counts().sort_index().to_dict()}",
          flush=True)
    encoder = SSLEncoder(DEFAULT_ENCODER)
    df = score_calls(calls, lambda p: load_clip(p, max_seconds=MAX_SECONDS), encoder.encode, heads,
                     preset=args.preset, seed=args.seed, progress_every=100, condition=args.condition)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "recordings.csv", index=False)
    table = summary(df)
    table.to_csv(args.out / "summary.csv", index=False)
    (args.out / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                       "runs": [str(r) for r in args.runs]}, indent=1))
    print(table.to_string(index=False))
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()

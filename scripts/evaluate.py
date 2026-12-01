"""Evaluate a model on a manifest across phone-channel presets.

Models: `constant` (EER 0.5, a wiring check) and `aasist` (published AASIST, zero-shot;
run `scripts/download_weights.py aasist` first).

    uv run python scripts/evaluate.py --manifest data/manifests/x.csv --presets clean g711_mulaw --run-name dummy
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from zigard.channel.simulator import PRESETS
from zigard.data.manifest import read_manifest
from zigard.eval.harness import save_run, score_clips, summarize, summarize_by_system

def _constant():
    return lambda batch: torch.zeros(len(batch["wav"]))


def _aasist():
    from zigard.models.aasist import AASISTDetector
    from zigard.models.base import detector_score_fn
    return detector_score_fn(AASISTDetector())


MODELS = {"constant": _constant, "aasist": _aasist}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--presets", nargs="+", default=["clean", "g711_mulaw"], choices=sorted(PRESETS))
    ap.add_argument("--model", default="constant", choices=sorted(MODELS))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", default=Path("runs"), type=Path)
    ap.add_argument("--raw-control", action="store_true",
                    help="aasist only: also score AASIST's own input recipe (no Zigard preprocessing) as preset 'raw'")
    args = ap.parse_args()

    manifest = read_manifest(args.manifest)
    frame = score_clips(MODELS[args.model](), manifest, args.presets)
    if args.raw_control:
        frame = pd.concat([frame, _aasist_raw(manifest)], ignore_index=True)
    results = summarize(frame)
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    save_run(run_dir, results, {"manifest": str(args.manifest), "presets": args.presets, "model": args.model,
                                "raw_control": args.raw_control})
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "score"]].to_csv(run_dir / "scores.csv", index=False)
    print(results[results.language == "all"].to_string(index=False))
    print(f"\nsaved to {run_dir}")


def _aasist_raw(manifest: pd.DataFrame, splits=("test", "test_unseen"), batch_size: int = 16) -> pd.DataFrame:
    from zigard.models.aasist import AASISTDetector, raw_clip
    from zigard.models.base import detector_score_fn
    score = detector_score_fn(AASISTDetector())
    frames = []
    for split in splits:
        sub = manifest[manifest.split == split].reset_index(drop=True)
        scores = []
        for i in range(0, len(sub), batch_size):
            wav = torch.from_numpy(np.stack([raw_clip(p) for p in sub.path[i:i + batch_size]]))
            scores.append(score({"wav": wav}).numpy())
        frames.append(sub.assign(preset="raw", score=np.concatenate(scores)))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    main()

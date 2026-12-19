"""Evaluate a model on a manifest across phone-channel presets.

Models: `constant` (EER 0.5, a wiring check), `aasist` (published AASIST, zero-shot;
run `scripts/download_weights.py aasist` first), `zigard` (XLS-R run live + the head of
a training run, `--head runs/<date>-xlsr-head-v0`) and the outside Hugging Face detectors of
`zigard.models.hf_classifier.HF_DETECTORS` (zero-shot, for the external benchmark).
`--sample <csv>` scores only the manifest rows whose path is listed (see make_benchmark_sample.py).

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
from zigard.provenance import run_provenance
from zigard.eval.harness import score_clips, write_eval_run

def _constant():
    return lambda batch: torch.zeros(len(batch["wav"]))


def _aasist(weights: Path | None = None):
    from zigard.models.aasist import WEIGHTS_PATH, AASISTDetector
    from zigard.models.base import detector_score_fn
    return detector_score_fn(AASISTDetector(weights or WEIGHTS_PATH))


def _zigard(head_dir: Path):
    from zigard.models.base import detector_score_fn
    from zigard.models.head import XLSRDetector, load_head, run_encoder_name
    from zigard.models.ssl import SSLEncoder
    return detector_score_fn(XLSRDetector(SSLEncoder(run_encoder_name(head_dir)), load_head(head_dir)))


def _hf(name: str):
    from zigard.models.base import detector_score_fn
    from zigard.models.hf_classifier import HF_DETECTORS, HFClassifierDetector
    return lambda: detector_score_fn(HFClassifierDetector(HF_DETECTORS[name]))


def _hf_models() -> dict:
    from zigard.models.hf_classifier import HF_DETECTORS
    return {name: _hf(name) for name in HF_DETECTORS}


MODELS = {"constant": _constant, "aasist": _aasist, "zigard": _zigard, **_hf_models()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--presets", nargs="+", default=["clean", "g711_mulaw"], choices=sorted(PRESETS))
    ap.add_argument("--model", default="constant", choices=sorted(MODELS))
    ap.add_argument("--head", type=Path, help="zigard only: training run directory with head.pt + config.json")
    ap.add_argument("--weights", type=Path, help="aasist only: a fine-tuned state dict (e.g. runs/<date>-aasist-ft-v4/aasist_ft.pt)")
    ap.add_argument("--splits", nargs="+", default=["test", "test_unseen"])
    ap.add_argument("--sample", type=Path, help="csv with a `path` column: score only those manifest rows")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", default=Path("runs"), type=Path)
    ap.add_argument("--raw-control", action="store_true",
                    help="aasist only: also score AASIST's own input recipe (no Zigard preprocessing) as preset 'raw'")
    args = ap.parse_args()

    if (args.model == "zigard") != (args.head is not None):
        ap.error("--head is required with --model zigard and only valid with it")
    if args.weights and args.model != "aasist":
        ap.error("--weights is only valid with --model aasist")
    provenance = run_provenance()  # taken at start: the code that actually runs
    manifest = read_manifest(args.manifest)
    if args.sample:
        keep = set(pd.read_csv(args.sample).path)
        manifest = manifest[manifest.path.isin(keep)].reset_index(drop=True)
    model = (MODELS[args.model](args.head) if args.model == "zigard"
             else _aasist(args.weights) if args.model == "aasist" else MODELS[args.model]())
    frame = score_clips(model, manifest, args.presets, splits=tuple(args.splits))
    failures = frame.attrs.pop("failures")
    if args.raw_control:
        frame = pd.concat([frame, _aasist_raw(manifest)], ignore_index=True)
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    results = write_eval_run(frame, run_dir, {"manifest": str(args.manifest), "presets": args.presets,
                                              "model": args.model, "sample": str(args.sample) if args.sample else None, "raw_control": args.raw_control,
                                              "splits": args.splits, "head": str(args.head) if args.head else None,
                                              "weights": str(args.weights) if args.weights else None,
                                              "n_failed": len(failures)}, provenance=provenance)
    if len(failures):
        failures.to_csv(run_dir / "failures.csv", index=False)
        print(f"{len(failures)} clips failed to load; see {run_dir / 'failures.csv'}")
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

"""Evaluate a model on a manifest across phone-channel presets.

Until the models plan lands, the only model is `constant` (EER should be 0.5): a sanity check
that the data, channel simulator and metrics are wired up end to end.

    uv run python scripts/evaluate.py --manifest data/manifests/x.csv --presets clean g711_mulaw --run-name dummy
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import torch

from zigard.channel.simulator import PRESETS
from zigard.data.manifest import read_manifest
from zigard.eval.harness import evaluate, save_run

MODELS = {"constant": lambda batch: torch.zeros(len(batch["label"]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--presets", nargs="+", default=["clean", "g711_mulaw"], choices=sorted(PRESETS))
    ap.add_argument("--model", default="constant", choices=sorted(MODELS))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", default=Path("runs"), type=Path)
    args = ap.parse_args()

    results = evaluate(MODELS[args.model], read_manifest(args.manifest), args.presets)
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    save_run(run_dir, results, {"manifest": str(args.manifest), "presets": args.presets, "model": args.model})
    print(results.to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()

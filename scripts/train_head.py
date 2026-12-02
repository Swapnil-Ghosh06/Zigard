"""Train Zigard v0 (frozen XLS-R + LayerWeightedHead) on cached features and evaluate it.

    uv run python scripts/train_head.py --features data/features/xlsr300m \\
        --manifest data/manifests/hindi_v1.csv --run-name xlsr-head-v0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import date
from pathlib import Path

import torch

from zigard.channel.simulator import PRESETS
from zigard.data.manifest import read_manifest
from zigard.provenance import run_provenance
from zigard.eval.harness import save_run, summarize, summarize_by_system
from zigard.features.cache import FeatureStore
from zigard.models.ssl import DEFAULT_ENCODER
from zigard.train.train_head import HeadConfig, score_features, train_head


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/xlsr300m"))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=HeadConfig.epochs)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    provenance = run_provenance()  # taken at start: the code that actually runs
    manifest = read_manifest(args.manifest)
    store = FeatureStore.open(args.features, DEFAULT_ENCODER, args.manifest, clip_seconds=4.0)
    cfg = HeadConfig(epochs=args.epochs, seed=args.seed)
    head, history = train_head(store, manifest, cfg)
    print(history.to_string(index=False))

    frame = score_features(head, store, manifest, sorted(PRESETS))
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    results = summarize(frame)
    save_run(run_dir, results, {"model": "xlsr-head", "encoder": DEFAULT_ENCODER, "manifest": str(args.manifest),
                                **dataclasses.asdict(cfg)}, store_meta=store.meta, provenance=provenance)
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "score"]].to_csv(run_dir / "scores.csv", index=False)
    history.to_csv(run_dir / "history.csv", index=False)
    torch.save(head.state_dict(), run_dir / "head.pt")
    (run_dir / "layer_weights.json").write_text(json.dumps(head.layer_weights().tolist()))
    print(results[results.language == "all"].to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()

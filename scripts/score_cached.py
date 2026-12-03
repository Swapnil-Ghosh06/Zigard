"""Score a trained head on cached features (F13): the evaluate.py outputs without re-running XLS-R.

The cache's fixed crops are the same ones evaluate.py feeds the encoder (verified identical features), so the
scores match a live evaluate.py run for the cached presets.

    uv run python scripts/score_cached.py --head runs/2026-12-02-xlsr-head-v1 --run-name v1-on-v4 \
        --manifest data/manifests/hindi_v4.csv --features data/features/xlsr300m_v4 \
        --splits val test test_unseen --presets clean g711_mulaw opus_nb
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from zigard.data.manifest import read_manifest
from zigard.eval.harness import write_eval_run
from zigard.features.cache import FeatureStore
from zigard.models.head import load_head
from zigard.models.ssl import DEFAULT_ENCODER
from zigard.provenance import run_provenance
from zigard.train.train_head import score_features


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True, help="training run dir with head.pt + config.json")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_unseen"])
    ap.add_argument("--presets", nargs="+", default=["clean", "g711_mulaw", "opus_nb"])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    provenance = run_provenance()
    manifest = read_manifest(args.manifest)
    store = FeatureStore.open(args.features, DEFAULT_ENCODER, args.manifest, clip_seconds=4.0)
    head = load_head(args.head)
    frames = []
    for split in args.splits:  # val is cached for fewer presets: score each split on what it has
        presets = [p for p in args.presets if store.has(split, p)]
        frames.append(score_features(head, store, manifest, presets, splits=(split,)))
    frame = pd.concat(frames, ignore_index=True)
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    results = write_eval_run(frame, run_dir, {"model": "zigard", "scored_from": "feature cache",
                                              "head": str(args.head), "manifest": str(args.manifest),
                                              "splits": args.splits, "presets": args.presets, "n_failed": 0},
                             provenance=provenance, store_meta=store.meta)
    print(results[results.language == "all"].to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()

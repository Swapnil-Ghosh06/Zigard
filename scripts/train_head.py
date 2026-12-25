"""Train Zigard v0 (frozen XLS-R + LayerWeightedHead) on cached features and evaluate it.

    uv run python scripts/train_head.py --features data/features/xlsr300m_v4 \\
        --manifest data/manifests/hindi_v4.csv --presets clean g711_mulaw opus_nb --run-name xlsr-head-v2-v4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import date
from pathlib import Path

import pandas as pd
import torch

from zigard.channel.simulator import PRESETS
from zigard.data.manifest import read_manifest
from zigard.provenance import run_provenance
from zigard.data.sources import commercial_mask, family_mask, path_prefix_mask
from zigard.eval.harness import save_run, summarize, summarize_by_system
from zigard.features.cache import FeatureStore
from zigard.models.ssl import DEFAULT_ENCODER
from zigard.train.train_head import HeadConfig, score_features, train_head


CACHE_PRESETS = ["clean", "g711_mulaw", "opus_nb"]  # what data/features/xlsr300m_v4 holds (F21; same as v3)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/xlsr300m_v5"))  # v4 deleted 2026-12-20 (F38)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=HeadConfig.epochs)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--commercial-only", action="store_true",
                    help="train/val only on commercially licensed sources (zigard.data.sources.COMMERCIAL_SOURCES)")
    ap.add_argument("--presets", nargs="+", default=CACHE_PRESETS, choices=sorted(PRESETS),
                    help="train and score on these cached presets (the cache must hold them for train/test splits)")
    ap.add_argument("--loss", choices=["bce", "ocsoftmax"], default="bce", help="ocsoftmax = one-class head")
    ap.add_argument("--exclude-family", help="leave this tool family out of train/val (leave-one-family-out)")
    ap.add_argument("--exclude-paths", nargs="+", default=[], metavar="PREFIX",
                    help="F44: leave train/val clips whose path starts with PREFIX out (e.g. copies/snac)")
    ap.add_argument("--score-splits", nargs="+", default=["test", "test_unseen"], help="F44: splits to score after training")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER, help="the frozen encoder the --features cache was built with")
    ap.add_argument("--layers", type=int, help="F41: use hidden states 0..N only (half-size encoder test)")
    ap.add_argument("--teacher", type=Path, help="F41: CSV split,preset,path,score of a teacher on the train split")
    ap.add_argument("--distill-weight", type=float, default=0.0, help="F41: weight of the pull towards --teacher")
    ap.add_argument("--min-epochs", type=int, default=HeadConfig.min_epochs,
                    help="F42: pick the best epoch (and count early stopping) only from this epoch on")
    ap.add_argument("--swa-from", type=int, help="F42: no early stopping; average the weights of epochs N..end")
    args = ap.parse_args()
    if (args.distill_weight > 0) != (args.teacher is not None):
        ap.error("--teacher and --distill-weight > 0 go together")

    provenance = run_provenance()  # taken at start: the code that actually runs
    manifest = read_manifest(args.manifest)
    store = FeatureStore.open(args.features, args.encoder, args.manifest, clip_seconds=4.0)
    cfg = HeadConfig(epochs=args.epochs, seed=args.seed, presets=sorted(args.presets), loss=args.loss,
                     layers=args.layers, distill_weight=args.distill_weight,
                     min_epochs=args.min_epochs, swa_from=args.swa_from)
    mask = pd.Series(True, index=manifest.index)
    if args.commercial_only:
        mask &= commercial_mask(manifest)
    if args.exclude_family:
        mask &= family_mask(manifest, args.exclude_family)
    if args.exclude_paths:
        mask &= path_prefix_mask(manifest, args.exclude_paths)
    teacher = pd.read_csv(args.teacher) if args.teacher else None
    head, history = train_head(store, manifest, cfg, train_mask=mask, teacher=teacher)
    print(history.to_string(index=False))

    frame = score_features(head, store, manifest, cfg.presets, splits=tuple(args.score_splits))
    run_dir = args.runs_dir / f"{date.today().isoformat()}-{args.run_name}"
    results = summarize(frame)
    save_run(run_dir, results, {"model": "xlsr-head", "encoder": args.encoder, "manifest": str(args.manifest),
                                **dataclasses.asdict(cfg), "commercial_only": args.commercial_only,
                                "exclude_family": args.exclude_family, "exclude_paths": args.exclude_paths, "n_train_val_masked": int((~mask).sum()),
                                "teacher": str(args.teacher) if args.teacher else None},
             store_meta=store.meta, provenance=provenance)
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "score"]].to_csv(run_dir / "scores.csv", index=False)
    history.to_csv(run_dir / "history.csv", index=False)
    torch.save(head.state_dict(), run_dir / "head.pt")
    (run_dir / "layer_weights.json").write_text(json.dumps(head.layer_weights().tolist()))
    print(results[results.language == "all"].to_string(index=False))
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()

"""Run every clip x channel preset through the frozen XLS-R encoder once and cache the features.

Resumable: (split, preset) files that already exist are skipped.

    uv run python scripts/cache_features.py --manifest data/manifests/hindi_v1.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from zigard.channel.simulator import PRESETS
from zigard.data.dataset import ClipDataset
from zigard.data.manifest import read_manifest
from zigard.features.cache import FeatureStore
from zigard.features.encode import encode_split
from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder

CLIP_SECONDS = 4.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/features/xlsr300m"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "test_unseen"])
    ap.add_argument("--presets", nargs="+", default=sorted(PRESETS), choices=sorted(PRESETS))
    ap.add_argument("--val-presets", nargs="+", default=["clean", "g711_mulaw"], choices=sorted(PRESETS),
                    help="val only feeds early stopping, which uses these presets")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4,
                    help="threads loading clips + running ffmpeg (DataLoader worker processes hung next to MPS)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips per split (speed test)")
    args = ap.parse_args()

    # each loader thread would otherwise start its own pool of torch CPU threads and starve the
    # thread that feeds the GPU (measured: 4.6 clips/s with the default, encoder alone does ~13.8)
    torch.set_num_threads(1)
    manifest = read_manifest(args.manifest)
    store = FeatureStore.open(args.out, DEFAULT_ENCODER, args.manifest, CLIP_SECONDS)
    encoder = SSLEncoder(DEFAULT_ENCODER)
    print(f"encoder on {encoder.device}", flush=True)
    for split in args.splits:
        for preset in (args.val_presets if split == "val" else args.presets):
            if store.has(split, preset) and not args.limit:
                print(f"{split}/{preset}: cached, skipping", flush=True)
                continue
            ds = ClipDataset(manifest, split, channel=preset, clip_seconds=CLIP_SECONDS, deterministic=True)
            if args.limit:
                ds.df = ds.df.head(args.limit)
            t0 = time.time()
            feats, idx, failures = encode_split(ds, encoder.encode, args.batch_size, args.workers,
                                                progress=f"{split}/{preset}")
            rate = len(ds) / max(time.time() - t0, 1e-9)
            if not args.limit:
                store.write(split, preset, feats, idx)
                store.write_failures(split, preset, failures)
            print(f"{split}/{preset}: {len(idx)} clips, {len(failures)} failed, {rate:.1f} clips/s", flush=True)
            for f in failures.itertuples():
                print(f"    failed {f.stage}: {f.path}: {f.error}", flush=True)


if __name__ == "__main__":
    main()

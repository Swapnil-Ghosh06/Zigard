"""Run every clip x channel preset through the frozen XLS-R encoder once and cache the features.

Resumable: (split, preset) files that already exist are skipped.

    uv run python scripts/cache_features.py --manifest data/manifests/hindi_v1.csv

--reuse OLD_DIR --reuse-manifest OLD_MANIFEST (F13): write a NEW cache (--out) for a larger manifest, copying each
clip's features from OLD_DIR by file path (same split only) and encoding only clips it lacks. OLD_DIR is read, never
changed. Only noise-free presets can be reused (noise is seeded by split position). test_unseen also copies
noise-free presets of the same clips from this cache's test split (run test before test_unseen).

    uv run python scripts/cache_features.py --manifest data/manifests/<new>.csv --out data/features/<new cache> \
        --reuse data/features/<old cache> --reuse-manifest data/manifests/<old>.csv \
        --splits train --presets clean g711_mulaw opus_nb --val-presets clean g711_mulaw

(F13 built data/features/xlsr300m_v3 this way from the hindi_v2 cache; both since deleted.)

--reuse-any-split (F21): also copy from the old cache's OTHER splits, for clips whose split changed (a held-out
swap). Valid because a noise-free preset's features depend only on the file: fixed onset crop, deterministic codec.

    uv run python scripts/cache_features.py --manifest data/manifests/hindi_v4.csv --out data/features/xlsr300m_v4 \
        --reuse data/features/xlsr300m_v3 --reuse-manifest data/manifests/hindi_v3.csv --reuse-any-split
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
from zigard.features.encode import (encode_split, encode_split_reusing, merge_sources, pick_by_path,
                                    reusable_preset)
from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder

CLIP_SECONDS = 4.0
SAME_CLIPS = {"test_unseen": "test"}  # test_unseen reals are the test reals: copy noise-free presets, do not re-encode


CACHE_PRESETS = ["clean", "g711_mulaw", "opus_nb"]  # what data/features/xlsr300m_v4 holds (F21; same as v3)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/features/xlsr300m_v5"))  # = hindi_v5 (F37); v4 deleted
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "test_unseen"])
    ap.add_argument("--presets", nargs="+", default=CACHE_PRESETS, choices=sorted(PRESETS))
    ap.add_argument("--val-presets", nargs="+", default=["clean", "g711_mulaw"], choices=sorted(PRESETS),
                    help="val only feeds early stopping, which uses these presets")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4,
                    help="threads loading clips + running ffmpeg (DataLoader worker processes hung next to MPS)")
    ap.add_argument("--reuse", type=Path, help="old cache dir to copy features from (read only)")
    ap.add_argument("--reuse-manifest", type=Path, help="the manifest --reuse was built from")
    ap.add_argument("--reuse-any-split", action="store_true",
                    help="with --reuse: also copy clips cached under another split of the old cache (moved clips)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips per split (speed test)")
    args = ap.parse_args()

    # each loader thread would otherwise start its own pool of torch CPU threads and starve the
    # thread that feeds the GPU (measured: 4.6 clips/s with the default, encoder alone does ~13.8)
    torch.set_num_threads(1)
    manifest = read_manifest(args.manifest)
    old = old_manifest = None
    if args.reuse:
        if not args.reuse_manifest or args.reuse.resolve() == args.out.resolve():
            raise SystemExit("--reuse needs --reuse-manifest and an --out different from the old cache")
        old = FeatureStore.open_old(args.reuse, DEFAULT_ENCODER, args.reuse_manifest, CLIP_SECONDS)
        old_manifest = read_manifest(args.reuse_manifest)
        bad = [p for p in set(args.presets) | set(args.val_presets) if not reusable_preset(p)]
        if bad:
            raise SystemExit(f"--reuse cannot copy noisy presets {bad}: their noise is seeded by split position")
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
            reused, sources = 0, []
            if old is not None and args.reuse_any_split:
                order = [split, *(s for s in ("train", "val", "test", "test_unseen") if s != split)]
                lazy = ((old_manifest[old_manifest.split == s].path.tolist(), *old.read(s, preset))
                        for s in order if old.has(s, preset))
                picked = pick_by_path(ds.df.path.tolist(), lazy)
                if picked[0]:  # nothing found: encode everything (an empty source would not merge)
                    sources.append(picked)
            elif old is not None and old.has(split, preset):
                sources.append((old_manifest[old_manifest.split == split].path.tolist(), *old.read(split, preset)))
            same = SAME_CLIPS.get(split)
            if same and reusable_preset(preset) and store.has(same, preset) and not args.limit:
                sources.append((manifest[manifest.split == same].path.tolist(), *store.read(same, preset)))
            if sources:
                feats, idx, failures, reused = encode_split_reusing(
                    ds, encoder.encode, *merge_sources(sources), args.batch_size, args.workers,
                    progress=f"{split}/{preset}")
            else:
                feats, idx, failures = encode_split(ds, encoder.encode, args.batch_size, args.workers,
                                                    progress=f"{split}/{preset}")
            rate = (len(ds) - reused) / max(time.time() - t0, 1e-9)
            if not args.limit:
                store.write(split, preset, feats, idx)
                store.write_failures(split, preset, failures)
            print(f"{split}/{preset}: {len(idx)} clips ({reused} reused), {len(failures)} failed, "
                  f"{rate:.1f} clips/s encoded, {time.time() - t0:.0f}s", flush=True)
            for f in failures.itertuples():
                print(f"    failed {f.stage}: {f.path}: {f.error}", flush=True)


if __name__ == "__main__":
    main()

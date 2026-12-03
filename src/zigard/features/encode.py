"""Encode every clip of a dataset in batches, tolerating clips that fail to load or encode."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

FAILURE_COLUMNS = ["idx", "path", "stage", "error"]


def load_with_retry(ds, i: int):
    """ds[i], retried once; returns (item, None) or (None, error)."""
    for attempt in range(2):
        try:
            return ds[i], None
        except Exception as e:  # noqa: BLE001 - any failure of one clip must not stop the split
            err = e
    return None, err


def encode_split(
    ds,
    encode: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int = 8,
    workers: int = 4,
    progress: str = "",
    every: int = 1000,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """-> (features float16 [N', ...], idx [N'], failures). Loading runs in a thread pool ahead of the encoder."""
    feats, idxs, failures = [], [], []
    paths = ds.df.path.tolist() if hasattr(ds, "df") else [None] * len(ds)

    def fail(i, stage, err):
        failures.append(dict(idx=i, path=paths[i], stage=stage, error=f"{type(err).__name__}: {err}"))

    def flush(batch):  # batch: (position in ds, item); failures record the ds position, like load failures
        try:
            out = [encode(torch.stack([b["wav"] for _, b in batch])).numpy()]
            good = [b for _, b in batch]
        except Exception:  # noqa: BLE001 - isolate the bad clip by encoding one at a time
            out, good = [], []
            for j, b in batch:
                try:
                    out.append(encode(b["wav"][None]).numpy())
                    good.append(b)
                except Exception as e:  # noqa: BLE001
                    fail(j, "encode", e)
        if good:
            feats.append(np.concatenate(out).astype(np.float16))
            idxs.append(np.array([int(b["idx"]) for b in good], dtype=np.int64))

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        batch = []
        for i, (item, err) in enumerate(pool.map(lambda j: load_with_retry(ds, j), range(len(ds))), 1):
            if err is not None:
                fail(i - 1, "load", err)
            else:
                batch.append((i - 1, item))
            if len(batch) == batch_size or (i == len(ds) and batch):
                flush(batch)
                batch = []
            if progress and i % every == 0:
                print(f"  {progress}: {i}/{len(ds)}, {i / (time.time() - t0):.1f} clips/s", flush=True)
    if feats:
        return np.concatenate(feats), np.concatenate(idxs), pd.DataFrame(failures, columns=FAILURE_COLUMNS)
    return np.zeros((0,), np.float16), np.zeros(0, np.int64), pd.DataFrame(failures, columns=FAILURE_COLUMNS)


def reusable_preset(preset: str) -> bool:
    """Whether a preset's features can be copied between manifests by file path.

    Fixed crops start at speech onset and codecs are deterministic, but added noise is seeded by the clip's
    position in its split, which changes when a manifest gains rows.
    """
    from zigard.channel.simulator import PRESETS

    return PRESETS[preset].snr_db is None


class _Positions:
    """The rows `positions` of a ClipDataset-like `ds`; items keep their split position as "idx"."""

    def __init__(self, ds, positions: np.ndarray) -> None:
        self.ds, self.positions = ds, positions
        self.df = ds.df.iloc[positions].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        return self.ds[int(self.positions[j])]


def encode_split_reusing(
    ds,
    encode: Callable[[torch.Tensor], torch.Tensor],
    old_paths: list[str],
    old_feats: np.ndarray,
    old_idx: np.ndarray,
    batch_size: int = 8,
    workers: int = 4,
    progress: str = "",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, int]:
    """encode_split, but clips already cached for the same split of an older manifest are copied by file path.

    `old_paths` = the old split's paths by position; (`old_feats`, `old_idx`) = its cached features.
    -> (features, idx sorted by split position, failures with split positions, number of clips copied).
    """
    old_row = {old_paths[int(i)]: r for r, i in enumerate(old_idx)}
    paths = ds.df.path.tolist()
    hit = np.array([p in old_row for p in paths], dtype=bool)
    reused_pos = np.flatnonzero(hit)
    todo = np.flatnonzero(~hit)
    feats, idx, failures = encode_split(_Positions(ds, todo), encode, batch_size, workers, progress=progress)
    if len(failures):
        failures["idx"] = todo[failures.idx.to_numpy()]
    parts_f = [old_feats[[old_row[paths[p]] for p in reused_pos]].astype(np.float16)] if len(reused_pos) else []
    parts_i = [reused_pos.astype(np.int64)] if len(reused_pos) else []
    if len(idx):
        parts_f.append(feats)
        parts_i.append(idx)
    if not parts_f:
        return feats, idx, failures, 0
    all_f, all_i = np.concatenate(parts_f), np.concatenate(parts_i)
    order = np.argsort(all_i, kind="stable")
    return all_f[order], all_i[order], failures, len(reused_pos)


def merge_sources(sources: list[tuple[list[str], np.ndarray, np.ndarray]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Several (paths, feats, idx) caches -> one, for encode_split_reusing; a path in two sources keeps the first."""
    paths, feats, idx, seen = [], [], [], set()
    for src_paths, src_feats, src_idx in sources:
        keep = [r for r, i in enumerate(src_idx) if src_paths[int(i)] not in seen]
        for r in keep:
            seen.add(src_paths[int(src_idx[r])])
        idx.append(len(paths) + np.asarray(src_idx, dtype=np.int64)[keep])
        feats.append(np.asarray(src_feats)[keep])
        paths.extend(src_paths)
    return paths, np.concatenate(feats), np.concatenate(idx)


def pick_by_path(wanted: list[str], sources) -> tuple[list[str], np.ndarray, np.ndarray]:
    """From (paths, feats, idx) caches tried in order (an iterable, read lazily), keep only rows whose path is in
    `wanted`, first source wins; stops reading once every wanted path is found (F21: reuse across splits).
    -> one (paths, feats, idx) for merge_sources / encode_split_reusing."""
    need, paths, feats = set(wanted), [], []
    for src_paths, src_feats, src_idx in sources:
        rows = []
        for r, i in enumerate(src_idx):
            p = src_paths[int(i)]
            if p in need:
                need.discard(p)
                rows.append(r)
                paths.append(p)
        if rows:
            feats.append(np.asarray(src_feats)[rows])
        if not need:
            break
    if not feats:
        return [], np.zeros((0,), np.float16), np.zeros(0, np.int64)
    return paths, np.concatenate(feats), np.arange(len(paths), dtype=np.int64)

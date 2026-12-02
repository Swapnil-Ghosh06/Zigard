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

    def flush(batch):
        try:
            out = [encode(torch.stack([b["wav"] for b in batch])).numpy()]
            good = batch
        except Exception:  # noqa: BLE001 - isolate the bad clip by encoding one at a time
            out, good = [], []
            for b in batch:
                try:
                    out.append(encode(b["wav"][None]).numpy())
                    good.append(b)
                except Exception as e:  # noqa: BLE001
                    fail(int(b["idx"]), "encode", e)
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
                batch.append(item)
            if len(batch) == batch_size or (i == len(ds) and batch):
                flush(batch)
                batch = []
            if progress and i % every == 0:
                print(f"  {progress}: {i}/{len(ds)}, {i / (time.time() - t0):.1f} clips/s", flush=True)
    if feats:
        return np.concatenate(feats), np.concatenate(idxs), pd.DataFrame(failures, columns=FAILURE_COLUMNS)
    return np.zeros((0,), np.float16), np.zeros(0, np.int64), pd.DataFrame(failures, columns=FAILURE_COLUMNS)

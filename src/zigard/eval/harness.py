"""Score any model on every split x channel preset x language, and save the run."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from zigard.data.dataset import ClipDataset
from zigard.eval.metrics import compute_eer, fpr_at_fnr

ScoreFn = Callable[[dict], torch.Tensor]
RESULT_COLUMNS = ["split", "preset", "language", "n_real", "n_fake", "eer", "fpr_at_fnr5"]


def _metrics(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    return compute_eer(scores, labels)[0], fpr_at_fnr(scores, labels, 0.05)


SYSTEM_COLUMNS = ["split", "preset", "system", "n_real", "n_fake", "eer", "fpr_at_fnr5"]


def _row(g: pd.DataFrame) -> dict:
    eer, fpr = _metrics(g.score.to_numpy(), g.label.to_numpy())
    return dict(n_real=int((g.label == 0).sum()), n_fake=int((g.label == 1).sum()), eer=eer, fpr_at_fnr5=fpr)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Scored clips (split, preset, language, label, score) -> one row per split x preset x language (+ "all")."""
    rows = []
    for (split, preset), f in frame.groupby(["split", "preset"], sort=False):
        groups = [(lang, g) for lang, g in f.groupby("language")] + [("all", f)]
        rows += [dict(split=split, preset=preset, language=lang, **_row(g)) for lang, g in groups]
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def summarize_by_system(frame: pd.DataFrame) -> pd.DataFrame:
    """Each cloning system's fakes against all real clips of the same split x preset."""
    rows = []
    for (split, preset), f in frame.groupby(["split", "preset"], sort=False):
        reals = f[f.label == 0]
        for system in sorted(f[f.label == 1].system.unique()):
            g = pd.concat([reals, f[(f.label == 1) & (f.system == system)]])
            rows.append(dict(split=split, preset=preset, system=system, **_row(g)))
    return pd.DataFrame(rows, columns=SYSTEM_COLUMNS)


REAL_SOURCE_COLUMNS = ["split", "preset", "source", "n_real", "n_fake", "eer", "fpr_at_fnr5", "fpr_at_val_threshold"]


def val_thresholds(frame: pd.DataFrame, miss_rate: float = 0.05) -> dict[str, float]:
    """Per preset: the score threshold that misses `miss_rate` of the val fakes (higher score = fake)."""
    fakes = frame[(frame.split == "val") & (frame.label == 1)]
    return {preset: float(np.quantile(g.score, miss_rate)) for preset, g in fakes.groupby("preset")}


def summarize_by_real_source(frame: pd.DataFrame, miss_rate: float = 0.05) -> pd.DataFrame:
    """Each real-clip source's reals against all fakes of the same split x preset.

    `fpr_at_val_threshold`: share of that source's reals flagged as fake at the threshold that misses
    `miss_rate` of val fakes, the operating point a deployed model would use (NaN without val rows).
    """
    thresholds = val_thresholds(frame, miss_rate)
    rows = []
    for (split, preset), f in frame.groupby(["split", "preset"], sort=False):
        fakes = f[f.label == 1]
        for source in sorted(f[f.label == 0].source.unique()):
            reals = f[(f.label == 0) & (f.source == source)]
            t = thresholds.get(preset)
            fpr_val = float((reals.score >= t).mean()) if t is not None else float("nan")
            rows.append(dict(split=split, preset=preset, source=source, **_row(pd.concat([reals, fakes])),
                             fpr_at_val_threshold=fpr_val))
    return pd.DataFrame(rows, columns=REAL_SOURCE_COLUMNS)


FAILURE_COLUMNS = ["split", "preset", "idx", "path", "error"]


def score_clips(
    score_fn: ScoreFn,
    manifest: pd.DataFrame,
    presets: list[str],
    splits: tuple[str, ...] = ("test", "test_unseen"),
    batch_size: int = 16,
    workers: int = 4,
    every: int = 500,
) -> pd.DataFrame:
    """Manifest rows of `splits`, one per preset, with a `preset` and `score` column.

    Clips load in a thread pool (ffmpeg channel round trips dominate); a clip that fails to load is
    retried once, then left out and listed in `frame.attrs["failures"]`.
    """
    from zigard.features.encode import load_with_retry

    frames, failures = [], []
    for split in splits:
        if not (manifest.split == split).any():
            continue
        for preset in presets:
            ds = ClipDataset(manifest, split, channel=preset)
            scores, idxs, batch, t0 = [], [], [], time.time()

            def flush(batch):
                with torch.no_grad():
                    scores.append(score_fn(default_collate(batch)).detach().float().cpu().numpy().reshape(-1))
                idxs.append(np.array([int(b["idx"]) for b in batch]))

            with ThreadPoolExecutor(workers) as pool:
                for i, (item, err) in enumerate(pool.map(lambda j: load_with_retry(ds, j), range(len(ds))), 1):
                    if err is not None:
                        failures.append(dict(split=split, preset=preset, idx=i - 1, path=ds.df.path.iloc[i - 1],
                                             error=f"{type(err).__name__}: {err}"))
                    else:
                        batch.append(item)
                    if len(batch) == batch_size or (i == len(ds) and batch):
                        flush(batch)
                        batch = []
                    if i % every == 0:
                        print(f"  {split}/{preset}: {i}/{len(ds)}, {i / (time.time() - t0):.1f} clips/s", flush=True)
            if idxs:
                frames.append(ds.df.iloc[np.concatenate(idxs)].assign(preset=preset, score=np.concatenate(scores)))
    frame = pd.concat(frames, ignore_index=True)
    frame.attrs["failures"] = pd.DataFrame(failures, columns=FAILURE_COLUMNS)
    return frame


def evaluate(
    score_fn: ScoreFn,
    manifest: pd.DataFrame,
    presets: list[str],
    splits: tuple[str, ...] = ("test", "test_unseen"),
    batch_size: int = 16,
) -> pd.DataFrame:
    """`score_fn(batch)` gets a ClipDataset batch dict and returns one score per clip (higher = fake)."""
    return summarize(score_clips(score_fn, manifest, presets, splits, batch_size))


def save_run(run_dir: Path, results: pd.DataFrame, config: dict, store_meta: dict | None = None,
             provenance: dict | None = None) -> None:
    """Write metrics.csv and config.json; config.json also records the run's provenance (git, preprocessing).

    Pass `provenance` taken from `run_provenance()` when the run started: it is what gets recorded, and
    `git_changed_during_run` flags a commit or tree edit between start and save."""
    from zigard.provenance import run_provenance

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(run_dir / "metrics.csv", index=False)
    now = run_provenance(store_meta)
    if provenance is not None:
        changed = (provenance["git_sha"], provenance["git_dirty"]) != (now["git_sha"], now["git_dirty"])
        now = {**provenance, "feature_store": store_meta, "git_changed_during_run": changed}
    (run_dir / "config.json").write_text(json.dumps({**config, "provenance": now}, indent=2))


def write_eval_run(frame: pd.DataFrame, run_dir: Path, config: dict, provenance: dict | None = None,
                   store_meta: dict | None = None) -> pd.DataFrame:
    """Write an evaluation run (metrics, per-system, per-real-source, scores.csv) from a scored-clips frame."""
    run_dir = Path(run_dir)
    results = summarize(frame)
    save_run(run_dir, results, config, store_meta=store_meta, provenance=provenance)
    summarize_by_system(frame).to_csv(run_dir / "metrics_by_system.csv", index=False)
    summarize_by_real_source(frame).to_csv(run_dir / "metrics_by_real_source.csv", index=False)
    frame[["split", "preset", "path", "label", "system", "source", "score"]].to_csv(run_dir / "scores.csv", index=False)
    return results

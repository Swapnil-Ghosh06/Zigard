"""Score any model on every split x channel preset x language, and save the run."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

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


def score_clips(
    score_fn: ScoreFn,
    manifest: pd.DataFrame,
    presets: list[str],
    splits: tuple[str, ...] = ("test", "test_unseen"),
    batch_size: int = 16,
) -> pd.DataFrame:
    """Manifest rows of `splits`, one per preset, with a `preset` and `score` column."""
    frames = []
    for split in splits:
        if not (manifest.split == split).any():
            continue
        for preset in presets:
            ds = ClipDataset(manifest, split, channel=preset)
            scores, idxs = [], []
            with torch.no_grad():
                for batch in DataLoader(ds, batch_size=batch_size):
                    scores.append(score_fn(batch).detach().float().cpu().numpy().reshape(-1))
                    idxs.append(batch["idx"].numpy())
            frames.append(ds.df.iloc[np.concatenate(idxs)].assign(preset=preset, score=np.concatenate(scores)))
    return pd.concat(frames, ignore_index=True)


def evaluate(
    score_fn: ScoreFn,
    manifest: pd.DataFrame,
    presets: list[str],
    splits: tuple[str, ...] = ("test", "test_unseen"),
    batch_size: int = 16,
) -> pd.DataFrame:
    """`score_fn(batch)` gets a ClipDataset batch dict and returns one score per clip (higher = fake)."""
    return summarize(score_clips(score_fn, manifest, presets, splits, batch_size))


def save_run(run_dir: Path, results: pd.DataFrame, config: dict, store_meta: dict | None = None) -> None:
    """Write metrics.csv and config.json; config.json also records the run's provenance (git, preprocessing)."""
    from zigard.provenance import run_provenance

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps({**config, "provenance": run_provenance(store_meta)}, indent=2))

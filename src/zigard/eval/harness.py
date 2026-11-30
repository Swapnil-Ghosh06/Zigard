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


def evaluate(
    score_fn: ScoreFn,
    manifest: pd.DataFrame,
    presets: list[str],
    splits: tuple[str, ...] = ("test", "test_unseen"),
    batch_size: int = 16,
) -> pd.DataFrame:
    """`score_fn(batch)` gets a ClipDataset batch dict and returns one score per clip (higher = fake)."""
    rows = []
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
            frame = ds.df.iloc[np.concatenate(idxs)].assign(score=np.concatenate(scores))
            groups = [(lang, g) for lang, g in frame.groupby("language")] + [("all", frame)]
            for lang, g in groups:
                eer, fpr = _metrics(g.score.to_numpy(), g.label.to_numpy())
                rows.append(dict(split=split, preset=preset, language=lang, n_real=int((g.label == 0).sum()),
                                 n_fake=int((g.label == 1).sum()), eer=eer, fpr_at_fnr5=fpr))
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def save_run(run_dir: Path, results: pd.DataFrame, config: dict) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

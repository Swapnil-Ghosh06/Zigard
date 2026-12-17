"""Anti-spoofing metrics. Labels: 1 = fake, 0 = real. Higher score = more likely fake."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def _roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) != 2:
        raise ValueError("need both real (0) and fake (1) clips to compute this metric")
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    return fpr, 1 - tpr, thr


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where false alarms ≈ misses."""
    fpr, fnr, thr = _roc(scores, labels)
    i = int(np.argmin(np.abs(fnr - fpr)))
    t = float(thr[i])
    if not np.isfinite(t):  # sklearn's "above every score" sentinel
        t = float(np.max(scores)) + 1e-6
    return float((fnr[i] + fpr[i]) / 2), t


def fpr_at_fnr(scores: np.ndarray, labels: np.ndarray, target_fnr: float = 0.05) -> float:
    """Lowest false-alarm rate on real clips while missing at most `target_fnr` of fakes."""
    fpr, fnr, _ = _roc(scores, labels)
    ok = fnr <= target_fnr + 1e-12
    return float(fpr[ok].min())


def bootstrap_eer(score_sets: list[np.ndarray], labels: np.ndarray, groups: np.ndarray,
                  n: int = 1000, seed: int = 0) -> np.ndarray:
    """EER of each score set on `n` cluster-bootstrap resamples: shape (n, len(score_sets)).

    Whole groups (speakers) are resampled with replacement, separately for real and fake, because clips of one
    speaker are not independent. Every score set sees the same resamples, so differences between columns are paired.
    """
    labels = np.asarray(labels).astype(int)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    by_class = []
    for c in (0, 1):
        idx = np.flatnonzero(labels == c)
        if not len(idx):
            raise ValueError("need both real (0) and fake (1) clips to compute this metric")
        uniq, inv = np.unique(groups[idx], return_inverse=True)
        by_class.append([idx[inv == g] for g in range(len(uniq))])
    out = np.empty((n, len(score_sets)))
    for b in range(n):
        take = np.concatenate([np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                               for members in by_class])
        for k, s in enumerate(score_sets):
            out[b, k] = compute_eer(np.asarray(s)[take], labels[take])[0]
    return out

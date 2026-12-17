import numpy as np
import pytest

from zigard.eval.metrics import compute_eer, fpr_at_fnr


def _perfect():
    labels = np.array([1] * 50 + [0] * 50)
    scores = np.where(labels == 1, 0.9, 0.1)
    return scores, labels


def test_perfect_separation():
    eer, _ = compute_eer(*_perfect())
    assert eer == 0.0


def test_inverted_scores():
    scores, labels = _perfect()
    eer, _ = compute_eer(1 - scores, labels)
    assert abs(eer - 1.0) < 1e-6


def test_random_scores_near_half():
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(rng.uniform(size=20000), rng.integers(0, 2, size=20000))
    assert abs(eer - 0.5) < 0.02


def test_fpr_at_fnr_perfect():
    assert fpr_at_fnr(*_perfect()) == 0.0


def test_single_class_raises():
    with pytest.raises(ValueError):
        compute_eer(np.array([0.2, 0.8]), np.array([1, 1]))


def test_eer_threshold_finite():
    _, thr = compute_eer(np.zeros(10), np.array([0, 1] * 5))
    assert np.isfinite(thr)


def test_bootstrap_eer_brackets_point_and_pairs_resamples():
    from zigard.eval.metrics import bootstrap_eer
    rng = np.random.default_rng(1)
    labels = np.repeat([0, 1], 200)
    groups = np.repeat(np.arange(40), 10)  # 20 real speakers, 20 fake speakers, 10 clips each
    s = rng.normal(size=400) + 1.5 * labels
    boots = bootstrap_eer([s, s], labels, groups, n=200, seed=0)
    assert boots.shape == (200, 2)
    assert np.array_equal(boots[:, 0], boots[:, 1])  # same resamples for every score set
    lo, hi = np.percentile(boots[:, 0], [2.5, 97.5])
    assert lo < compute_eer(s, labels)[0] < hi
    assert np.array_equal(boots, bootstrap_eer([s, s], labels, groups, n=200, seed=0))  # deterministic


def test_bootstrap_eer_needs_both_classes():
    from zigard.eval.metrics import bootstrap_eer
    with pytest.raises(ValueError):
        bootstrap_eer([np.zeros(4)], np.zeros(4), np.arange(4), n=2)

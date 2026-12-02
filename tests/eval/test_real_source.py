import numpy as np
import pandas as pd

from zigard.eval.harness import REAL_SOURCE_COLUMNS, summarize_by_real_source, val_thresholds


def _frame(rows):
    return pd.DataFrame(rows, columns=["split", "preset", "label", "source", "score"])


def test_summarize_by_real_source_uses_all_fakes():
    rows = [("test", "clean", 0, "a", 0.0)] * 3 + [("test", "clean", 0, "b", 1.0)] * 3
    rows += [("test", "clean", 1, "mlaad", 0.9), ("test", "clean", 1, "indicsynth", 0.9)] * 2
    out = summarize_by_real_source(_frame(rows))
    assert list(out.columns) == REAL_SOURCE_COLUMNS
    a = out[out.source == "a"].iloc[0]
    b = out[out.source == "b"].iloc[0]
    assert a.eer == 0 and b.eer > 0.4 and a.n_fake == b.n_fake == 4 and a.n_real == 3
    assert np.isnan(a.fpr_at_val_threshold)  # no val rows


def test_val_threshold_fpr():
    rows = [("val", "clean", 1, "f", float(s)) for s in range(100)]
    rows += [("val", "clean", 0, "a", 0.0)]
    rows += [("test", "clean", 0, "a", 50.0)] * 2 + [("test", "clean", 0, "b", 1.0)] * 2
    rows += [("test", "clean", 1, "f", 99.0)]
    f = _frame(rows)
    t = val_thresholds(f)
    assert np.isclose(t["clean"], np.quantile(np.arange(100), 0.05))
    out = summarize_by_real_source(f).set_index(["split", "source"])
    assert out.loc[("test", "a"), "fpr_at_val_threshold"] == 1.0
    assert out.loc[("test", "b"), "fpr_at_val_threshold"] == 0.0

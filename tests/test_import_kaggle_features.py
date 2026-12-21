import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("ikf", Path(__file__).parents[1] / "scripts/import_kaggle_features.py")
ikf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ikf)


def test_store_rows_maps_paths_to_manifest_positions_and_k_to_feature_rows():
    sub = pd.DataFrame({"path": ["a", "b", "c", "d"]})                 # manifest split order
    rows = pd.DataFrame({"path": ["c", "a", "d"], "k": [7, 3, 9]})       # Kaggle rows of that split
    ks = np.array([3, 7])                                                # this preset encoded clips 3 and 7 only
    idx, fr = ikf.store_rows(sub, rows, ks)
    assert idx.tolist() == [2, 0] and fr.tolist() == [1, 0]              # c -> pos 2, k 7 -> row 1; a -> pos 0, row 0


def test_store_rows_rejects_rows_missing_from_the_manifest():
    with pytest.raises(ValueError):
        ikf.store_rows(pd.DataFrame({"path": ["a"]}), pd.DataFrame({"path": ["zzz"], "k": [0]}), np.array([0]))

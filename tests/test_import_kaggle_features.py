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


def test_two_sources_are_merged_into_one_split(tmp_path, monkeypatch):
    man = pd.DataFrame({"path": ["a", "b", "c"], "label": [0, 1, 1], "speaker": ["1", "2", "3"], "language": "hi",
                        "system": ["bonafide", "t", "t"], "split": "train", "source": "zigard_gen"})
    man.to_csv(tmp_path / "m.csv", index=False)

    def src(name, paths, value):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame({"split": "train", "path": paths, "k": range(len(paths))}).to_csv(d / "rows.csv", index=False)
        np.save(d / "k_clean.npy", np.arange(len(paths)))
        np.save(d / "feats_clean.npy", np.full((len(paths), 2, 4), value, np.float16))
        return ["--src", str(d)]

    def run(*srcs):
        monkeypatch.setattr("sys.argv", ["x", *sum(srcs, []), "--manifest", str(tmp_path / "m.csv"),
                                         "--out", str(tmp_path / "store"), "--encoder", "e"])
        ikf.main()

    one = src("one", ["c", "a"], 1)
    run(one, src("two", ["b"], 2))
    feats, idx = ikf.FeatureStore.open(tmp_path / "store", "e", tmp_path / "m.csv", 4.0).read("train", "clean")
    assert dict(zip(idx.tolist(), feats[:, 0, 0].tolist())) == {0: 1, 1: 2, 2: 1}
    with pytest.raises(ValueError, match="same clip"):
        run(one, src("three", ["a"], 3))

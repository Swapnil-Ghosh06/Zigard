import pandas as pd
import pytest

from zigard.data.sources import path_prefix_mask


def test_path_prefix_mask_drops_only_matching_train_and_val_rows():
    df = pd.DataFrame({"path": ["copies/snac/1", "copies/sham/1", "data/x.wav", "copies/snac/2"],
                       "split": ["train", "train", "train", "test"]})
    assert path_prefix_mask(df, ["copies/snac"]).tolist() == [False, True, True, True]
    with pytest.raises(ValueError):  # a typo must not silently train on everything
        path_prefix_mask(df, ["copies/snak"])

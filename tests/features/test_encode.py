import numpy as np
import pandas as pd
import torch

from zigard.features.encode import encode_split


class FakeDS:
    """ClipDataset-like: ds[i] -> {"wav", "idx"}; `bad` raise always, `flaky` raise on the first call only."""

    def __init__(self, n=10, bad=(), flaky=()):
        self.n, self.bad, self.flaky, self.calls = n, set(bad), set(flaky), {}
        self.df = pd.DataFrame({"path": [f"c{i}.wav" for i in range(n)]})

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.calls[i] = self.calls.get(i, 0) + 1
        if i in self.bad or (i in self.flaky and self.calls[i] == 1):
            raise RuntimeError(f"cannot load {i}")
        return {"wav": torch.full((4,), float(i)), "idx": i}


def enc(wav):
    return wav[:, :2] * 1.5  # [B, 2], value encodes the clip index


def test_encode_split_returns_float16_in_order():
    feats, idx, failures = encode_split(FakeDS(), enc, batch_size=3, workers=2)
    assert feats.dtype == np.float16 and idx.tolist() == list(range(10)) and failures.empty
    assert np.allclose(feats[:, 0], np.arange(10) * 1.5)


def test_encode_split_records_load_failure_and_continues():
    feats, idx, failures = encode_split(FakeDS(bad=[3]), enc, batch_size=4, workers=2)
    assert 3 not in idx.tolist() and len(idx) == 9 and len(feats) == 9
    assert failures[["idx", "stage"]].values.tolist() == [[3, "load"]]
    assert failures.path.tolist() == ["c3.wav"]


def test_encode_split_retries_flaky_load_once():
    feats, idx, failures = encode_split(FakeDS(flaky=[3]), enc, batch_size=4, workers=1)
    assert idx.tolist() == list(range(10)) and failures.empty


def test_encode_split_isolates_bad_clip_in_batch():
    def picky(wav):
        if (wav[:, 0] == 5).any():
            raise RuntimeError("encoder failed")
        return enc(wav)

    feats, idx, failures = encode_split(FakeDS(), picky, batch_size=4, workers=2)
    assert idx.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9]
    assert failures[["idx", "stage"]].values.tolist() == [[5, "encode"]]
    assert np.allclose(feats[:, 0], idx * 1.5)

import numpy as np
import pandas as pd
import torch

from zigard.features.encode import encode_split, encode_split_reusing, merge_sources, reusable_preset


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


class PathDS(FakeDS):
    """FakeDS over given paths; wav value = 100 + position, so encoded features differ from reused ones."""

    def __init__(self, paths):
        super().__init__(len(paths))
        self.df = pd.DataFrame({"path": paths})

    def __getitem__(self, i):
        self.calls[i] = self.calls.get(i, 0) + 1
        return {"wav": torch.full((4,), 100.0 + i), "idx": i}


def test_reuse_copies_old_features_by_path_and_encodes_only_new():
    old_paths = ["a.wav", "b.wav", "gone.wav"]
    old_feats = np.array([[1, 1], [2, 2], [3, 3]], np.float16)
    ds = PathDS(["new.wav", "b.wav", "a.wav"])  # reordered + one new clip
    feats, idx, failures, n_reused = encode_split_reusing(ds, enc, old_paths, old_feats, np.array([0, 1, 2]),
                                                          batch_size=2, workers=1)
    assert idx.tolist() == [0, 1, 2] and failures.empty and n_reused == 2
    assert feats[1].tolist() == [2, 2] and feats[2].tolist() == [1, 1]  # b, a copied from the old cache
    assert feats[0].tolist() == [150.0, 150.0]  # new.wav encoded: (100 + 0) * 1.5
    assert set(ds.calls) == {0}  # only the new clip was loaded


def test_reuse_skips_old_rows_missing_from_old_cache():
    ds = PathDS(["a.wav", "b.wav"])
    feats, idx, _, n_reused = encode_split_reusing(ds, enc, ["a.wav", "b.wav"], np.array([[7, 7]], np.float16),
                                                   np.array([1]), batch_size=2, workers=1)  # a failed back then
    assert n_reused == 1 and set(ds.calls) == {0}
    assert feats[1].tolist() == [7, 7] and feats[0].tolist() == [150.0, 150.0]


def test_reuse_maps_failure_idx_to_split_position():
    class BadDS(PathDS):
        def __getitem__(self, i):
            if i == 2:
                raise RuntimeError("cannot load")
            return super().__getitem__(i)

    ds = BadDS(["a.wav", "x.wav", "y.wav"])
    feats, idx, failures, _ = encode_split_reusing(ds, enc, ["a.wav"], np.array([[1, 1]], np.float16),
                                                   np.array([0]), batch_size=2, workers=1)
    assert idx.tolist() == [0, 1]
    assert failures[["idx", "path"]].values.tolist() == [[2, "y.wav"]]


def test_reusable_presets_exclude_noise():
    assert reusable_preset("clean") and reusable_preset("g711_mulaw")
    assert not reusable_preset("g711_mulaw_noisy")  # noise is seeded by split position, which v3 changes


def test_merge_sources_offsets_idx_and_first_source_wins():
    a = (["x.wav", "y.wav"], np.array([[1, 1], [2, 2]], np.float16), np.array([1, 0]))
    b = (["y.wav", "z.wav"], np.array([[9, 9], [3, 3]], np.float16), np.array([0, 1]))
    paths, feats, idx = merge_sources([a, b])
    by_path = {paths[i]: feats[r].tolist() for r, i in enumerate(idx)}
    assert by_path == {"x.wav": [2, 2], "y.wav": [1, 1], "z.wav": [3, 3]}  # y from the first source


def test_merge_sources_feeds_reuse_across_splits():
    old_unseen = (["fake.wav"], np.array([[5, 5]], np.float16), np.array([0]))
    new_test = (["real.wav"], np.array([[6, 6]], np.float16), np.array([0]))
    ds = PathDS(["real.wav", "fake.wav", "new.wav"])
    feats, idx, _, n = encode_split_reusing(ds, enc, *merge_sources([old_unseen, new_test]), batch_size=2, workers=1)
    assert n == 2 and set(ds.calls) == {2}
    assert feats[0].tolist() == [6, 6] and feats[1].tolist() == [5, 5]


def test_reuse_maps_encode_failure_at_high_position():
    def picky(wav):
        if (wav[:, 0] == 105).any():  # clip at split position 5
            raise RuntimeError("encoder failed")
        return enc(wav)

    ds = PathDS([f"c{i}.wav" for i in range(6)])
    old = np.array([[1, 1], [2, 2], [3, 3]], np.float16)
    feats, idx, failures, n = encode_split_reusing(ds, picky, ["c0.wav", "c1.wav", "c2.wav"], old, np.array([0, 1, 2]),
                                                   batch_size=4, workers=1)
    assert n == 3 and idx.tolist() == [0, 1, 2, 3, 4]
    assert failures[["idx", "path", "stage"]].values.tolist() == [[5, "c5.wav", "encode"]]


def test_pick_by_path_takes_wanted_rows_from_any_split_first_wins():
    from zigard.features.encode import pick_by_path

    read = []

    def sources():
        for name, src in [("train", (["a.wav", "b.wav"], np.array([[1, 1], [2, 2]], np.float16), np.array([0, 1]))),
                          ("unseen", (["c.wav", "a.wav"], np.array([[3, 3], [9, 9]], np.float16), np.array([1, 0]))),
                          ("never", (["d.wav"], np.array([[4, 4]], np.float16), np.array([0])))]:
            read.append(name)
            yield src

    paths, feats, idx = pick_by_path(["a.wav", "c.wav"], sources())
    got = {paths[i]: feats[r].tolist() for r, i in enumerate(idx)}
    assert got == {"a.wav": [1, 1], "c.wav": [9, 9]}  # a from the first source (unseen's a = [3, 3] is ignored)
    assert read == ["train", "unseen"]  # stops once everything is found


def test_pick_by_path_feeds_reuse_and_encodes_the_rest():
    from zigard.features.encode import pick_by_path

    old_unseen = (["moved.wav", "other.wav"], np.array([[5, 5], [7, 7]], np.float16), np.array([0, 1]))
    ds = PathDS(["moved.wav", "new.wav"])
    src = pick_by_path(ds.df.path.tolist(), [old_unseen])
    feats, idx, _, n = encode_split_reusing(ds, enc, *merge_sources([src]), batch_size=2, workers=1)
    assert n == 1 and set(ds.calls) == {1} and feats[0].tolist() == [5, 5]

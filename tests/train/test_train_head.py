import numpy as np
import pandas as pd

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.features.cache import FeatureStore
from zigard.train.train_head import HeadConfig, train_head

PRESETS = ["clean", "g711_mulaw"]


def _setup(tmp_path, seed=0, shift=2.0):
    rng = np.random.default_rng(seed)
    rows = []
    for split, n in [("train", 1000), ("val", 200)]:
        for i in range(n):
            rows.append(dict(path=f"{split}{i}.wav", label=i % 2, speaker=f"{split}{i}", language="hi",
                             system="bonafide" if i % 2 == 0 else "sysA", split=split, source="toy"))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    mpath = tmp_path / "m.csv"
    manifest.to_csv(mpath, index=False)
    store = FeatureStore.open(tmp_path / "f", encoder="toy", manifest_path=mpath, clip_seconds=4.0)
    for split in ["train", "val"]:
        sub = manifest[manifest.split == split].reset_index(drop=True)
        for preset in PRESETS:
            feats = rng.standard_normal((len(sub), 6, 8)).astype(np.float32)
            feats[sub.label.to_numpy() == 1, 5, :] += shift  # fakes differ in layer 5 (Bayes EER ~0.2%)
            store.write(split, preset, feats, np.arange(len(sub)))
    return store, manifest


def test_train_head_separable(tmp_path):
    store, manifest = _setup(tmp_path)
    head, hist = train_head(store, manifest, HeadConfig(epochs=30, presets=PRESETS, val_presets=PRESETS, hidden=16))
    assert hist.val_eer.min() < 0.05
    assert list(hist.columns) == ["epoch", "train_loss", "val_loss", "val_eer"]


def test_train_head_reproducible(tmp_path):
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=3, presets=PRESETS, val_presets=PRESETS, hidden=16, seed=3)
    _, a = train_head(store, manifest, cfg)
    _, b = train_head(store, manifest, cfg)
    assert a.equals(b)


def test_load_split_intersects_presets(tmp_path):
    from zigard.train.train_head import load_split
    store, manifest = _setup(tmp_path)
    sub = manifest[manifest.split == "val"].reset_index(drop=True)
    feats, idx = store.read("val", "g711_mulaw")
    keep_rows = np.delete(np.arange(len(sub)), 2)
    store.write("val", "g711_mulaw", feats[keep_rows][::-1], idx[keep_rows][::-1])  # clip 2 missing, shuffled
    x, labels, keep = load_split(store, manifest, "val", PRESETS)
    assert keep.tolist() == keep_rows.tolist() and x.shape[:2] == (2, len(sub) - 1)
    assert (labels == sub.label.to_numpy()[keep]).all()
    clean, _ = store.read("val", "clean")
    assert np.array_equal(x[0], clean[keep]) and np.array_equal(x[1], feats[keep])


def test_load_split_rejects_duplicate_idx(tmp_path):
    import pytest
    from zigard.train.train_head import load_split
    store, manifest = _setup(tmp_path)
    feats, idx = store.read("val", "clean")
    idx = idx.copy(); idx[1] = idx[0]
    store.write("val", "clean", feats, idx)
    with pytest.raises(ValueError):
        load_split(store, manifest, "val", PRESETS)


def test_saturated_val_eer_does_not_stop_training(tmp_path):
    store, manifest = _setup(tmp_path, shift=8.0)
    _, hist = train_head(store, manifest, HeadConfig(epochs=15, patience=2, lr=1e-2, presets=PRESETS, val_presets=PRESETS, hidden=16))
    first_zero = int((hist.val_eer == 0).idxmax())
    assert hist.val_eer.iloc[first_zero] == 0.0  # val saturates
    assert len(hist) > first_zero + 3  # EER-based stopping (ties = no improvement) would end at first_zero + 3


def test_single_class_val_does_not_crash(tmp_path):
    store, manifest = _setup(tmp_path)
    manifest = manifest.copy()
    manifest.loc[manifest.split == "val", "label"] = 0
    head, hist = train_head(store, manifest, HeadConfig(epochs=3, presets=PRESETS, val_presets=PRESETS, hidden=16))
    assert hist.val_eer.isna().all() and hist.val_loss.notna().all() and head is not None


def test_load_split_mask_drops_rows_but_keeps_positions(tmp_path):
    from zigard.train.train_head import load_split
    store, manifest = _setup(tmp_path)
    mask = pd.Series(True, index=manifest.index)
    mask[manifest[(manifest.split == "train")].index[:10]] = False  # first 10 train clips may not be trained on
    x, y, keep = load_split(store, manifest, "train", PRESETS, mask=mask)
    full_x, full_y, _ = load_split(store, manifest, "train", PRESETS)
    assert keep.tolist() == list(range(10, 1000)) and len(y) == 990
    assert (x == full_x[:, 10:]).all() and (y == full_y[10:]).all()  # features still aligned


def test_train_head_with_mask_runs(tmp_path):
    store, manifest = _setup(tmp_path)
    mask = pd.Series(manifest.index % 3 != 0, index=manifest.index)
    head, hist = train_head(store, manifest, HeadConfig(epochs=3, presets=PRESETS, val_presets=PRESETS, hidden=16),
                            train_mask=mask)
    assert len(hist) == 3


def test_ocsoftmax_head_separable_and_reloads(tmp_path):
    import json
    import torch
    from zigard.models.head import OCHead, load_head
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=30, presets=PRESETS, val_presets=PRESETS, hidden=16, loss="ocsoftmax")
    head, hist = train_head(store, manifest, cfg)
    assert isinstance(head, OCHead) and hist.val_eer.min() < 0.05
    torch.save(head.state_dict(), tmp_path / "head.pt")
    (tmp_path / "config.json").write_text(json.dumps({"hidden": 16, "loss": "ocsoftmax"}))
    assert isinstance(load_head(tmp_path), OCHead)


def test_score_features_one_preset_at_a_time_matches_stacked_scoring(tmp_path):
    import torch

    from zigard.train.train_head import load_split, score_features
    store, manifest = _setup(tmp_path)
    feats, idx = store.read("val", "g711_mulaw")
    rows = np.delete(np.arange(len(idx)), 2)
    store.write("val", "g711_mulaw", feats[rows], idx[rows])  # clip 2 missing in one preset: dropped from both
    head, _ = train_head(store, manifest, HeadConfig(epochs=2, presets=PRESETS, val_presets=PRESETS, hidden=16))
    frame = score_features(head.eval(), store, manifest, PRESETS, splits=("val",))
    x, _, keep = load_split(store, manifest, "val", PRESETS)  # the old way: every preset stacked at once
    with torch.no_grad():
        want = [head(torch.from_numpy(x[p].astype(np.float32))).numpy() for p in range(len(PRESETS))]
    sub = manifest[manifest.split == "val"].reset_index(drop=True).iloc[keep]
    for p, preset in enumerate(PRESETS):
        got = frame[frame.preset == preset]
        assert got.path.tolist() == sub.path.tolist()
        np.testing.assert_allclose(got.score.to_numpy(), want[p], rtol=1e-6)


def test_layers_option_trains_on_the_first_layers_and_scores_with_them(tmp_path):
    from zigard.train.train_head import score_features
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=2, presets=PRESETS, val_presets=PRESETS, hidden=16, layers=3)
    head, _ = train_head(store, manifest, cfg)
    assert head.layer_logits.numel() == 4  # hidden states 0..3 of the toy 6
    frame = score_features(head, store, manifest, PRESETS, splits=("val",))  # the cache still holds all 6
    assert len(frame) == 2 * 200 and frame.score.notna().all()


def _teacher(manifest, presets, flip=False):
    sub = manifest[manifest.split == "train"]
    rows = [dict(split="train", preset=p, path=r.path, score=float(r.label != flip) * 2 - 1) for p in presets
            for r in sub.itertuples()]
    return pd.DataFrame(rows)


def test_distillation_follows_the_teacher(tmp_path):
    import pytest
    store, manifest = _setup(tmp_path, shift=0.3)  # weak signal: the teacher's pull shows
    base = HeadConfig(epochs=5, presets=PRESETS, val_presets=PRESETS, hidden=16, distill_weight=5.0)
    _, good = train_head(store, manifest, base, teacher=_teacher(manifest, PRESETS))
    _, bad = train_head(store, manifest, base, teacher=_teacher(manifest, PRESETS, flip=True))
    assert good.val_eer.min() < bad.val_eer.min()  # a teacher that is backwards drags the student down
    with pytest.raises(ValueError):
        train_head(store, manifest, base, teacher=_teacher(manifest, PRESETS).iloc[1:])  # a train clip without a teacher score


def test_min_epochs_delays_the_pick_and_the_stop(tmp_path):
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=12, presets=PRESETS, val_presets=PRESETS, hidden=16, patience=1, min_epochs=8)
    _, hist = train_head(store, manifest, cfg)
    assert len(hist) >= 9  # patience 1 can only start counting after epoch 8


def test_swa_averages_the_late_epochs(tmp_path):
    import pytest
    import torch
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=4, presets=PRESETS, val_presets=PRESETS, hidden=16, patience=1, swa_from=2)
    head, hist = train_head(store, manifest, cfg)
    assert len(hist) == 4  # no early stopping
    last, _ = train_head(store, manifest, HeadConfig(**{**cfg.__dict__, "swa_from": 3}))  # mean of 1 epoch = last
    assert not torch.equal(head.layer_logits, last.layer_logits)
    with pytest.raises(ValueError):
        train_head(store, manifest, HeadConfig(**{**cfg.__dict__, "swa_from": 4}))

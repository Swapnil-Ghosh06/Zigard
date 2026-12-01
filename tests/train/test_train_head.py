import numpy as np
import pandas as pd

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.features.cache import FeatureStore
from zigard.train.train_head import HeadConfig, train_head

PRESETS = ["clean", "g711_mulaw"]


def _setup(tmp_path, seed=0):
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
            feats[sub.label.to_numpy() == 1, 5, :] += 2.0  # fakes differ in layer 5 (Bayes EER ~0.2%)
            store.write(split, preset, feats, np.arange(len(sub)))
    return store, manifest


def test_train_head_separable(tmp_path):
    store, manifest = _setup(tmp_path)
    head, hist = train_head(store, manifest, HeadConfig(epochs=30, presets=PRESETS, val_presets=PRESETS, hidden=16))
    assert hist.val_eer.min() < 0.05
    assert list(hist.columns) == ["epoch", "train_loss", "val_eer"]


def test_train_head_reproducible(tmp_path):
    store, manifest = _setup(tmp_path)
    cfg = HeadConfig(epochs=3, presets=PRESETS, val_presets=PRESETS, hidden=16, seed=3)
    _, a = train_head(store, manifest, cfg)
    _, b = train_head(store, manifest, cfg)
    assert a.equals(b)

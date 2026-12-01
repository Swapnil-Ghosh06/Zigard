import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from zigard.data.dataset import ClipDataset
from zigard.data.manifest import MANIFEST_COLUMNS


@pytest.fixture
def manifest(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    splits = ["train", "train", "val", "val", "test", "test"]
    for i, split in enumerate(splits):
        seconds = 6.0 if i % 2 == 0 else 2.0  # one long, one shorter than clip_seconds
        p = tmp_path / f"c{i}.wav"
        sf.write(p, (0.3 * rng.standard_normal(int(seconds * 16000))).astype(np.float32), 16000)
        label = i % 2
        rows.append(dict(path=str(p), label=label, speaker=f"s{i}", language="hi",
                         system="bonafide" if label == 0 else "sysA", split=split, source="toy"))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def test_fixed_length_output(manifest):
    ds = ClipDataset(manifest, "train")
    for i in range(len(ds)):
        assert ds[i]["wav"].shape == (64000,)
        assert ds[i]["wav"].dtype == torch.float32


def test_filters_by_split(manifest):
    assert len(ClipDataset(manifest, "val")) == (manifest.split == "val").sum()


def test_fixed_preset_reported(manifest):
    item = ClipDataset(manifest, "test", channel="g711_mulaw")[0]
    assert item["preset"] == "g711_mulaw"


def test_label_and_idx(manifest):
    ds = ClipDataset(manifest, "test", channel="clean")
    sub = manifest[manifest.split == "test"].reset_index(drop=True)
    for i in range(len(ds)):
        assert ds[i]["idx"] == i
        assert ds[i]["label"] == int(sub.label[i])


def test_eval_split_deterministic(manifest):
    ds = ClipDataset(manifest, "test")  # random channel, but must be repeatable off-train
    assert torch.equal(ds[0]["wav"], ds[0]["wav"])
    assert ds[0]["preset"] == ds[0]["preset"]


def test_works_with_dataloader(manifest):
    batch = next(iter(DataLoader(ClipDataset(manifest, "train"), batch_size=2)))
    assert batch["wav"].shape == (2, 64000)


def test_short_clips_are_tiled_not_zero_padded(manifest):
    # rows 1, 3, 5 are 2 s clips; a zero tail would tell the model "this source has short clips"
    ds = ClipDataset(manifest, "train", channel="clean")
    item = ds[1]
    tail = item["wav"][-8000:]
    assert tail.abs().max() > 0.01


def test_deterministic_train_for_caching(manifest):
    ds = ClipDataset(manifest, "train", channel="g711_mulaw_noisy", deterministic=True)
    a, b = ds[0], ds[0]
    assert torch.equal(a["wav"], b["wav"])


def test_deterministic_crop_starts_at_speech_onset(manifest):
    # same rule for every clip (real or fake): the window starts where trimmed speech starts,
    # so "crop position" can't separate short reals from long fakes
    from zigard.data.audio import load_clip
    ds = ClipDataset(manifest, "test", channel="clean")  # row 0 of test is a 6 s clip
    wav = load_clip(ds.df.path[0])
    assert torch.allclose(ds[0]["wav"], torch.from_numpy(wav[:64000]))

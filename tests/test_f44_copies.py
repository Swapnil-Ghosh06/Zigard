import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from zigard.data.audio import band_limit, normalize


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/kaggle/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cf, ct, lt = _load("copies_features"), _load("copies_train"), _load("large_train")


def _rows():
    r = [("train", 0, "bonafide", "kathbath", f"s{i % 3}") for i in range(9)] + [("train", 0, "bonafide", "fleurs", f"f{i}") for i in range(4)]
    r += [("train", 1, "mlaad/Voxtral", "mlaad", "v"), ("val", 1, "mlaad/Veena", "mlaad", "w"), ("train", 1, "kokoro", "zigard_gen", "k"),
          ("val", 0, "bonafide", "kathbath", "z"), ("test", 1, "mlaad/Voxtral", "mlaad", "t"), ("test_unseen", 1, "freevc24", "indicsynth", "u")]
    return pd.DataFrame(r, columns=["split", "label", "system", "source", "speaker"]).assign(path=lambda d: [f"p{i}" for i in d.index], k=lambda d: d.index)


def test_sources_are_real_train_clips_spread_over_speakers():
    src = cf.pick_sources(_rows(), 3)
    assert set(src.split) == {"train"} and set(src.label) == {0}
    assert src.source.value_counts().to_dict() == {"kathbath": 3, "fleurs": 3}
    assert src[src.source == "kathbath"].speaker.nunique() == 3


def test_practice_exam_has_no_test_clips_and_no_tool_the_open_model_trains_on():
    p = cf.practice_rows(_rows(), frozenset({"kathbath", "fleurs", "zigard_gen"}))
    assert set(p.split) == {"practice"}
    assert sorted(p[p.label == 1].system) == ["mlaad/Veena", "mlaad/Voxtral"] and not set(p.path) & {"p17", "p18"}
    assert p[p.label == 0].speaker.tolist() == ["z"]


def test_sham_copy_keeps_the_clip_and_its_timing():
    rng = np.random.default_rng(0)
    t = np.arange(64000) / 16000
    x = normalize(band_limit((np.sin(2 * np.pi * 300 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.normal(size=64000)).astype(np.float32)))
    clips = (np.stack([x, x[::-1]]) * 32767).astype(np.int16)
    y = cf.make_copies(clips, lambda w: w, 24000, lambda c: normalize(band_limit(c)), device="cpu")
    assert y.shape == clips.shape and y.dtype == np.int16
    assert np.corrcoef(clips[0], y[0])[0, 1] > 0.999 and cf.envelope_corr(clips[1], y[1]) > 0.999


def test_copies_are_added_as_commercial_train_rows():
    man = pd.DataFrame({"path": ["a"], "label": ["0"], "speaker": ["1"], "language": ["hi"], "system": ["bonafide"], "split": ["train"], "source": ["fleurs"]})
    rows = pd.DataFrame({"split": ["train"], "path": ["copies/snac/7"], "label": ["1"], "system": ["copy/snac"], "source": ["zigard_gen"], "speaker": ["1"], "k": ["9"]})
    out = ct.extend_manifest(man, rows)
    assert list(out.columns) == list(man.columns) and out.path.tolist() == ["a", "copies/snac/7"] and out.language.tolist() == ["hi", "hi"]


def test_f46_parts_cover_nine_seeds_once_and_the_practice_rows_join_the_manifest():
    assert sorted(s for p in lt.SEEDS.values() for s in p) == list(range(9))
    man = pd.DataFrame({"path": ["a"], "label": ["0"], "speaker": ["1"], "language": ["hi"], "system": ["bonafide"], "split": ["val"], "source": ["fleurs"]})
    out = lt.practice_manifest(man, man.drop(columns="language").assign(split="practice", k="3"))
    assert list(out.columns) == list(man.columns) and out.split.tolist() == ["val", "practice"]

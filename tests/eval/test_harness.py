import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.eval.harness import evaluate, save_run


@pytest.fixture
def manifest(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for split in ["test", "test_unseen"]:
        for lang in ["hi", "en"]:
            for label in [0, 1, 0, 1]:
                p = tmp_path / f"{split}_{lang}_{len(rows)}.wav"
                # fakes are loud noise, reals a quiet sine: an "oracle" can tell them apart by energy
                sig = rng.standard_normal(32000) if label else np.sin(np.arange(32000) / 10)
                sf.write(p, (0.3 * sig).astype(np.float32), 16000)
                rows.append(dict(path=str(p), label=label, speaker=f"{split}{lang}{len(rows)}", language=lang,
                                 system="sysA" if label else "bonafide", split=split, source="toy"))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _oracle(manifest):
    # score_fn receives the batch dict; look the true label up by split and idx
    def score(batch):
        return batch["label"].float()
    return score


def test_oracle_scorer_gets_zero_eer(manifest):
    res = evaluate(_oracle(manifest), manifest, presets=["clean", "g711_mulaw"])
    assert (res.eer == 0).all()
    assert (res.fpr_at_fnr5 == 0).all()


def test_rows_cover_grid(manifest):
    res = evaluate(_oracle(manifest), manifest, presets=["clean", "g711_mulaw"])
    assert len(res) == 2 * 2 * 3  # presets x splits x (hi, en, all)
    assert set(res.language) == {"hi", "en", "all"}
    assert list(res.columns) == ["split", "preset", "language", "n_real", "n_fake", "eer", "fpr_at_fnr5"]
    assert (res[res.language == "all"].n_real == 4).all()


def test_constant_scorer_is_half(manifest):
    res = evaluate(lambda b: torch.zeros(len(b["label"])), manifest, presets=["clean"])
    assert np.allclose(res.eer, 0.5)


def test_save_run_writes_files(tmp_path, manifest):
    res = evaluate(_oracle(manifest), manifest, presets=["clean"])
    run = tmp_path / "runs" / "r1"
    save_run(run, res, {"model": "oracle", "presets": ["clean"]})
    assert (run / "metrics.csv").exists()
    cfg = json.loads((run / "config.json").read_text())
    assert {k: cfg[k] for k in ("model", "presets")} == {"model": "oracle", "presets": ["clean"]}
    assert "provenance" in cfg


def test_summarize_matches_evaluate(manifest):
    from zigard.eval.harness import summarize
    res = evaluate(_oracle(manifest), manifest, presets=["clean"])
    frames = []
    for split in ["test", "test_unseen"]:
        sub = manifest[manifest.split == split]
        frames.append(sub.assign(preset="clean", score=sub.label.astype(float)))
    assert summarize(pd.concat(frames)).equals(res)


def test_summarize_by_system(manifest):
    from zigard.eval.harness import summarize_by_system
    frame = manifest.assign(preset="clean", score=manifest.label.astype(float))
    res = summarize_by_system(frame)
    assert set(res.system) == {"sysA"}
    assert (res.eer == 0).all()
    assert list(res.columns) == ["split", "preset", "system", "n_real", "n_fake", "eer", "fpr_at_fnr5"]

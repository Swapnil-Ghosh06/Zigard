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


def _zero(batch):
    return torch.zeros(len(batch["wav"]))


def test_score_clips_prints_progress(manifest, capsys):
    from zigard.eval.harness import score_clips
    score_clips(_zero, manifest, ["clean"], splits=("test",), every=2)
    assert "test/clean: 2/8" in capsys.readouterr().out


def test_score_clips_skips_failing_clip(manifest):
    from zigard.eval.harness import score_clips
    bad = manifest[manifest.split == "test"].path.iloc[1]
    with open(bad, "wb") as f:
        f.write(b"not audio at all")
    frame = score_clips(_zero, manifest, ["clean"], splits=("test",))
    fails = frame.attrs["failures"]
    assert fails.path.tolist() == [bad] and list(fails.columns) == ["split", "preset", "idx", "path", "error"]
    assert bad not in set(frame.path) and len(frame) == 7


def test_score_clips_same_scores_with_threads(manifest):
    from zigard.eval.harness import score_clips
    def energy(batch):
        return batch["wav"].pow(2).mean(1)
    a = score_clips(energy, manifest, ["clean", "g711_mulaw"], workers=1, batch_size=3)
    b = score_clips(energy, manifest, ["clean", "g711_mulaw"], workers=4, batch_size=5)
    pd.testing.assert_frame_equal(a, b)
    assert "source" in a.columns


def _scored_frame():
    rows = []
    for split in ["val", "test"]:
        for i, (label, system, source) in enumerate([(0, "bonafide", "kathbath"), (0, "bonafide", "lahaja"),
                                                     (1, "sysA", "gen"), (1, "sysB", "gen")]):
            rows.append(dict(split=split, preset="clean", path=f"{split}{i}.wav", label=label, system=system,
                             source=source, language="hi", speaker=f"s{i}", score=float(label) + 0.1 * i))
    return pd.DataFrame(rows)


def test_write_eval_run_writes_evaluate_outputs(tmp_path):
    from zigard.eval.harness import write_eval_run
    run = tmp_path / "run"
    write_eval_run(_scored_frame(), run, {"model": "x"})
    assert {p.name for p in run.iterdir()} >= {"metrics.csv", "config.json", "metrics_by_system.csv",
                                               "metrics_by_real_source.csv", "scores.csv"}
    scores = pd.read_csv(run / "scores.csv")
    assert scores.columns.tolist() == ["split", "preset", "path", "label", "system", "source", "score"]
    assert len(scores) == 8
    metrics = pd.read_csv(run / "metrics.csv")
    assert set(metrics.split) == {"val", "test"} and (metrics.eer == 0).all()
    assert json.loads((run / "config.json").read_text())["model"] == "x"

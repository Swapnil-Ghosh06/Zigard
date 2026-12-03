import pandas as pd

from zigard.eval.calls import build_calls


def _manifest():
    rows = []
    for spk in ["s1", "s2", "s3"]:
        for k in range(10):
            rows.append(dict(path=f"{spk}_{k}.wav", label=0, speaker=spk, system="bonafide", split="test",
                             source="kathbath" if spk != "s3" else "lahaja"))
    for system in ["toolA", "toolB"]:
        for k in range(30):
            rows.append(dict(path=f"{system}_{k}.wav", label=1, speaker=f"x{k}", system=system,
                             split="test_unseen", source="gen"))
    rows.append(dict(path="train_real.wav", label=0, speaker="s9", system="bonafide", split="train", source="kathbath"))
    return pd.DataFrame(rows)


def dur(path):
    return 7.0


def test_real_calls_are_one_speaker_and_fake_calls_one_system():
    calls = build_calls(_manifest(), dur, target_seconds=20, max_per_group=10)
    m = _manifest().set_index("path")
    for c in calls:
        rows = m.loc[c.paths]
        assert rows.label.nunique() == 1 and rows.label.iloc[0] == c.label
        assert (rows.speaker.nunique() if c.label == 0 else rows.system.nunique()) == 1
        assert sum(dur(p) for p in c.paths) >= 20
    assert "train_real.wav" not in {p for c in calls for p in c.paths}


def test_groups_are_real_source_and_fake_system_capped():
    calls = build_calls(_manifest(), dur, target_seconds=20, max_per_group=2)
    counts = pd.Series([c.group for c in calls]).value_counts().to_dict()
    assert counts == {"real/kathbath": 2, "real/lahaja": 2, "fake/toolA": 2, "fake/toolB": 2}


def test_calls_do_not_reuse_clips_and_are_deterministic():
    a = build_calls(_manifest(), dur, target_seconds=20, max_per_group=10)
    paths = [p for c in a for p in c.paths]
    assert len(paths) == len(set(paths))
    assert [c.paths for c in a] == [c.paths for c in build_calls(_manifest(), dur, target_seconds=20, max_per_group=10)]


def test_fake_test_systems_adds_seen_tool_calls_from_test_only():
    m = _manifest()
    extra = [dict(path=f"vox_{s}_{k}.wav", label=1, speaker="vox/g0", system="voxtral", split=s, source="mlaad")
             for s in ["train", "test"] for k in range(10)]
    m = pd.concat([m, pd.DataFrame(extra)], ignore_index=True)
    assert not any(c.group == "fake/voxtral" for c in build_calls(m, dur, target_seconds=20))
    calls = build_calls(m, dur, target_seconds=20, max_per_group=10, fake_test_systems=["voxtral"])
    vox = [p for c in calls if c.group == "fake/voxtral" for p in c.paths]
    assert vox and all(p.startswith("vox_test_") for p in vox)


def test_clip_calls_one_call_per_sampled_real_clip():
    calls = __import__("zigard.eval.calls", fromlist=["clip_calls"]).clip_calls(
        _manifest(), "test", ["kathbath", "lahaja"], per_source=5)
    groups = pd.Series([c.group for c in calls]).value_counts().to_dict()
    assert groups == {"real/kathbath": 5, "real/lahaja": 5}
    assert all(len(c.paths) == 1 and c.label == 0 for c in calls)


def test_score_calls_scores_every_head_and_marks_silence():
    import numpy as np
    import torch

    from zigard.eval.calls import Call, score_calls
    from zigard.predict import calibrate

    t = np.arange(16000 * 9) / 16000
    audio = {"voice.wav": (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
             "quiet.wav": np.zeros(16000 * 9, np.float32)}
    cal = calibrate(np.linspace(-5, 5, 100), "sha")
    heads = [("a", lambda f: f.mean(dim=1), cal), ("b", lambda f: f.mean(dim=1) + 100, cal)]
    df = score_calls([Call("real/x", 0, ["voice.wav"]), Call("real/x", 0, ["quiet.wav"])], audio.__getitem__,
                     lambda wav: wav[:, :4], heads)
    voice = df[df.call == 1].set_index("model")
    assert voice.loc["a", "windows"] == 3 and voice.loc["b", "verdict"] == "likely cloned"
    assert voice.loc["b", "worst_start_s"] in (0.0, 4.0, 5.0)
    assert set(df[df.call == 2].verdict) == {"no speech"}


def test_score_calls_applies_recording_condition_first():
    import numpy as np

    from zigard.eval.calls import Call, score_calls
    from zigard.predict import calibrate

    t = np.arange(16000 * 5) / 16000
    audio = {"v.wav": (0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)}
    heads = [("rms", lambda f: f.pow(2).mean(dim=1), calibrate(np.linspace(0, 1, 50), "sha"))]
    enc = lambda wav: wav[:, :8000]  # raw samples as "features": the score sees the loudness
    plain = score_calls([Call("real/x", 0, ["v.wav"])], audio.__getitem__, enc, heads)
    agc = score_calls([Call("real/x", 0, ["v.wav"])], audio.__getitem__, enc, heads, condition="agc")
    assert len(agc) == 1 and agc.score.iloc[0] != plain.score.iloc[0]

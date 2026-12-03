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

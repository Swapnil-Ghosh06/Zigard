import pandas as pd
import pytest

from zigard.data.manifest import (
    MANIFEST_COLUMNS,
    LeakError,
    assign_splits,
    check_no_leaks,
    read_manifest,
)


def _toy():
    rows = []
    for s in range(40):
        spk = f"spk{s:02d}"
        rows.append(dict(path=f"{spk}_real.wav", label=0, speaker=spk, language="hi", system="bonafide", split="", source="toy"))
        for sysname in ["sysA", "sysB", "sysC"]:
            rows.append(dict(path=f"{spk}_{sysname}.wav", label=1, speaker=spk, language="hi", system=sysname, split="", source="toy"))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _split():
    return assign_splits(_toy(), heldout_systems=["sysC"], seed=0)


def test_no_speaker_in_two_splits():
    df = _split()
    sets = {s: set(df[df.split == s].speaker) for s in ["train", "val", "test"]}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert all(sets.values())


def test_heldout_system_only_in_unseen():
    df = _split()
    assert list(df[df.system == "sysC"].split.unique()) == ["test_unseen"]


def test_unseen_has_real_clips():
    df = _split()
    unseen = df[df.split == "test_unseen"]
    assert (unseen.label == 0).any()
    assert set(unseen.speaker) <= set(df[df.split == "test"].speaker)


def test_check_no_leaks_passes_on_clean_split():
    check_no_leaks(_split(), ["sysC"])


def test_check_no_leaks_catches_speaker_leak():
    df = _split()
    test_spk = df[df.split == "test"].speaker.iloc[0]
    i = df[df.split == "train"].index[0]
    df.loc[i, "speaker"] = test_spk
    with pytest.raises(LeakError):
        check_no_leaks(df, ["sysC"])


def test_check_no_leaks_catches_heldout_in_train():
    df = _split()
    i = df[df.system == "sysC"].index[0]
    df.loc[i, "split"] = "train"
    with pytest.raises(LeakError):
        check_no_leaks(df, ["sysC"])


def test_read_manifest_rejects_bad_label(tmp_path):
    df = _toy()
    df.loc[0, "label"] = 2
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        read_manifest(p)


def test_read_manifest_rejects_real_with_system(tmp_path):
    df = _toy()
    df.loc[0, "system"] = "sysA"  # row 0 is a real clip
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        read_manifest(p)


def test_split_is_deterministic():
    a = assign_splits(_toy(), heldout_systems=["sysC"], seed=0)
    b = assign_splits(_toy(), heldout_systems=["sysC"], seed=0)
    assert a.split.tolist() == b.split.tolist()


def test_assign_splits_rejects_unknown_heldout():
    with pytest.raises(ValueError, match="FreeVC24"):
        assign_splits(_toy(), heldout_systems=["FreeVC24"], seed=0)


def test_check_no_leaks_requires_heldout_fakes_in_unseen():
    df = _split()
    df = df[~((df.split == "test_unseen") & (df.label == 1))]
    with pytest.raises(LeakError, match="no held-out fakes"):
        check_no_leaks(df, ["sysC"])


def test_force_test_speakers_land_in_test():
    df = assign_splits(_toy(), heldout_systems=["sysC"], force_test_speakers=["spk00", "spk01"], seed=0)
    assert set(df[df.speaker.isin(["spk00", "spk01"])].split) <= {"test", "test_unseen"}


def test_precomputed_speaker_split_is_used():
    from zigard.data.manifest import split_speakers
    mapping = split_speakers([f"spk{s:02d}" for s in range(40)], seed=3)
    df = assign_splits(_toy(), heldout_systems=["sysC"], speaker_split=mapping)
    seen = df[df.split != "test_unseen"]
    assert all(mapping[s] == sp for s, sp in zip(seen.speaker, seen.split))


def test_split_speakers_counts():
    from zigard.data.manifest import split_speakers
    m = split_speakers([f"s{i}" for i in range(100)], val_frac=0.1, test_frac=0.2, seed=0)
    assert sorted(m.values()).count("test") == 20
    assert sorted(m.values()).count("val") == 10

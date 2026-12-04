import pandas as pd
import pytest

from zigard.data.build import build_manifest
from zigard.data.manifest import MANIFEST_COLUMNS, check_no_leaks

HELDOUT = ["freevc24", "mlaad/IndicF5"]


def _row(path, label, speaker, system, source):
    return dict(path=path, label=label, speaker=speaker, language="hi", system=system, split="", source=source)


def _parts():
    hi = []
    for s in range(30):
        spk = f"hi-{s}"
        hi.append(_row(f"{spk}-r.wav", 0, spk, "bonafide", "kathbath"))
        hi.append(_row(f"{spk}-x.wav", 1, spk, "xtts_v2", "indicsynth"))
        hi.append(_row(f"{spk}-f.wav", 1, spk, "freevc24", "indicsynth"))
    ml = []
    for system in ["mlaad/Veena", "mlaad/OmniVoice", "mlaad/IndicF5"]:
        for g in range(10):
            for i in range(3):
                ml.append(_row(f"{system}-{g}-{i}.wav", 1, f"{system}/g{g}", system, "mlaad"))
    return [pd.DataFrame(hi, columns=MANIFEST_COLUMNS), pd.DataFrame(ml, columns=MANIFEST_COLUMNS)]


def _fixed():
    m = {f"hi-{s}": "train" for s in range(30)}
    m.update({f"hi-{s}": "val" for s in range(3)})
    m.update({f"hi-{s}": "test" for s in range(3, 9)})
    return m


def test_fixed_speakers_keep_split():
    df = build_manifest(_parts(), HELDOUT, _fixed())
    assert set(df[df.speaker == "hi-1"].split) == {"val"}
    assert set(df[df.speaker == "hi-20"].split) == {"train"}


def test_mlaad_groups_spread_over_splits():
    df = build_manifest(_parts(), HELDOUT, _fixed())
    for system in ["mlaad/Veena", "mlaad/OmniVoice"]:
        assert {"train", "val", "test"} <= set(df[df.system == system].split)


def test_heldout_mlaad_only_unseen():
    df = build_manifest(_parts(), HELDOUT, _fixed())
    assert set(df[df.system == "mlaad/IndicF5"].split) == {"test_unseen"}


def test_build_rejects_unknown_heldout():
    with pytest.raises(ValueError):
        build_manifest(_parts(), ["freevc24", "mlaad/indicf5"], _fixed())


def test_build_passes_leak_check():
    check_no_leaks(build_manifest(_parts(), HELDOUT, _fixed()), HELDOUT)


def _fleurs():
    from zigard.data.sources import FLEURS_SPLITS, fleurs_row
    rows = [fleurs_row({"id": i}, f"fl-{s}-{i}.wav", s) for s in FLEURS_SPLITS for i in range(4)]
    part = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    return part, {r["speaker"]: FLEURS_SPLITS[r["speaker"].split("/")[1]] for r in rows}


def test_build_keeps_fleurs_in_its_split():
    part, fixed = _fleurs()
    df = build_manifest([*_parts(), part], HELDOUT, {**_fixed(), **fixed})
    fl = df[df.source == "fleurs"]
    by = fl.groupby(fl.speaker.str.split("/").str[1]).split.agg(set)
    assert by["train"] == {"train"} and by["validation"] == {"val"} and by["test"] == {"test", "test_unseen"}


def test_build_unchanged_for_existing_rows_when_fleurs_added():
    part, fixed = _fleurs()
    a = build_manifest(_parts(), HELDOUT, _fixed())
    b = build_manifest([*_parts(), part], HELDOUT, {**_fixed(), **fixed})
    key = ["path", "split"]
    b = b[b.source != "fleurs"]
    assert a[key].sort_values(key).reset_index(drop=True).equals(b[key].sort_values(key).reset_index(drop=True))


# F21: rebuild splits of an existing manifest with a new held-out list
from zigard.data.build import resplit  # noqa: E402
from zigard.data.manifest import split_changes  # noqa: E402


def _key(df):
    k = ["path", "split"]
    return df[k].sort_values(k).reset_index(drop=True)


def test_resplit_same_heldout_is_identity():
    df = build_manifest(_parts(), HELDOUT, _fixed())
    assert _key(resplit(df, HELDOUT)).equals(_key(df))


def test_resplit_swaps_only_the_two_tools():
    old = build_manifest(_parts(), HELDOUT, _fixed())
    new_heldout = ["freevc24", "mlaad/OmniVoice"]  # IndicF5 into training, OmniVoice held out
    new = resplit(old, new_heldout)
    check_no_leaks(new, new_heldout)
    assert set(new[new.system == "mlaad/OmniVoice"].split) == {"test_unseen"}
    assert len(new[new.system == "mlaad/OmniVoice"]) == len(old[old.system == "mlaad/OmniVoice"])
    assert {"train", "val", "test"} == set(new[new.system == "mlaad/IndicF5"].split)
    ch = split_changes(old, new)
    moved = ch[ch.old_split != ch.new_split]
    assert set(moved.system) == {"mlaad/IndicF5", "mlaad/OmniVoice"}
    assert ch.new_split.notna().all() and ch.old_split.notna().all()


def test_split_changes_reports_added_and_dropped_rows():
    old = build_manifest(_parts(), HELDOUT, _fixed())
    new = old[old.path != "hi-20-r.wav"]
    ch = split_changes(old, new)
    assert ch[ch.path == "hi-20-r.wav"].new_split.isna().all()


def _en(path, label, speaker, system, source, split=""):
    return dict(path=path, label=label, speaker=speaker, language="en", system=system, split=split, source=source)


def test_english_eval_manifest_pairs_reals_with_unseen_fakes_and_keeps_hindi_val():
    from zigard.data.build import english_eval_manifest

    svarah = pd.DataFrame([_en(f"s{i}.wav", 0, f"svarah/{i % 3}", "bonafide", "svarah", "test") for i in range(6)])
    fakes = pd.DataFrame([_en(f"k{i}.wav", 1, f"mlaad/kokoro/g{i}", "mlaad/kokoro", "mlaad") for i in range(4)])
    hindi = pd.DataFrame([_row("v.wav", 0, "hi-1", "bonafide", "kathbath") | {"split": "val"},
                          _row("t.wav", 1, "hi-2", "xtts_v2", "indicsynth") | {"split": "train"},
                          _row("u.wav", 0, "hi-3", "bonafide", "kathbath") | {"split": "test"}])
    out = english_eval_manifest(svarah, fakes, hindi)
    assert list(out.columns) == MANIFEST_COLUMNS
    assert out.groupby(["split", "label"]).size().to_dict() == {
        ("test", 0): 6, ("test_unseen", 0): 6, ("test_unseen", 1): 4, ("val", 0): 1}
    assert set(out[out.split == "val"].path) == {"v.wav"}


def test_english_eval_manifest_refuses_a_fake_system_the_heads_trained_on():
    from zigard.data.build import english_eval_manifest

    svarah = pd.DataFrame([_en("s.wav", 0, "svarah/0", "bonafide", "svarah", "test")])
    fakes = pd.DataFrame([_en("x.wav", 1, "mlaad/xtts_v2/g0", "xtts_v2", "mlaad")])
    hindi = pd.DataFrame([_row("t.wav", 1, "hi-2", "xtts_v2", "indicsynth") | {"split": "train"}])
    with pytest.raises(ValueError, match="xtts_v2"):
        english_eval_manifest(svarah, fakes, hindi)

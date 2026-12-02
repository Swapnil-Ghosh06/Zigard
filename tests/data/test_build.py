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

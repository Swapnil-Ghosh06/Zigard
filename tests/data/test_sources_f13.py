import pandas as pd
import pytest

from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import COMMERCIAL_SOURCES, NONCOMMERCIAL_SOURCES, TOOL_FAMILIES, commercial_mask, family_mask


def _df(rows):
    return pd.DataFrame([dict(path=f"{i}.wav", label=lab, speaker=f"s{i}", language="hi", system=sys_, split=sp,
                              source=src) for i, (lab, sys_, sp, src) in enumerate(rows)], columns=MANIFEST_COLUMNS)


def test_commercial_mask_excludes_nc_sources_only():
    df = _df([(0, "bonafide", "train", "kathbath"), (1, "xtts_v2", "train", "indicsynth"),
              (1, "mlaad/Veena", "val", "mlaad"), (1, "chatterbox_mtl", "train", "zigard_gen"),
              (0, "bonafide", "test", "indicvoices"), (0, "bonafide", "test", "lahaja"), (0, "bonafide", "val", "fleurs")])
    assert commercial_mask(df).tolist() == [True, False, False, True, True, True, True]
    assert COMMERCIAL_SOURCES.isdisjoint(NONCOMMERCIAL_SOURCES)


def test_commercial_mask_rejects_unknown_source():
    with pytest.raises(ValueError, match="toy"):
        commercial_mask(_df([(0, "bonafide", "train", "toy")]))


def test_family_mask_groups_xtts_and_spares_test():
    df = _df([(1, "xtts_v2", "train", "indicsynth"), (1, "mlaad/tts_models_multilingual_multi-dataset_xtts_v2", "val", "mlaad"),
              (1, "xtts_v2", "test", "indicsynth"), (1, "chatterbox_mtl", "train", "zigard_gen"), (0, "bonafide", "train", "kathbath")])
    assert TOOL_FAMILIES["mlaad/tts_models_multilingual_multi-dataset_xtts_v2"] == "xtts_v2"
    assert family_mask(df, "xtts_v2").tolist() == [False, False, True, True, True]
    with pytest.raises(ValueError, match="nope"):
        family_mask(df, "nope")


def test_indicvoices_row_prefixes_speaker():
    from zigard.data.sources import indicvoices_row, kathbath_row
    row = indicvoices_row({"speaker_id": "329"}, "a.wav")
    assert row["speaker"] == "indicvoices/329" and row["speaker"] != kathbath_row({"speaker_id": 329}, "b.wav")["speaker"]
    assert (row["label"], row["system"], row["source"], row["language"]) == (0, "bonafide", "indicvoices", "hi")
    assert list(row) == MANIFEST_COLUMNS


def test_lahaja_row_is_real_lahaja():
    from zigard.data.sources import lahaja_row
    row = lahaja_row({"sp_id": "S12"}, "l.wav")
    assert (row["label"], row["speaker"], row["system"], row["source"]) == (0, "lahaja/S12", "bonafide", "lahaja")


def test_cap_per_speaker_limits_and_is_deterministic():
    from zigard.data.sources import cap_per_speaker
    df = pd.DataFrame({"speaker": ["a"] * 10 + ["b"] * 2 + ["c"] * 5, "x": range(17)})
    out = cap_per_speaker(df, 4, seed=0)
    assert out.groupby("speaker").size().to_dict() == {"a": 4, "b": 2, "c": 4}
    assert out.x.tolist() == cap_per_speaker(df, 4, seed=0).x.tolist()


def test_svarah_row_is_real_english_with_speaker_from_metadata():
    from zigard.data.sources import svarah_row

    rec = {"gender": "Female", "age-group": "18-30", "primary_language": "Kannada", "native_place_state": "Karnataka",
           "native_place_district": "Hassan", "highest_qualification": "PG", "job_category": "Full Time",
           "occupation_domain": "Tech"}
    row = svarah_row(rec, "s.wav")
    assert row["label"] == 0 and row["system"] == "bonafide" and row["source"] == "svarah" and row["language"] == "en"
    assert row["speaker"] == svarah_row(dict(rec), "t.wav")["speaker"]
    assert row["speaker"] != svarah_row({**rec, "native_place_district": "Mysuru"}, "s.wav")["speaker"]
    assert "svarah" in COMMERCIAL_SOURCES  # CC BY 4.0

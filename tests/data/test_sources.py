import pandas as pd

from zigard.data.manifest import MANIFEST_COLUMNS, validate
from zigard.data.sources import indicsynth_row, kathbath_row, select_balanced

# field names copied from the real IndicSynth (Hindi) and Kathbath (hindi) schemas
SYNTH = {"Generative Model": "xtts_v2", "Source Speaker_ID": 1087.0, "Target Speaker ID": 1102, "Gender": "Female",
         "Source Reference Audio": "844424930794018-1087-f.wav", "Target Reference Audio": "844424930951247-1102-f.wav"}
KATH = {"fname": "844424930951247-1102-f.wav", "speaker_id": 1102, "gender": "female", "lang": "hindi", "duration": 5.2}


def test_indicsynth_row_is_fake_of_target_speaker():
    row = indicsynth_row(SYNTH, "data/raw/indicsynth/hi/a.wav")
    assert row["label"] == 1
    assert row["system"] == "xtts_v2"
    assert row["speaker"] == "hi-1102"
    assert row["language"] == "hi"
    assert row["source"] == "indicsynth"
    assert list(row) == MANIFEST_COLUMNS


def test_kathbath_row_is_real():
    row = kathbath_row(KATH, "data/raw/kathbath/hi/b.wav")
    assert row["label"] == 0
    assert row["system"] == "bonafide"
    assert row["speaker"] == "hi-1102"
    assert row["source"] == "kathbath"


def test_rows_form_a_valid_manifest():
    df = pd.DataFrame([indicsynth_row(SYNTH, "a.wav"), kathbath_row(KATH, "b.wav")])
    validate(df)


def _meta():
    rows = []
    for sysname, n in [("xtts_v2", 300), ("vits", 200), ("freevc24", 500)]:
        for i in range(n):
            rows.append({**SYNTH, "Generative Model": sysname, "Target Speaker ID": 1000 + i % 20, "shard": "s0", "row": i})
    return pd.DataFrame(rows)


def test_select_balanced_equal_per_system():
    sel = select_balanced(_meta(), per_system=50, seed=0)
    assert sel["Generative Model"].value_counts().to_dict() == {"xtts_v2": 50, "vits": 50, "freevc24": 50}


def test_select_balanced_spreads_speakers():
    sel = select_balanced(_meta(), per_system=40, seed=0)
    assert (sel.groupby("Generative Model")["Target Speaker ID"].nunique() == 20).all()


def test_select_balanced_deterministic():
    a = select_balanced(_meta(), per_system=30, seed=1)
    b = select_balanced(_meta(), per_system=30, seed=1)
    assert a.equals(b)

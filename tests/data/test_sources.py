import pytest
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


def test_write_atomic_writes_content(tmp_path):
    from zigard.data.sources import write_atomic
    p = tmp_path / "a.wav"
    write_atomic(p, b"RIFFdata")
    assert p.read_bytes() == b"RIFFdata"
    assert list(tmp_path.iterdir()) == [p]


def test_write_atomic_leaves_no_file_on_failure(tmp_path, monkeypatch):
    import os
    from zigard.data import sources
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    p = tmp_path / "a.wav"
    with pytest.raises(OSError):
        sources.write_atomic(p, b"RIFFdata")
    assert not p.exists()


def test_drop_unloadable_removes_short_and_broken(tmp_path):
    import numpy as np
    import soundfile as sf
    from zigard.data.sources import drop_unloadable
    good, short, broken = tmp_path / "g.wav", tmp_path / "s.wav", tmp_path / "b.wav"
    t = np.arange(32000) / 16000
    sf.write(good, (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), 16000)
    sf.write(short, (0.3 * np.sin(2 * np.pi * 440 * t[:8000])).astype("float32"), 16000)
    broken.write_bytes(b"not audio")
    df = pd.DataFrame([indicsynth_row(SYNTH, str(p)) for p in (good, short, broken)])
    kept, dropped = drop_unloadable(df)
    assert kept.path.tolist() == [str(good)]
    assert sorted(dropped.path) == sorted([str(short), str(broken)])


def test_heldout_eligible_only_test_targets_and_sources():
    from zigard.data.sources import heldout_eligible
    rows = []
    for i in range(200):
        rows.append({**SYNTH, "Generative Model": "freevc24", "Target Speaker ID": 1000 + i % 10,
                     "Source Speaker_ID": float(2000 + i % 4), "shard": "s", "row": i})
    meta = pd.DataFrame(rows)
    test = {f"hi-{s}" for s in [1000, 1001, 1002, 2000, 2001]}
    sel = heldout_eligible(meta, ["freevc24"], test)
    assert len(sel) > 0
    assert set(sel["Target Speaker ID"].map(lambda s: f"hi-{s}")) <= test
    assert set(sel["Source Speaker_ID"].map(lambda s: f"hi-{int(s)}")) <= test


def test_vc_source_speakers():
    from zigard.data.sources import vc_source_speakers
    meta = pd.DataFrame([{**SYNTH, "Generative Model": "freevc24", "Source Speaker_ID": 7.0},
                         {**SYNTH, "Generative Model": "xtts_v2", "Source Speaker_ID": float("nan")}])
    assert vc_source_speakers(meta) == {"hi-7"}


def _rg_meta():
    # 40 row groups x 50 rows; row group g holds speaker g % 10 only
    rows = []
    for g in range(40):
        for r in range(50):
            rows.append({"shard": f"s{g // 20}", "row_group": g % 20, "spk": g % 10, "row": r})
    return pd.DataFrame(rows)


def test_pick_rowgroups_reaches_n_balanced():
    from zigard.data.sources import pick_rowgroups
    sel = pick_rowgroups(_rg_meta(), n=100, balance_col="spk", seed=0)
    assert len(sel) == 100
    assert sel.spk.value_counts().max() <= 10


def test_pick_rowgroups_uses_few_rowgroups():
    from zigard.data.sources import pick_rowgroups
    sel = pick_rowgroups(_rg_meta(), n=100, balance_col="spk", seed=0)
    assert sel.groupby(["shard", "row_group"]).ngroups == 10  # one per speaker, not one per clip


def test_pick_rowgroups_deterministic():
    from zigard.data.sources import pick_rowgroups
    a = pick_rowgroups(_rg_meta(), n=60, balance_col="spk", seed=1)
    b = pick_rowgroups(_rg_meta(), n=60, balance_col="spk", seed=1)
    assert a.equals(b)


def test_pick_rowgroups_caps_at_available():
    from zigard.data.sources import pick_rowgroups
    sel = pick_rowgroups(_rg_meta().head(30), n=100, balance_col="spk", seed=0)
    assert len(sel) == 30


def test_pick_rowgroups_balance_col_with_spaces():
    from zigard.data.sources import pick_rowgroups
    meta = _rg_meta().rename(columns={"spk": "Target Speaker ID"})
    sel = pick_rowgroups(meta, n=20, balance_col="Target Speaker ID", seed=0)
    assert len(sel) == 20


MLAAD = {"path": "./fake/hi/Veena/wives_and_daughters_55_f000016.wav",
         "original_file": "en_UK/by_book/female/elizabeth_klett/wives_and_daughters/wavs/wives_and_daughters_55_f000016.wav",
         "language": "hi", "duration": 7.339, "model_name": "Veena", "reference_speaker": "vinaya"}


def test_mlaad_row_fields():
    from zigard.data.sources import mlaad_row
    row = mlaad_row(MLAAD, "data/raw/mlaad/fake/hi/Veena/x.wav", "Veena")
    assert row["label"] == 1
    assert row["system"] == "mlaad/Veena"
    assert row["source"] == "mlaad"
    assert row["language"] == "hi"
    assert row["speaker"].startswith("mlaad/Veena/g")
    assert list(row) == MANIFEST_COLUMNS


def test_mlaad_group_is_stable():
    import zlib
    from zigard.data.sources import mlaad_row
    a = mlaad_row(MLAAD, "a.wav", "Veena")["speaker"]
    b = mlaad_row(dict(MLAAD), "b.wav", "Veena")["speaker"]
    assert a == b == f"mlaad/Veena/g{zlib.crc32(MLAAD['original_file'].encode()) % 10}"


def test_mlaad_groups_cover_0_to_9():
    from zigard.data.sources import mlaad_row
    groups = {mlaad_row({**MLAAD, "original_file": f"book/f{i:06d}.wav"}, "x.wav", "Veena")["speaker"] for i in range(1000)}
    assert groups == {f"mlaad/Veena/g{k}" for k in range(10)}


def test_select_balanced_spreads_source_utterances():
    # held-out VC set: spread over source recordings, not clustered in a few row groups
    rows = []
    for i in range(400):
        rows.append({**SYNTH, "Generative Model": "freevc24", "Target Speaker ID": 1000 + i % 8,
                     "Source Reference Audio": f"src{i // 10}.wav", "shard": "s", "row_group": i // 100, "row": i})
    sel = select_balanced(pd.DataFrame(rows), per_system=40, seed=0, balance_col="Source Reference Audio")
    assert len(sel) == 40
    assert sel["Source Reference Audio"].nunique() == 40


def test_drop_short_after_trim(tmp_path):
    import numpy as np
    import soundfile as sf
    from zigard.data.sources import drop_short
    t = np.arange(16000 * 6) / 16000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    long_, short_ = tmp_path / "l.wav", tmp_path / "s.wav"
    sf.write(long_, tone, 16000)
    sf.write(short_, np.concatenate([np.zeros(32000, "float32"), tone[:16000 * 3]]), 16000)  # 5 s file, 3 s speech
    df = pd.DataFrame([indicsynth_row(SYNTH, str(p)) for p in (long_, short_)])
    kept, dropped = drop_short(df, min_seconds=4.0)
    assert kept.path.tolist() == [str(long_)]
    assert dropped.path.tolist() == [str(short_)]


def test_fleurs_row():
    from zigard.data.sources import FLEURS_SPLITS, fleurs_row
    r = fleurs_row({"id": 1766, "gender": 0}, "x.wav", "validation")
    assert r == dict(path="x.wav", label=0, speaker="fleurs/validation/1766", language="hi",
                     system="bonafide", split="", source="fleurs")
    assert FLEURS_SPLITS == {"train": "train", "validation": "val", "test": "test"}

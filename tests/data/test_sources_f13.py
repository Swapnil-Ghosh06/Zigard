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

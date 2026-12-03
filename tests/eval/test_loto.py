import numpy as np
import pandas as pd

from zigard.eval.loto import loto_rows


def _scores():
    rows = []
    for preset in ["clean", "g711_mulaw"]:
        for i in range(4):
            rows.append(dict(split="test", preset=preset, path=f"r{i}", label=0, system="bonafide", score=0.1 * i))
            rows.append(dict(split="test", preset=preset, path=f"a{i}", label=1, system="toolA", score=1 + i))
            rows.append(dict(split="test", preset=preset, path=f"b{i}", label=1, system="toolB", score=-1.0))
        rows.append(dict(split="test_unseen", preset=preset, path="u", label=1, system="toolA", score=-5.0))
    return pd.DataFrame(rows)


def test_loto_rows_score_left_out_family_test_fakes_against_all_test_reals():
    t = loto_rows(_scores(), "toolA")
    assert t.preset.tolist() == ["clean", "g711_mulaw"]
    assert (t.family == "toolA").all() and (t.n_fake == 4).all() and (t.n_real == 4).all()
    assert np.allclose(t.eer, 0.0) and np.allclose(t.fpr_at_fnr5, 0.0)  # toolA fakes all above reals


def test_loto_rows_other_family_is_not_counted():
    t = loto_rows(_scores(), "toolB")
    assert (t.n_fake == 4).all() and (t.eer > 0.9).all()  # toolB scores below every real


def test_loto_rows_maps_systems_to_families():
    s = _scores().replace({"system": {"toolA": "mlaad/tts_models_multilingual_multi-dataset_xtts_v2"}})
    t = loto_rows(s, "xtts_v2")
    assert (t.n_fake == 4).all()

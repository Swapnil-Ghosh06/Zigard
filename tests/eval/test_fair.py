import numpy as np
import pandas as pd

from zigard.eval.fair import fair_compare


def _scores(shift):
    rows = []
    for split in ["test", "test_unseen"]:
        for k in range(20):
            rows.append(dict(split=split, preset="clean", path=f"r{k}.wav", label=0, system="bonafide",
                             source="kathbath" if k % 2 else "lahaja", score=float(k) / 20))
        for system in ["toolA", "omni"]:
            for k in range(10):
                good = system == "toolA" or split == "test"
                rows.append(dict(split=split, preset="clean", path=f"{system}{k}.wav", label=1, system=system,
                                 source="mlaad", score=(2.0 if good else -1.0) + shift))
    return pd.DataFrame(rows)


def test_fair_overall_excludes_listed_fakes_from_test_unseen_only():
    overall, by_system, by_source = fair_compare({"a": _scores(0.0), "b": _scores(0.0)}, exclude_unseen=["omni"])
    u = overall[(overall.split == "test_unseen")].set_index(["subset", "model"])
    assert u.loc[("all", "a"), "eer"] > 0.2  # omni fakes score below every real
    assert u.loc[("excl. omni", "a"), "eer"] == 0.0 and u.loc[("excl. omni", "a"), "n_fake"] == 10
    t = overall[overall.split == "test"]
    assert set(t.subset) == {"all"}  # nothing excluded on test
    assert set(by_system[by_system.split == "test_unseen"].system) == {"toolA", "omni"}
    assert by_source[by_source.split == "test_unseen"].n_fake.unique().tolist() == [10]  # fair fakes only


def test_fair_compare_keeps_only_rows_every_run_scored():
    a, b = _scores(0.0), _scores(0.0)
    b = b[b.path != "toolA0.wav"]
    overall, _, _ = fair_compare({"a": a, "b": b}, exclude_unseen=[])
    assert overall[(overall.split == "test") & (overall.model == "a")].n_fake.iloc[0] == 19

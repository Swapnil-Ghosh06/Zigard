import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _compare():
    spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "scripts/compare_runs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compare


def _run(dirpath, n, seed):
    rng = np.random.default_rng(seed)
    rows = [dict(split=s, preset="clean", path=f"{s}{i}.wav", label=i % 2, system="sys" if i % 2 else "bonafide",
                 source=("fleurs" if i % 4 == 0 else "kathbath") if i % 2 == 0 else "mlaad", score=rng.random())
            for s in ["val", "test"] for i in range(n)]
    dirpath.mkdir()
    pd.DataFrame(rows).to_csv(dirpath / "scores.csv", index=False)
    return dirpath


def test_compare_runs_intersects_clips(tmp_path):
    r1 = _run(tmp_path / "a", 12, 0)
    r2 = _run(tmp_path / "b", 12, 1)
    s = pd.read_csv(r2 / "scores.csv")
    s[s.path != "test0.wav"].to_csv(r2 / "scores.csv", index=False)  # run b lost one fleurs real
    long, wide = _compare()([r1, r2], ["v0", "v1"])
    assert set(long.model) == {"v0", "v1"}
    t = long[(long.split == "test") & (long.source == "fleurs")]
    assert t.n_real.tolist() == [2, 2]  # 3 fleurs reals minus the dropped one, in both runs
    assert {"eer_v0", "eer_v1", "fpr_at_val_threshold_v0", "fpr_at_val_threshold_v1"} <= set(wide.columns)


def test_compare_runs_without_val_rows(tmp_path):
    runs = []
    for name, seed in [("a", 0), ("b", 1)]:
        r = _run(tmp_path / name, 12, seed)
        s = pd.read_csv(r / "scores.csv")
        s[s.split != "val"].to_csv(r / "scores.csv", index=False)
        runs.append(r)
    long, wide = _compare()(runs, ["v0", "v1"])
    assert {"eer_v0", "eer_v1", "fpr_at_val_threshold_v0", "fpr_at_val_threshold_v1"} <= set(wide.columns)
    assert wide.fpr_at_val_threshold_v0.isna().all()

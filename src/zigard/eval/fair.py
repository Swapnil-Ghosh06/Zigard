"""Fair comparison of several heads on the same scored clips (F21).

`exclude_unseen`: fake systems left out of the overall `test_unseen` numbers and of the per-real-source table, e.g.
a newly held-out tool that older heads trained on. Per-system rows always list every system.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from zigard.eval.harness import _row, summarize_by_real_source, summarize_by_system

KEY = ["split", "preset", "path"]


def _common(scores: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    frames = list(scores.values())
    common = frames[0][KEY].drop_duplicates()
    for s in frames[1:]:
        common = common.merge(s[KEY].drop_duplicates(), on=KEY)
    return {label: s.merge(common, on=KEY) for label, s in scores.items()}


def _drop_unseen(frame: pd.DataFrame, systems: Sequence[str]) -> pd.DataFrame:
    return frame[~((frame.split == "test_unseen") & (frame.label == 1) & frame.system.isin(systems))]


def fair_compare(scores: dict[str, pd.DataFrame], exclude_unseen: Sequence[str]
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """{label: scores.csv frame} -> (overall, by_system, by_real_source), long tables with a `model` column."""
    overall, by_system, by_source = [], [], []
    subset = "excl. " + ", ".join(exclude_unseen)
    for label, frame in _common(scores).items():
        fair = _drop_unseen(frame, exclude_unseen)
        for (split, preset), f in frame.groupby(["split", "preset"], sort=False):
            overall.append(dict(model=label, split=split, preset=preset, subset="all", **_row(f)))
            if split == "test_unseen" and exclude_unseen:
                g = fair[(fair.split == split) & (fair.preset == preset)]
                overall.append(dict(model=label, split=split, preset=preset, subset=subset, **_row(g)))
        by_system.append(summarize_by_system(frame).assign(model=label))
        by_source.append(summarize_by_real_source(fair).assign(model=label))
    return pd.DataFrame(overall), pd.concat(by_system, ignore_index=True), pd.concat(by_source, ignore_index=True)

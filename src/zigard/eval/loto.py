"""Leave-one-family-out: how a head trained without a tool family detects that family's test fakes."""

from __future__ import annotations

import pandas as pd

from zigard.data.sources import family_of
from zigard.eval.metrics import compute_eer, fpr_at_fnr

LOTO_COLUMNS = ["family", "preset", "n_real", "n_fake", "eer", "fpr_at_fnr5"]


def loto_rows(scores: pd.DataFrame, family: str) -> pd.DataFrame:
    """Per preset: the family's `test` fakes against every `test` real (scores.csv rows of the held-out head)."""
    test = scores[scores.split == "test"]
    rows = []
    for preset, g in test.groupby("preset", sort=True):
        g = g[(g.label == 0) | ((g.label == 1) & (g.system.map(family_of) == family))]
        s, y = g.score.to_numpy(), g.label.to_numpy()
        rows.append(dict(family=family, preset=preset, n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()),
                         eer=compute_eer(s, y)[0], fpr_at_fnr5=fpr_at_fnr(s, y, 0.05)))
    return pd.DataFrame(rows, columns=LOTO_COLUMNS)

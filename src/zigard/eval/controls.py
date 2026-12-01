"""Sanity controls: how well do trivial cues alone separate real from fake?"""

from __future__ import annotations

import pandas as pd

from zigard.data.audio import load_clip
from zigard.eval.metrics import compute_eer


def duration_only_eer(manifest: pd.DataFrame, splits: tuple[str, ...] = ("test", "test_unseen")) -> pd.DataFrame:
    """EER of a 'classifier' that only sees trimmed clip length (best of either direction).

    Near 0.5 = length carries no label information; far below = model numbers may be inflated.
    """
    rows = []
    for split in splits:
        sub = manifest[manifest.split == split]
        if sub.empty:
            continue
        secs = sub.path.map(lambda p: len(load_clip(p, max_seconds=60.0)) / 16000).to_numpy()
        eer = compute_eer(secs, sub.label.to_numpy())[0]
        rows.append(dict(split=split, n=len(sub), eer=min(eer, 1 - eer)))
    return pd.DataFrame(rows, columns=["split", "n", "eer"])

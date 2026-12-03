"""Pseudo phone calls for the demo-level check: ~1 min of one real speaker, or of one cloning system."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass
class Call:
    group: str  # "real/<source>" or "fake/<system>"
    label: int
    paths: list[str]


def build_calls(manifest: pd.DataFrame, duration: Callable[[str], float], target_seconds: float = 60.0,
                max_per_group: int = 10, fake_test_systems: Sequence[str] = ()) -> list[Call]:
    """Real calls: `test` reals of one speaker, grouped by real source; fake calls: `test_unseen` fakes of one
    system, plus `test` fakes of each of `fake_test_systems` (F21: a seen tool's unseen test speakers).
    Each call takes clips in manifest order until `target_seconds`; no clip is used twice; a speaker or system
    without enough audio left gives no further call."""
    reals = manifest[(manifest.split == "test") & (manifest.label == 0)]
    fakes = manifest[(manifest.label == 1) & ((manifest.split == "test_unseen")
                                               | ((manifest.split == "test") & manifest.system.isin(fake_test_systems)))]
    calls: list[Call] = []
    for label, pool, group_col, key_col in [(0, reals, "source", "speaker"), (1, fakes, "system", "system")]:
        for group, g in pool.groupby(group_col, sort=True):
            made = 0
            for _, k in g.groupby(key_col, sort=True):
                paths, secs = [], 0.0
                for p in k.path:
                    if made >= max_per_group:
                        break
                    paths.append(p)
                    secs += duration(p)
                    if secs >= target_seconds:
                        calls.append(Call(f"{'fake' if label else 'real'}/{group}", label, paths))
                        made += 1
                        paths, secs = [], 0.0
                if made >= max_per_group:
                    break
    return calls

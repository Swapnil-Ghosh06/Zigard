"""Merge unsplit manifest parts into one split manifest."""

from __future__ import annotations

import pandas as pd

from zigard.data.manifest import MANIFEST_COLUMNS, assign_splits, check_no_leaks, split_speakers, validate


def build_manifest(
    parts: list[pd.DataFrame],
    heldout: list[str],
    fixed_split: dict[str, str],
    seed: int = 0,
) -> pd.DataFrame:
    """Concatenate parts and assign splits.

    - Speakers in `fixed_split` keep their split (the Hindi speakers, decided before clips were sampled).
    - Speakers whose clips all come from held-out systems go to test (they are synthetic groups,
      e.g. MLAAD text groups, so there is no human voice to leak).
    - Every other speaker is split per system, so each seen MLAAD system has train, val and test groups.
    """
    df = validate(pd.concat(parts, ignore_index=True)[MANIFEST_COLUMNS])
    mapping = {s: sp for s, sp in fixed_split.items() if s in set(df.speaker)}
    rest = df[~df.speaker.isin(mapping)]
    spk_systems = rest.groupby("speaker").system.agg(set)
    only_heldout = [s for s, systems in spk_systems.items() if systems <= set(heldout)]
    mapping.update({s: "test" for s in only_heldout})
    others = rest[~rest.speaker.isin(only_heldout)]
    for _, g in others.groupby(others.groupby("speaker").system.transform("first")):
        mapping.update(split_speakers(sorted(g.speaker.unique()), seed=seed))
    out = assign_splits(df, heldout_systems=heldout, speaker_split=mapping)
    check_no_leaks(out, heldout)
    return out

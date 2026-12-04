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


def resplit(manifest: pd.DataFrame, heldout: list[str], seed: int = 0) -> pd.DataFrame:
    """Re-split an already split manifest for a new held-out list, reading no audio (F21).

    Every speaker keeps its split (`test_unseen` counts as test) except speakers whose clips all come from systems
    whose held-out status changed; those are re-split by `build_manifest` (newly held out -> test_unseen, newly seen
    -> per-system train/val/test). The mirrored `test_unseen` reals are dropped first and rebuilt.
    """
    df = manifest[~((manifest.split == "test_unseen") & (manifest.label == 0))]
    was_heldout = set(df[df.split == "test_unseen"].system)
    swapped = (was_heldout ^ set(heldout)) & set(df.system)
    spk_systems = df.groupby("speaker").system.agg(set)
    free = {s for s, systems in spk_systems.items() if systems <= swapped}
    fixed = {s: ("test" if sp == "test_unseen" else sp)
             for s, sp in df.drop_duplicates("speaker").set_index("speaker").split.items() if s not in free}
    return build_manifest([df.assign(split="")], heldout, fixed, seed=seed)


def english_eval_manifest(svarah: pd.DataFrame, fakes: pd.DataFrame, hindi: pd.DataFrame) -> pd.DataFrame:
    """Indian English evaluation manifest (English baseline; nothing in it is trained on).

    Svarah reals go to `test` (for pseudo calls) and again to `test_unseen`, paired there with the English `fakes`,
    the way hindi_v4 mirrors its test reals. The Hindi manifest's `val` rows are kept so each head's Hindi `val`
    threshold applies. Refuses fake systems that appear in the Hindi `train` split (exact system names; tool
    families with other names, such as MLAAD's `OpenVoiceV2` versus our `openvoice_v2`, are excluded by the caller).
    """
    seen = set(hindi[(hindi.split == "train") & (hindi.label == 1)].system) & set(fakes.system)
    if seen:
        raise ValueError(f"fake systems the heads trained on: {sorted(seen)}")
    reals = svarah.assign(split="test")
    out = pd.concat([hindi[hindi.split == "val"], reals, reals.assign(split="test_unseen"),
                     fakes.assign(split="test_unseen")], ignore_index=True)
    return validate(out[MANIFEST_COLUMNS])

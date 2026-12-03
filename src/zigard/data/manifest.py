"""The manifest CSV is the single contract between data, training and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_COLUMNS = ["path", "label", "speaker", "language", "system", "split", "source"]
BONAFIDE = "bonafide"
SPLITS = ("train", "val", "test", "test_unseen")


class LeakError(ValueError):
    """The splits would let the model see test speakers or held-out cloners during training."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    if not df.label.isin([0, 1]).all():
        raise ValueError("label must be 0 (real) or 1 (fake)")
    real = df.label == 0
    if (real != (df.system == BONAFIDE)).any():
        raise ValueError(f"system must be {BONAFIDE!r} exactly for real clips (label 0)")
    return df


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"speaker": str, "split": str}, keep_default_na=False)
    return validate(df)[MANIFEST_COLUMNS]


def split_speakers(
    speakers: list[str],
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
    force_test: list[str] | set[str] = (),
) -> dict[str, str]:
    """Map each speaker to train/val/test. `force_test` speakers always go to test."""
    forced = sorted(set(force_test) & set(speakers))
    rest = np.array(sorted(set(speakers) - set(forced)))
    rest = rest[np.random.default_rng(seed).permutation(len(rest))]
    n = len(speakers)
    n_test = max(1, round(test_frac * n)) - len(forced)
    n_val = max(1, round(val_frac * n))
    n_test = max(0, n_test)
    if n_test + n_val >= len(rest):
        raise ValueError(f"only {n} speakers: not enough for train/val/test")
    mapping = {s: "test" for s in [*forced, *rest[:n_test]]}
    mapping.update({s: "val" for s in rest[n_test : n_test + n_val]})
    mapping.update({s: "train" for s in rest[n_test + n_val :]})
    return mapping


def assign_splits(
    df: pd.DataFrame,
    heldout_systems: list[str],
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
    force_test_speakers: list[str] | set[str] = (),
    speaker_split: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Split by speaker into train/val/test; fakes from `heldout_systems` go only to `test_unseen`.

    `test_unseen` = held-out-system fakes from test speakers + those speakers' real clips.
    Held-out-system fakes from train/val speakers are dropped (they would leak the speaker).
    Pass `speaker_split` (from `split_speakers`) to reuse a split decided before clips were chosen.
    """
    validate(df)
    unknown = sorted(set(heldout_systems) - set(df.system))
    if unknown:
        raise ValueError(f"held-out systems not in the manifest: {unknown}; known: {sorted(set(df.system))}")
    if speaker_split is None:
        speaker_split = split_speakers(sorted(df.speaker.unique()), val_frac, test_frac, seed, force_test_speakers)
    missing = set(df.speaker) - set(speaker_split)
    if missing:
        raise ValueError(f"speakers missing from speaker_split: {sorted(missing)[:5]}")

    out = df.copy()
    out["split"] = out.speaker.map(speaker_split)
    heldout = out.system.isin(heldout_systems)
    seen = out[~heldout]
    unseen_fakes = out[heldout & (out.split == "test")]
    unseen_reals = out[(out.split == "test") & (out.label == 0)]
    unseen = pd.concat([unseen_fakes, unseen_reals]).assign(split="test_unseen")
    return pd.concat([seen, unseen], ignore_index=True)[MANIFEST_COLUMNS]


def check_no_leaks(df: pd.DataFrame, heldout_systems: list[str]) -> None:
    """Raise LeakError if a speaker spans splits, a held-out cloner appears outside test_unseen,
    or test_unseen has no held-out fakes at all (nothing was actually held out)."""
    spk = {s: set(df[df.split == s].speaker) for s in SPLITS}
    spk["test"] |= spk["test_unseen"]
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        both = spk[a] & spk[b]
        if both:
            raise LeakError(f"speakers in both {a} and {b}: {sorted(both)[:5]}")
    fakes = df[df.label == 1]
    outside = sorted(set(fakes[(fakes.split != "test_unseen") & fakes.system.isin(heldout_systems)].system))
    if outside:
        raise LeakError(f"held-out systems also outside test_unseen: {outside}")
    unseen = fakes[fakes.split == "test_unseen"]
    if not unseen.system.isin(heldout_systems).any():
        raise LeakError(f"test_unseen has no held-out fakes from {heldout_systems}")
    stray = sorted(set(unseen.system) - set(heldout_systems))
    if stray:
        raise LeakError(f"test_unseen has fakes from non-held-out systems: {stray}")


def split_changes(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """One row per path: its splits in `old` and `new` ("test+test_unseen" for mirrored reals; NaN if absent)."""
    def splits(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("path").agg(system=("system", "first"), split=("split", lambda s: "+".join(sorted(s))))

    a, b = splits(old), splits(new)
    out = a.rename(columns={"split": "old_split"}).join(b.split.rename("new_split"), how="outer")
    out["system"] = out.system.fillna(b.system)
    return out.reset_index()

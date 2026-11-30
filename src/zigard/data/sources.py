"""Map public dataset records to manifest rows.

IndicSynth (CC BY-NC 4.0) holds only cloned clips; each one imitates a Kathbath speaker
("Target Speaker ID"). Kathbath (CC BY 4.0, gated) holds the matching real clips. Both
use the same Kathbath speaker IDs, so speaker-disjoint splits hold across real and fake.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from zigard.data.audio import ClipTooShortError, load_clip

from zigard.data.manifest import BONAFIDE, MANIFEST_COLUMNS

LANG = "hi"


def speaker_key(speaker_id: int | float, lang: str = LANG) -> str:
    return f"{lang}-{int(speaker_id)}"


def _row(path: str, label: int, speaker: str, system: str, source: str, lang: str) -> dict:
    values = dict(path=path, label=label, speaker=speaker, language=lang, system=system, split="", source=source)
    return {c: values[c] for c in MANIFEST_COLUMNS}


def indicsynth_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    return _row(audio_path, 1, speaker_key(record["Target Speaker ID"], lang), str(record["Generative Model"]), "indicsynth", lang)


def kathbath_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    return _row(audio_path, 0, speaker_key(record["speaker_id"], lang), BONAFIDE, "kathbath", lang)


def select_balanced(meta: pd.DataFrame, per_system: int, seed: int = 0) -> pd.DataFrame:
    """Pick `per_system` clips from each generative model, round-robin across target speakers."""
    picks = []
    for _, g in meta.groupby("Generative Model", sort=True):
        g = g.sample(frac=1.0, random_state=seed)
        g = g.assign(_rank=g.groupby("Target Speaker ID").cumcount())
        picks.append(g.sort_values(["_rank", "Target Speaker ID"], kind="stable").head(per_system).drop(columns="_rank"))
    return pd.concat(picks).reset_index(drop=True)


def vc_source_speakers(meta: pd.DataFrame, lang: str = LANG) -> set[str]:
    """Speakers whose real recordings were re-voiced by a voice-conversion system (non-null source)."""
    src = meta["Source Speaker_ID"].dropna()
    return {speaker_key(s, lang) for s in src.unique()}


def select_heldout(meta: pd.DataFrame, systems: list[str], test_speakers: set[str], n: int, seed: int = 0,
                   lang: str = LANG) -> pd.DataFrame:
    """Up to `n` fakes per held-out system whose target AND source speakers are both test speakers."""
    m = meta[meta["Generative Model"].isin(systems)]
    tgt_ok = m["Target Speaker ID"].map(lambda s: speaker_key(s, lang)).isin(test_speakers)
    src = m["Source Speaker_ID"]
    src_ok = src.isna() | src.map(lambda s: s == s and speaker_key(s, lang) in test_speakers)
    return select_balanced(m[tgt_ok & src_ok], per_system=n, seed=seed)


def write_atomic(path: str | Path, data: bytes) -> None:
    """Write via a .part file + rename, so an interrupted download never leaves a truncated clip."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def drop_unloadable(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (loadable, dropped): drops clips that are unreadable or too short after trimming."""
    ok = []
    for path in df.path:
        try:
            load_clip(path)
            ok.append(True)
        except (ClipTooShortError, RuntimeError, OSError, ValueError):
            ok.append(False)
    mask = pd.Series(ok, index=df.index)
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)

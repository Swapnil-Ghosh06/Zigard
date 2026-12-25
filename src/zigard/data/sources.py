"""Map public dataset records to manifest rows.

IndicSynth (CC BY-NC 4.0) holds only cloned clips; each one imitates a Kathbath speaker
("Target Speaker ID"). Kathbath (CC BY 4.0, gated) holds the matching real clips. Both
use the same Kathbath speaker IDs, so speaker-disjoint splits hold across real and fake.
"""

from __future__ import annotations

import math
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from zigard.data.audio import ClipTooShortError, load_clip

from zigard.data.manifest import BONAFIDE, MANIFEST_COLUMNS

LANG = "hi"

# Licence of each source: only commercial sources may train a model that is sold (F13).
COMMERCIAL_SOURCES = frozenset({"kathbath", "fleurs", "indicvoices", "lahaja", "zigard_gen", "svarah"})
NONCOMMERCIAL_SOURCES = frozenset({"indicsynth", "mlaad"})  # CC BY-NC 4.0

# Systems built on the same underlying model form one family (left out together in leave-one-family-out).
TOOL_FAMILIES = {"mlaad/tts_models_multilingual_multi-dataset_xtts_v2": "xtts_v2"}


def family_of(system: str) -> str:
    return TOOL_FAMILIES.get(system, system)


def commercial_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows from commercially usable sources (rows a sellable model may train on)."""
    unknown = set(df.source) - COMMERCIAL_SOURCES - NONCOMMERCIAL_SOURCES
    if unknown:
        raise ValueError(f"sources with no licence entry: {sorted(unknown)}")
    return df.source.isin(COMMERCIAL_SOURCES)


def family_mask(df: pd.DataFrame, family: str) -> pd.Series:
    """False for train/val rows of `family` (left out of training); test rows stay True."""
    fam = df.system.map(family_of)
    if family not in set(fam):
        raise ValueError(f"no system of family {family!r} in the manifest")
    return ~((fam == family) & df.split.isin(["train", "val"]))


def path_prefix_mask(df: pd.DataFrame, prefixes: list[str]) -> pd.Series:
    """False for train/val rows whose path starts with one of `prefixes` (left out of training); test rows stay True."""
    hit = df.path.str.startswith(tuple(prefixes))
    unused = [p for p in prefixes if not df.path.str.startswith(p).any()]
    if unused:
        raise ValueError(f"no path in the manifest starts with {unused}")
    return ~(hit & df.split.isin(["train", "val"]))


def speaker_key(speaker_id: int | float, lang: str = LANG) -> str:
    return f"{lang}-{int(speaker_id)}"


def _row(path: str, label: int, speaker: str, system: str, source: str, lang: str) -> dict:
    values = dict(path=path, label=label, speaker=speaker, language=lang, system=system, split="", source=source)
    return {c: values[c] for c in MANIFEST_COLUMNS}


def indicsynth_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    return _row(audio_path, 1, speaker_key(record["Target Speaker ID"], lang), str(record["Generative Model"]), "indicsynth", lang)


def kathbath_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    return _row(audio_path, 0, speaker_key(record["speaker_id"], lang), BONAFIDE, "kathbath", lang)


def mlaad_row(record: dict, audio_path: str, system_folder: str, lang: str = LANG) -> dict:
    """MLAAD fake. No human speaker: the 'speaker' is one of 10 stable groups of the source text file."""
    group = zlib.crc32(str(record["original_file"]).encode()) % 10
    system = f"mlaad/{system_folder}"
    return _row(audio_path, 1, f"{system}/g{group}", system, "mlaad", lang)


def indicvoices_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    """IndicVoices real clip; speaker ids are namespaced so they never collide with Kathbath's `hi-<id>`."""
    return _row(audio_path, 0, f"indicvoices/{record['speaker_id']}", BONAFIDE, "indicvoices", lang)


def lahaja_row(record: dict, audio_path: str, lang: str = LANG) -> dict:
    """Lahaja real clip (test-only source)."""
    return _row(audio_path, 0, f"lahaja/{record['sp_id']}", BONAFIDE, "lahaja", lang)


SVARAH_SPEAKER_FIELDS = ["gender", "age-group", "primary_language", "native_place_state", "native_place_district",
                         "highest_qualification", "job_category", "occupation_domain"]


def svarah_row(record: dict, audio_path: str, lang: str = "en") -> dict:
    """Svarah real clip (Indian-accented English, CC BY 4.0; F22 real-world check). Svarah has no speaker column and
    its file-name ids are per recording session, so the speaker key is a hash of the speaker's metadata
    (115 distinct values for the card's 117 speakers: a near-exact proxy)."""
    key = zlib.crc32("|".join(str(record.get(k, "")) for k in SVARAH_SPEAKER_FIELDS).encode())
    return _row(audio_path, 0, f"svarah/{key:08x}", BONAFIDE, "svarah", lang)


def cap_per_speaker(df: pd.DataFrame, n: int, seed: int = 0, speaker_col: str = "speaker") -> pd.DataFrame:
    """Keep at most `n` random rows per speaker (seeded; original row order kept)."""
    shuffled = df.sample(frac=1.0, random_state=seed)
    kept = shuffled[shuffled.groupby(speaker_col).cumcount() < n]
    return df.loc[sorted(kept.index)]


# FLEURS split -> Zigard split. FLEURS has no speaker ids, but its train speakers differ from its
# validation/test speakers, so keeping its splits keeps speakers apart.
FLEURS_SPLITS = {"train": "train", "validation": "val", "test": "test"}


def fleurs_row(record: dict, audio_path: str, fleurs_split: str, lang: str = LANG) -> dict:
    """FLEURS real clip; 'speaker' = fleurs/<split>/<sentence id> (pinned to its FLEURS split)."""
    if fleurs_split not in FLEURS_SPLITS:
        raise ValueError(f"unknown FLEURS split {fleurs_split!r}")
    return _row(audio_path, 0, f"fleurs/{fleurs_split}/{int(record['id'])}", BONAFIDE, "fleurs", lang)


def select_balanced(meta: pd.DataFrame, per_system: int, seed: int = 0,
                    balance_col: str = "Target Speaker ID") -> pd.DataFrame:
    """Pick `per_system` clips per generative model, round-robin across `balance_col` values (per clip,
    ignoring row groups: costs more download, but keeps a small set diverse)."""
    picks = []
    for _, g in meta.groupby("Generative Model", sort=True):
        g = g.sample(frac=1.0, random_state=seed)
        g = g.assign(_rank=g.groupby(balance_col).cumcount())
        picks.append(g.sort_values(["_rank", balance_col], kind="stable").head(per_system).drop(columns="_rank"))
    return pd.concat(picks).reset_index(drop=True)


def vc_source_speakers(meta: pd.DataFrame, lang: str = LANG) -> set[str]:
    """Speakers whose real recordings were re-voiced by a voice-conversion system (non-null source)."""
    src = meta["Source Speaker_ID"].dropna()
    return {speaker_key(s, lang) for s in src.unique()}


def heldout_eligible(meta: pd.DataFrame, systems: list[str], test_speakers: set[str], lang: str = LANG) -> pd.DataFrame:
    """Held-out-system fakes whose target AND (if any) source speaker are both test speakers."""
    m = meta[meta["Generative Model"].isin(systems)]
    tgt_ok = m["Target Speaker ID"].map(lambda s: speaker_key(s, lang)).isin(test_speakers)
    src_ok = m["Source Speaker_ID"].map(lambda s: s != s or speaker_key(s, lang) in test_speakers)
    return m[tgt_ok & src_ok]


def pick_rowgroups(rows: pd.DataFrame, n: int, balance_col: str, seed: int = 0,
                   group_cols: tuple[str, str] = ("shard", "row_group")) -> pd.DataFrame:
    """Pick up to `n` rows, balanced over `balance_col`, from as few parquet row groups as possible.

    Downloads are per row group (~100 clips), so choosing clips scattered across groups multiplies
    the download size. Greedy: repeatedly take the row group that adds the most rows still under
    each value's cap (cap = ceil(n / #values), raised if some values run out).
    """
    rng = np.random.default_rng(seed)
    keys = list(rows.groupby(list(group_cols)).groups)
    keys = [keys[i] for i in rng.permutation(len(keys))]  # seeded tie-breaking
    by_group = {k: g.sample(frac=1.0, random_state=seed) for k, g in rows.groupby(list(group_cols))}
    avail = {k: by_group[k][balance_col].value_counts().to_dict() for k in keys}
    counts: dict = {}
    cap = math.ceil(n / max(1, rows[balance_col].nunique()))
    taken, total, used = [], 0, set()
    while total < n:
        def gain(k):
            return sum(min(c, cap - counts.get(v, 0)) for v, c in avail[k].items() if counts.get(v, 0) < cap)
        best = max((k for k in keys if k not in used), key=gain, default=None)
        if best is None:
            break
        if gain(best) == 0:
            cap += 1
            continue
        used.add(best)
        g = by_group[best]
        for idx, v in zip(g.index, g[balance_col]):
            if total >= n:
                break
            if counts.get(v, 0) < cap:
                counts[v] = counts.get(v, 0) + 1
                taken.append(idx)
                total += 1
    order = [*group_cols, "row"] if "row" in rows else list(group_cols)
    return rows.loc[taken].sort_values(order, kind="stable")


def write_atomic(path: str | Path, data: bytes) -> None:
    """Write via a .part file + rename, so an interrupted download never leaves a truncated clip."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def drop_short(df: pd.DataFrame, min_seconds: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (kept, dropped): drops clips with less than `min_seconds` of audio after
    trimming, so no clip needs tiling to fill the model window (tiling hit reals far more often)."""
    ok = []
    for path in df.path:
        try:
            ok.append(len(load_clip(path, min_seconds=min_seconds)) >= int(min_seconds * 16000))
        except (ClipTooShortError, RuntimeError, OSError, ValueError):
            ok.append(False)
    mask = pd.Series(ok, index=df.index)
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)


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

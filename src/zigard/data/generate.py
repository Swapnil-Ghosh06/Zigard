"""Plan and run fake generation (F13).

Planning is pure and happens before any audio exists: every job fixes its tool, split, speaker, reference
voice, content (text or source utterance) and output path. Rules (spec F13):
- reference voice and text/source come from the same split; the text is never the reference clip's own;
- at most `per_speaker` jobs per reference speaker per tool; references alternate Kathbath / IndicVoices so
  no real corpus is "the one without fakes";
- `indicf5_own` (a held-out tool) uses test speakers only and its rows go to `test_unseen`.

`run_jobs` turns a jobs CSV into WAVs with a tool-specific `synth(job) -> (wav, sr)`, resumably: a job is done
when its output exists; outputs are written as 16-bit PCM WAV (clipped to [-1, 1]) at the tool's
native rate, to `<out>.part` and renamed, so a crash never leaves a "done" file.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import soundfile as sf

from zigard.data.audio import load_clip
from zigard.data.manifest import MANIFEST_COLUMNS
from zigard.data.sources import LANG, _row

SILENT_PEAK = 1e-3  # peak below this (full scale 1.0): the generator produced silence
_TAG = re.compile(r"<[^>]*>|\[[^\]]*\]")


def strip_tags(text: str) -> str:
    """Drop transcript annotation tags (`<unintelligible>`, `[noise]`): TTS would speak them aloud."""
    return " ".join(_TAG.sub(" ", text).split())


JOB_COLUMNS = ["job_id", "tool", "split", "speaker", "ref_path", "src_path", "text", "out_path"]
CLONE_SOURCES = ("kathbath", "indicvoices")
HELDOUT_GEN_TOOLS = frozenset({"indicf5_own"})
GEN_SOURCE = "zigard_gen"
GEN_ROOT = "data/gen"
PARLER_SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _quotas(n: int, weights: dict[str, float]) -> dict[str, int]:
    """Split n across keys in proportion to weights (largest remainder)."""
    total = sum(weights.values())
    raw = {k: n * w / total for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def _pick_refs(pool: pd.DataFrame, k: int, per_speaker: int, rng: np.random.Generator) -> list[pd.Series]:
    """Up to k reference clips: speakers interleaved across sources, each speaker used at most per_speaker times."""
    by_source = []
    for _, g in pool.groupby("source", sort=True):
        speakers = list(g.speaker.unique())
        rng.shuffle(speakers)
        by_source.append([(s, g[g.speaker == s].sample(frac=1, random_state=int(rng.integers(2**31)))) for s in speakers])
    order = []
    for rnd in range(per_speaker):
        for i in range(max((len(s) for s in by_source), default=0)):
            for spk_list in by_source:
                if i < len(spk_list):
                    spk, clips = spk_list[i]
                    order.append(clips.iloc[rnd % len(clips)])
    return order[:k]


def _job_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=JOB_COLUMNS)


def _job(tool: str, split: str, i: int, speaker: str, ref: str, src: str, text: str) -> dict:
    job_id = f"{tool}_{split}_{i:05d}"
    return dict(job_id=job_id, tool=tool, split=split, speaker=speaker, ref_path=ref, src_path=src, text=text,
                out_path=f"{GEN_ROOT}/{tool}/{job_id}.wav")


def _real_pool(reals: pd.DataFrame, splits: tuple[str, ...]) -> pd.DataFrame:
    return reals[(reals.label == 0) & reals.split.isin(splits) & reals.source.isin(CLONE_SOURCES)]


def plan_clone_jobs(reals: pd.DataFrame, texts: pd.DataFrame, tool: str, n: int, per_speaker: int = 2,
                    seed: int = 0, splits: tuple[str, ...] = ("train", "val", "test")) -> pd.DataFrame:
    """Zero-shot cloning jobs: reference = a real clip (its speaker is the job's speaker), text from another clip
    of the same split. Returns fewer than n jobs when speakers x per_speaker runs out."""
    heldout = tool in HELDOUT_GEN_TOOLS
    if heldout:
        splits = ("test",)
    rng = np.random.default_rng(seed)
    pool = _real_pool(reals, splits)
    quotas = _quotas(n, {s: pool[pool.split == s].speaker.nunique() for s in splits})
    rows = []
    for split in splits:
        tx = texts[texts.split == split]
        for ref in _pick_refs(pool[pool.split == split], quotas[split], per_speaker, rng):
            options = tx[tx.path != ref.path].text.to_numpy()
            rows.append(_job(tool, "test_unseen" if heldout else split, len(rows), ref.speaker, ref.path, "",
                             str(rng.choice(options))))
    return _job_frame(rows)


def plan_vc_jobs(reals: pd.DataFrame, tool: str, n: int, per_speaker: int = 2, seed: int = 0,
                 splits: tuple[str, ...] = ("train", "val", "test")) -> pd.DataFrame:
    """Voice-conversion jobs: target timbre = ref_path (the job's speaker), content = src_path, a clip of a
    different speaker of the same split."""
    rng = np.random.default_rng(seed)
    pool = _real_pool(reals, splits)
    quotas = _quotas(n, {s: pool[pool.split == s].speaker.nunique() for s in splits})
    rows = []
    for split in splits:
        sub = pool[pool.split == split]
        for ref in _pick_refs(sub, quotas[split], per_speaker, rng):
            src = str(rng.choice(sub[sub.speaker != ref.speaker].path.to_numpy()))
            rows.append(_job(tool, split, len(rows), ref.speaker, ref.path, src, ""))
    return _job_frame(rows)


def parler_speaker_split(voices: list[str], seed: int = 0, tool: str = "indic_parler") -> dict[str, str]:
    """Pin a preset-voice TTS's voices (`<tool>/<voice>`) to train/val/test, ~70/15/15, >= 1 each."""
    if len(voices) < 3:
        raise ValueError(f"need >= 3 voices for train/val/test, got {len(voices)}")
    order = list(sorted(voices))
    np.random.default_rng(seed).shuffle(order)
    n_val = max(1, round(PARLER_SPLIT_FRACTIONS["val"] * len(order)))
    n_test = max(1, round(PARLER_SPLIT_FRACTIONS["test"] * len(order)))
    split_of = {v: "test" for v in order[:n_test]}
    split_of.update({v: "val" for v in order[n_test:n_test + n_val]})
    split_of.update({v: "train" for v in order[n_test + n_val:]})
    return {f"{tool}/{v}": s for v, s in split_of.items()}


def plan_parler_jobs(voices: list[str], texts: pd.DataFrame, n: int, seed: int = 0,
                     tool: str = "indic_parler") -> pd.DataFrame:
    """Description-conditioned TTS jobs: speaker = a pinned preset voice, text from the voice's split."""
    rng = np.random.default_rng(seed)
    mapping = parler_speaker_split(voices, seed, tool)
    rows = []
    for split, k in _quotas(n, PARLER_SPLIT_FRACTIONS).items():
        speakers = sorted(s for s, sp in mapping.items() if sp == split)
        options = texts[texts.split == split].text.to_numpy()
        picks = rng.choice(options, size=k, replace=k > len(options))
        for j, text in enumerate(picks):
            rows.append(_job(tool, split, len(rows), speakers[j % len(speakers)], "", "", str(text)))
    return _job_frame(rows)


def gen_part(jobs: pd.DataFrame, min_seconds: float = 4.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (manifest rows for usable outputs, dropped jobs with reason: missing / unloadable / short)."""
    rows, dropped = [], []
    for job in jobs.itertuples(index=False):
        if not Path(job.out_path).exists():
            dropped.append((job.job_id, "missing"))
            continue
        try:
            raw, _ = sf.read(job.out_path, dtype="float32")
            wav = load_clip(job.out_path, min_seconds=1.0)
        except Exception:  # noqa: BLE001 - any decode failure means the file is unusable
            dropped.append((job.job_id, "unloadable"))
            continue
        if not np.isfinite(raw).all() or np.abs(raw).max(initial=0.0) < SILENT_PEAK:
            dropped.append((job.job_id, "silent"))  # a collapsed generator must not become "silence = fake"
            continue
        if len(wav) < int(min_seconds * 16000):
            dropped.append((job.job_id, "short"))
            continue
        rows.append(_row(job.out_path, 1, job.speaker, job.tool, GEN_SOURCE, LANG))
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), pd.DataFrame(dropped, columns=["job_id", "reason"])


def run_jobs(jobs_csv: Path | str, synth: Callable[[pd.Series], tuple[np.ndarray, int]],
             limit: int | None = None) -> dict[str, int]:
    """Generate every job whose output is missing; failures go to `<jobs_csv>.failures.csv` and the run goes on."""
    jobs = pd.read_csv(jobs_csv, dtype=str, keep_default_na=False)
    counts = {"done_before": 0, "written": 0, "failed": 0}
    failures = []
    for _, job in jobs.iterrows():
        out = Path(job.out_path)
        if out.exists():
            counts["done_before"] += 1
            continue
        if limit is not None and counts["written"] + counts["failed"] >= limit:
            break
        try:
            t0 = time.perf_counter()
            wav, sr = synth(job)
            secs = time.perf_counter() - t0
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(out.name + ".part")
            wav = np.asarray(wav, dtype=np.float32)
            if not np.isfinite(wav).all() or np.abs(wav).max(initial=0.0) < SILENT_PEAK:
                raise ValueError("generator output is silent or not finite")
            pcm = np.round(np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)
            sf.write(part, pcm, int(sr), format="WAV", subtype="PCM_16")
            os.replace(part, out)
            counts["written"] += 1
            print(f"clip {job.job_id} {secs:.2f}s", flush=True)  # generation time only (no load), for timing runs
        except Exception as e:  # noqa: BLE001 - one bad job must not stop a multi-hour run
            failures.append((job.job_id, f"{type(e).__name__}: {e}"))
            counts["failed"] += 1
    pd.DataFrame(failures, columns=["job_id", "error"]).to_csv(f"{jobs_csv}.failures.csv", index=False)
    return counts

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


def clip_calls(manifest: pd.DataFrame, split: str, sources: Sequence[str], per_source: int,
               seed: int = 0) -> list[Call]:
    """One "call" per real clip, as a user would upload it: up to `per_source` random `split` reals per source (F22)."""
    reals = manifest[(manifest.split == split) & (manifest.label == 0) & manifest.source.isin(sources)]
    calls = []
    for source, g in reals.groupby("source", sort=True):
        for p in g.sample(min(per_source, len(g)), random_state=seed).sort_index().path:
            calls.append(Call(f"real/{source}", 0, [p]))
    return calls


CALL_COLUMNS = ["call", "group", "label", "model", "seconds", "windows", "score", "worst_start_s", "percent",
                "verdict", "first_path"]


def score_calls(calls: list[Call], load: Callable, encode: Callable, heads: list[tuple[str, Callable, dict]],
                preset: str | None = None, seed: int = 0, progress_every: int = 10,
                condition: str | None = None) -> pd.DataFrame:
    """Score each call exactly as the predictor does (speech windows, max over windows, calibrated percent), each
    window encoded once and scored by every `(label, head, calibration)`. `preset=None` scores the audio as given
    (an upload); otherwise it is first passed through that phone preset. `condition` (F22) first applies an everyday
    recording condition (`zigard.channel.recording`), as if the speaker had recorded it on a phone or in a browser;
    with both, the recording comes first, then the phone line. Calls with no speech window get verdict "no speech"."""
    import numpy as np
    import torch

    from zigard.channel.simulator import apply_channel
    from zigard.predict import real_percent, split_windows, verdict

    rng = np.random.default_rng(seed)
    rows = []
    for n, call in enumerate(calls, 1):
        wav = np.concatenate([load(p) for p in call.paths])
        if condition is not None:
            from zigard.channel.recording import apply_recording

            wav = apply_recording(wav, condition)
        if preset is not None:
            wav = apply_channel(wav, preset, rng=rng)
        speech = [w for w in split_windows(wav) if w.speech]
        base = dict(call=n, group=call.group, label=call.label, seconds=len(wav) / 16000, windows=len(speech),
                    first_path=call.paths[0])
        if not speech:
            rows += [dict(base, model=m, score=float("nan"), worst_start_s=float("nan"), percent=float("nan"),
                          verdict="no speech") for m, _, _ in heads]
            continue
        with torch.no_grad():
            feats = torch.cat([encode(torch.from_numpy(np.stack([w.samples for w in speech[i:i + 8]])))
                               for i in range(0, len(speech), 8)]).float()
            for label, head, cal in heads:
                s = head(feats).float().reshape(-1)
                k = int(s.argmax())
                pct = real_percent(float(s[k]), cal, len(speech))
                rows.append(dict(base, model=label, score=float(s[k]), worst_start_s=speech[k].start_s,
                                 percent=pct, verdict=verdict(pct)))
        if progress_every and n % progress_every == 0:
            print(f"  {n}/{len(calls)} calls", flush=True)
    return pd.DataFrame(rows, columns=CALL_COLUMNS)

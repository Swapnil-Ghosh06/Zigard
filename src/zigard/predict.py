"""Score a whole recording: 4 s windows, max over windows, and a calibrated 3-band verdict (F17-F19).

    from zigard import predict
    p = predict("call.wav")   # p.score, p.percent, p.verdict, p.windows
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from zigard.data.audio import load_clip, normalize

SR = 16000
WINDOW_SECONDS = 4.0  # the training crop length
MAX_SECONDS = 3600.0  # load_clip cap for whole calls
DEFAULT_RUN = Path("runs/2026-12-02-xlsr-head-v1")
CLONED_QUANTILE = 0.99  # 1% of val reals reach "likely cloned"
UNSURE_QUANTILE = 0.90


@dataclass
class Window:
    start_s: float
    end_s: float
    samples: np.ndarray


@dataclass
class Prediction:
    score: float  # max window logit, higher = more likely fake
    percent: float  # share of val real clips scoring below this one (0-100), not a probability of fake
    verdict: str
    windows: list[tuple[float, float, float]]  # (start_s, end_s, score)


def split_windows(wav: np.ndarray, sr: int = SR, seconds: float = WINDOW_SECONDS,
                  min_seconds: float = 1.0) -> list[Window]:
    """Non-overlapping full windows; a leftover tail becomes the recording's final `seconds` (overlapping the
    previous window) instead of being tiled: a tiled 1 s tail scores as fake on real voices. Only a recording
    shorter than `seconds` is tiled, as ClipDataset does; one shorter than `min_seconds` gives no windows."""
    n = int(seconds * sr)
    if len(wav) < int(min_seconds * sr):
        return []
    if len(wav) < n:
        return [Window(0.0, len(wav) / sr, normalize(np.tile(wav, math.ceil(n / len(wav)))[:n]))]
    starts = list(range(0, len(wav) - n + 1, n))
    if starts[-1] + n < len(wav):
        starts.append(len(wav) - n)
    return [Window(st / sr, (st + n) / sr, normalize(wav[st:st + n])) for st in starts]


def calibrate(real_scores) -> dict:
    s = np.asarray(real_scores, dtype=float)
    return {"cloned_threshold": float(np.quantile(s, CLONED_QUANTILE)),
            "unsure_threshold": float(np.quantile(s, UNSURE_QUANTILE)), "n_real": int(len(s)),
            "real_percentiles": np.quantile(s, np.linspace(0, 1, 101)).tolist()}


def real_percent(score: float, cal: dict) -> float:
    """How unusual the score is for a real voice: % of val real clips scoring below it (0-100)."""
    return float(np.interp(score, cal["real_percentiles"], np.arange(101.0)))


def verdict(score: float, cal: dict) -> str:
    if score >= cal["cloned_threshold"]:
        return "likely cloned"
    return "unsure" if score >= cal["unsure_threshold"] else "likely real"


class Predictor:
    def __init__(self, detector: torch.nn.Module, calibration: dict, batch_size: int = 8) -> None:
        self.detector, self.cal, self.batch_size = detector.eval(), calibration, batch_size

    @classmethod
    def from_run(cls, run_dir: Path | str = DEFAULT_RUN, device: str | None = None) -> Predictor:
        from zigard.models.head import XLSRDetector, load_head
        from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder

        run_dir = Path(run_dir)
        cal_path = run_dir / "calibration.json"
        if not cal_path.exists():
            raise FileNotFoundError(f"{cal_path} missing: run `uv run python scripts/calibrate.py --run {run_dir}`")
        det = XLSRDetector(SSLEncoder(DEFAULT_ENCODER, device=device), load_head(run_dir))
        return cls(det, json.loads(cal_path.read_text()))

    @torch.no_grad()
    def __call__(self, path: Path | str) -> Prediction:
        windows = split_windows(load_clip(path, max_seconds=MAX_SECONDS))
        scores: list[float] = []
        for i in range(0, len(windows), self.batch_size):
            batch = torch.from_numpy(np.stack([w.samples for w in windows[i:i + self.batch_size]]))
            scores += self.detector(batch).float().cpu().tolist()
        score = max(scores)
        return Prediction(score, real_percent(score, self.cal), verdict(score, self.cal),
                          [(w.start_s, w.end_s, s) for w, s in zip(windows, scores)])


_cache: dict[str, Predictor] = {}


def predict(path: Path | str, run_dir: Path | str = DEFAULT_RUN) -> Prediction:
    """Score one recording with the model in `run_dir` (loaded once, then reused)."""
    key = str(Path(run_dir).resolve())
    if key not in _cache:
        _cache[key] = Predictor.from_run(run_dir)
    return _cache[key](path)

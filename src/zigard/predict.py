"""Score a whole recording: 4 s windows, max over speech windows, and a calibrated 3-band verdict (F17-F19).

    from zigard.predict import predict
    p = predict("call.wav")   # p.verdict, p.percent, p.score, p.windows

`percent` estimates how many real recordings with the same number of speech windows would score lower
(F(score) ** k from the val real window scores, k = windows scored), so "likely cloned" (>= 99) means about 1%
of real calls of that length, whatever the length. Windows are treated as independent, which over-corrects
for one speaker's correlated windows: long calls lean towards "likely real" rather than false alarms.

Raises `zigard.data.audio.ClipTooShortError` (under 1 s after trimming), `NoSpeechError` (no window with
speech) and `StaleCalibrationError` (calibration.json does not match the head or preprocessing).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from zigard.data.audio import PREPROCESS_VERSION, TRIM_FRAME, TRIM_TOP_DB, load_clip_with_offset, normalize

SR = 16000
WINDOW_SECONDS = 4.0  # the training crop length
MAX_SECONDS = 3600.0  # load_clip cap for whole calls
DEFAULT_RUN = Path("runs/2026-12-03-xlsr-head-v2-v4")  # F21 v2 (v1: runs/2026-12-02-xlsr-head-v1)
CLONED_PERCENT = 99.0  # ~1% of real recordings reach "likely cloned"
UNSURE_PERCENT = 90.0
MIN_SPEECH_FRACTION = 0.5  # a window needs this share of frames within TRIM_TOP_DB of the loudest frame
SILENCE_FLOOR_DB = -60.0  # frames below this (dBFS, after load_clip's peak normalisation) are never speech
REQUIRED_KEYS = ("real_scores", "head_sha256", "preprocess_version", "window_cloned_threshold",
                 "window_unsure_threshold")


class NoSpeechError(ValueError):
    pass


class StaleCalibrationError(RuntimeError):
    pass


@dataclass
class Window:
    start_s: float
    end_s: float
    samples: np.ndarray
    speech: bool = True


@dataclass
class Prediction:
    score: float  # max logit over speech windows, higher = more likely fake
    percent: float  # est. % of real recordings of this length scoring lower (0-100); not P(fake)
    verdict: str
    windows: list[tuple[float, float, float | None]]  # (start_s, end_s, score) in original-file seconds; None = not speech
    offset_s: float = 0.0  # leading silence trimmed before scoring (window times already include it; F23)


def _frame_db(wav: np.ndarray, frame: int = TRIM_FRAME) -> np.ndarray:
    n = len(wav) // frame
    rms = np.sqrt(np.mean(wav[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-20)
    return 20 * np.log10(rms)


def speech_fraction(seg: np.ndarray, ref_db: float, top_db: float = TRIM_TOP_DB) -> float:
    """Share of 20 ms frames in `seg` within `top_db` of the recording's loudest frame (`ref_db`)."""
    db = _frame_db(seg)
    return float(((db >= ref_db - top_db) & (db >= SILENCE_FLOOR_DB)).mean()) if len(db) else 0.0


def split_windows(wav: np.ndarray, sr: int = SR, seconds: float = WINDOW_SECONDS,
                  min_seconds: float = 1.0) -> list[Window]:
    """Non-overlapping full windows; a leftover tail becomes the recording's final `seconds` (overlapping the
    previous window) instead of being tiled: a tiled 1 s tail scores as fake on real voices. Only a recording
    shorter than `seconds` is tiled, as ClipDataset does; one shorter than `min_seconds` gives no windows.
    `speech` is False for windows that are mostly silence or quiet line noise relative to the loudest frame."""
    n = int(seconds * sr)
    if len(wav) < int(min_seconds * sr):
        return []
    db = _frame_db(wav)
    ref_db = float(db.max()) if len(db) else 0.0

    def window(st: int, end: int, seg: np.ndarray) -> Window:
        return Window(st / sr, end / sr, normalize(seg), speech_fraction(wav[st:end], ref_db) >= MIN_SPEECH_FRACTION)

    if len(wav) < n:
        return [window(0, len(wav), np.tile(wav, math.ceil(n / len(wav)))[:n])]
    starts = list(range(0, len(wav) - n + 1, n))
    if starts[-1] + n < len(wav):
        starts.append(len(wav) - n)
    return [window(st, st + n, wav[st:st + n]) for st in starts]


def file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate(real_scores, head_sha256: str) -> dict:
    """Calibration from val real per-window scores, tied to the head file and the preprocessing version."""
    s = np.sort(np.asarray(real_scores, dtype=float))
    return {"head_sha256": head_sha256, "preprocess_version": PREPROCESS_VERSION, "n_real": int(len(s)),
            "window_cloned_threshold": float(np.quantile(s, CLONED_PERCENT / 100)),  # for 1-window colouring
            "window_unsure_threshold": float(np.quantile(s, UNSURE_PERCENT / 100)),
            "real_scores": s.tolist()}


def check_calibration(cal: dict, head_sha256: str) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cal]
    if missing:
        raise StaleCalibrationError(f"calibration.json lacks {missing}: re-run scripts/calibrate.py")
    if cal["head_sha256"] != head_sha256:
        raise StaleCalibrationError("calibration.json was made for another head.pt: re-run scripts/calibrate.py")
    if cal["preprocess_version"] != PREPROCESS_VERSION:
        raise StaleCalibrationError(f"calibration.json is for preprocess_version {cal['preprocess_version']}, "
                                    f"code is {PREPROCESS_VERSION}: re-run scripts/calibrate.py")


def real_percent(score: float, cal: dict, n_windows: int = 1) -> float:
    """Estimated % of real recordings with `n_windows` speech windows whose max window score is below `score`."""
    reals = cal["real_scores"]
    f = float(np.interp(score, reals, np.linspace(0.0, 1.0, len(reals))))
    return 100.0 * f ** max(n_windows, 1)


def verdict(percent: float) -> str:
    if percent >= CLONED_PERCENT:
        return "likely cloned"
    return "unsure" if percent >= UNSURE_PERCENT else "likely real"


class Predictor:
    def __init__(self, detector: torch.nn.Module, calibration: dict, batch_size: int = 8) -> None:
        self.detector, self.cal, self.batch_size = detector.eval(), calibration, batch_size

    @classmethod
    def from_run(cls, run_dir: Path | str = DEFAULT_RUN, device: str | None = None,
                 encoder: torch.nn.Module | None = None) -> Predictor:
        from zigard.models.head import XLSRDetector, load_head, run_encoder_name
        from zigard.models.ssl import DEFAULT_ENCODER, SSLEncoder

        run_dir = Path(run_dir)
        cal_path = run_dir / "calibration.json"
        if not cal_path.exists():
            raise FileNotFoundError(f"{cal_path} missing: run scripts/calibrate.py --run {run_dir} --scores ...")
        cal = json.loads(cal_path.read_text())
        check_calibration(cal, file_sha256(run_dir / "head.pt"))
        name = run_encoder_name(run_dir)
        # a shared encoder is the frozen XLS-R: a run with its own fine-tuned encoder never uses it
        enc = encoder if encoder is not None and name == DEFAULT_ENCODER else SSLEncoder(name, device=device)
        return cls(XLSRDetector(enc, load_head(run_dir)), cal)

    @torch.no_grad()
    def __call__(self, path: Path | str) -> Prediction:
        wav, offset = load_clip_with_offset(path, max_seconds=MAX_SECONDS)
        windows = split_windows(wav)
        speech = [w for w in windows if w.speech]
        if not speech:
            raise NoSpeechError(f"{path}: no window with speech")
        scores: list[float] = []
        for i in range(0, len(speech), self.batch_size):
            batch = torch.from_numpy(np.stack([w.samples for w in speech[i:i + self.batch_size]]))
            scores += self.detector(batch).float().cpu().tolist()
        by_start = {w.start_s: s for w, s in zip(speech, scores)}
        score = max(scores)
        percent = real_percent(score, self.cal, len(scores))
        return Prediction(score, percent, verdict(percent),
                          [(round(w.start_s + offset, 3), round(w.end_s + offset, 3),
                            by_start.get(w.start_s) if w.speech else None) for w in windows], offset)


_cache: dict[str, Predictor] = {}


def predict(path: Path | str, run_dir: Path | str = DEFAULT_RUN) -> Prediction:
    """Score one recording with the model in `run_dir` (loaded once, then reused)."""
    key = str(Path(run_dir).resolve())
    if key not in _cache:
        _cache[key] = Predictor.from_run(run_dir)
    return _cache[key](path)

"""Make clean 16 kHz audio sound like it went through a phone call.

Each preset optionally adds background noise, then round-trips the audio through a
telephone codec with ffmpeg and returns it at 16 kHz, the same length as the input.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FFMPEG = "ffmpeg"
SR = 16000


@dataclass(frozen=True)
class ChannelPreset:
    codec: str | None  # ffmpeg encoder name; None = passthrough
    sample_rate: int  # rate the codec runs at
    bitrate: str | None = None
    snr_db: float | None = None  # white noise added before the codec


PRESETS: dict[str, ChannelPreset] = {
    "clean": ChannelPreset(codec=None, sample_rate=SR),
    "g711_mulaw": ChannelPreset(codec="pcm_mulaw", sample_rate=8000),
    "g711_alaw": ChannelPreset(codec="pcm_alaw", sample_rate=8000),
    "opus_nb": ChannelPreset(codec="libopus", sample_rate=8000, bitrate="12k"),
    "g722": ChannelPreset(codec="g722", sample_rate=SR),
    "g711_mulaw_noisy": ChannelPreset(codec="pcm_mulaw", sample_rate=8000, snr_db=15.0),
}

def presets_fingerprint() -> str:
    """sha256 of the preset definitions, so a cache built under other presets is detectably stale."""
    spec = json.dumps({k: dataclasses.asdict(v) for k, v in sorted(PRESETS.items())}, sort_keys=True)
    return hashlib.sha256(spec.encode()).hexdigest()


# container format and file suffix for each encoder
_CONTAINER = {"pcm_mulaw": ("wav", ".wav"), "pcm_alaw": ("wav", ".wav"), "libopus": ("ogg", ".ogg"), "g722": ("g722", ".g722")}


class ChannelError(RuntimeError):
    """ffmpeg failed while simulating a channel."""


def _add_noise(wav: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(wav**2))
    if power < 1e-12:
        return wav
    noise = rng.standard_normal(len(wav)).astype(np.float32)
    noise *= np.sqrt(power / 10 ** (snr_db / 10))
    return (wav + noise).astype(np.float32)


def _run(cmd: list[str], preset_name: str, stdin: bytes | None = None) -> bytes:
    try:
        proc = subprocess.run(cmd, input=stdin, capture_output=True)
    except OSError as e:
        raise ChannelError(f"preset {preset_name!r}: could not run ffmpeg ({e})") from e
    if proc.returncode != 0:
        raise ChannelError(f"preset {preset_name!r}: ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def _codec_roundtrip(wav: np.ndarray, p: ChannelPreset, name: str) -> np.ndarray:
    fmt, suffix = _CONTAINER[p.codec]
    raw_in = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    with tempfile.TemporaryDirectory() as d:
        enc = Path(d) / f"enc{suffix}"
        cmd = [FFMPEG, "-loglevel", "error", "-y", *raw_in, "-ar", str(p.sample_rate), "-c:a", p.codec]
        if p.bitrate:
            cmd += ["-b:a", p.bitrate]
        _run([*cmd, "-f", fmt, str(enc)], name, stdin=wav.astype(np.float32).tobytes())
        out = _run([FFMPEG, "-loglevel", "error", "-i", str(enc), "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"], name)
    return np.frombuffer(out, dtype=np.float32).copy()


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def apply_channel(wav: np.ndarray, preset: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Pass a 16 kHz float32 clip through `preset`. Raises KeyError for unknown presets."""
    p = PRESETS[preset]
    wav = np.asarray(wav, dtype=np.float32)
    if p.snr_db is not None:
        wav = _add_noise(wav, p.snr_db, rng if rng is not None else np.random.default_rng())
    if p.codec is None:
        return wav.copy()
    out = _codec_roundtrip(wav, p, preset)
    return _fit_length(out, len(wav)).astype(np.float32)


def random_channel(wav: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Apply a uniformly chosen preset; return (audio, preset name)."""
    name = str(rng.choice(sorted(PRESETS)))
    return apply_channel(wav, name, rng=rng), name

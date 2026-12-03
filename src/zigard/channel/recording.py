"""Everyday recording conditions (F22): make clean 16 kHz audio sound like a phone or browser mic recording.

Separate from the phone-call presets in `simulator.PRESETS` on purpose: adding here does not change
`presets_fingerprint()`, so feature caches built under the phone presets stay valid.

Each condition is an ffmpeg filter chain run at 48 kHz (the rate browsers and phones record at), optionally followed by
a lossy encode/decode, returned at 16 kHz with the input's length. Deterministic: the same input gives the same output,
so the conditions can also be cached as training augmentation (F22 step 5).

The filters stand in for what a recorder does to a voice before we ever see it:
- automatic gain control (WebRTC `autoGainControl`, phone voice memos) -> `dynaudnorm`
- noise suppression (WebRTC `noiseSuppression`) -> `afftdn`
- a cheap laptop / phone mic -> high-pass, low-mid cut, presence boost, high roll-off
- the file format -> MP3 (online recorders) or AAC (phone voice memos)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import numpy as np

from zigard.channel.simulator import FFMPEG, SR, ChannelError, _fit_length, _run

RECORD_SR = 48000

AGC = "dynaudnorm=f=150:g=15:p=0.9:m=20"
NOISE_SUPPRESSION = "afftdn=nr=12:nf=-50"
MIC_EQ = ("highpass=f=150,equalizer=f=300:t=q:w=1:g=-3,equalizer=f=3500:t=q:w=1.2:g=5,"
          "lowpass=f=7000")


@dataclass(frozen=True)
class RecordingCondition:
    filters: str | None  # ffmpeg -af chain at 48 kHz; None = none
    codec: str | None = None  # lossy encoder for the saved file; None = keep PCM
    bitrate: str | None = None


RECORDING_CONDITIONS: dict[str, RecordingCondition] = {
    "mp3_48k": RecordingCondition(None, "libmp3lame", "128k"),
    "aac_48k": RecordingCondition(None, "aac", "64k"),
    "agc": RecordingCondition(AGC),
    "noise_suppression": RecordingCondition(NOISE_SUPPRESSION),
    "mic_eq": RecordingCondition(MIC_EQ),
    # a browser recorder with WebRTC defaults (noise suppression + AGC) on a laptop mic, saved as MP3
    "browser_mp3": RecordingCondition(f"{MIC_EQ},{NOISE_SUPPRESSION},{AGC}", "libmp3lame", "128k"),
    # a phone voice memo: phone mic + AGC, saved as AAC
    "phone_memo_aac": RecordingCondition(f"{MIC_EQ},{AGC}", "aac", "64k"),
}

_CONTAINER = {"libmp3lame": ("mp3", "mp3"), "aac": ("adts", "aac")}  # (muxer, demuxer)


def recording_fingerprint() -> str:
    """sha256 of the condition definitions (for caches of augmented features)."""
    spec = json.dumps({k: dataclasses.asdict(v) for k, v in sorted(RECORDING_CONDITIONS.items())}, sort_keys=True)
    return hashlib.sha256(("recording:" + spec).encode()).hexdigest()


def apply_recording(wav: np.ndarray, name: str) -> np.ndarray:
    """Pass a 16 kHz float32 clip through recording condition `name`. Raises KeyError for unknown names."""
    c = RECORDING_CONDITIONS[name]
    wav = np.asarray(wav, dtype=np.float32)
    raw_in = [FFMPEG, "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    chain = ["-af", f"aresample={RECORD_SR},{c.filters}" if c.filters else f"aresample={RECORD_SR}"]
    if c.codec is None:
        out = _run([*raw_in, *chain, "-ar", str(SR), "-f", "f32le", "pipe:1"], name, stdin=wav.tobytes())
    else:
        enc = [*raw_in, *chain, "-ar", str(RECORD_SR), "-c:a", c.codec, "-b:a", c.bitrate,
               "-bitexact", "-f", _CONTAINER[c.codec][0], "pipe:1"]
        coded = _run(enc, name, stdin=wav.tobytes())
        out = _run([FFMPEG, "-loglevel", "error", "-f", _CONTAINER[c.codec][1], "-i", "pipe:0", "-ac", "1",
                    "-ar", str(SR), "-f", "f32le", "pipe:1"], name, stdin=coded)
    x = np.frombuffer(out, dtype=np.float32).copy()
    if not len(x):
        raise ChannelError(f"recording condition {name!r}: ffmpeg returned no audio")
    return _fit_length(x, len(wav)).astype(np.float32)

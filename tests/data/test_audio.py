import subprocess

import numpy as np
import pytest
import soundfile as sf

from zigard.data import audio
from zigard.data.audio import ClipTooShortError, load_clip, quantize_16bit


def _sine(seconds, sr, freq=440.0, channels=1, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def test_stereo_48k_becomes_mono_16k(tmp_path):
    p = tmp_path / "s.wav"
    sf.write(p, _sine(2, 48000, channels=2), 48000)
    out = load_clip(p)
    assert out.ndim == 1
    assert len(out) == 32000
    assert out.dtype == np.float32


def test_truncates_to_max_seconds(tmp_path):
    p = tmp_path / "long.wav"
    sf.write(p, _sine(15, 16000), 16000)
    assert len(load_clip(p)) == 160000


def test_rejects_short_clip(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, _sine(0.5, 16000), 16000)
    with pytest.raises(ClipTooShortError):
        load_clip(p)


def test_peak_normalised(tmp_path):
    p = tmp_path / "n.wav"
    sf.write(p, _sine(2, 16000, amp=0.1), 16000)
    assert np.isclose(np.abs(load_clip(p)).max(), 0.95, atol=1e-3)


def test_silent_clip_no_nan(tmp_path):
    p = tmp_path / "z.wav"
    sf.write(p, np.zeros(32000, dtype=np.float32), 16000)
    out = load_clip(p)
    assert not np.isnan(out).any()
    assert out.max() == 0


def test_mp3_loads(tmp_path):
    wav = tmp_path / "a.wav"
    mp3 = tmp_path / "a.mp3"
    sf.write(wav, _sine(2, 44100, channels=2), 44100)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), str(mp3)], check=True)
    out = load_clip(mp3)
    assert out.ndim == 1
    assert abs(len(out) - 32000) <= 320


def _band_db(x, lo, hi, sr=16000):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return 10 * np.log10(spec[(f >= lo) & (f < hi)].mean() + 1e-20)


@pytest.mark.parametrize("native_sr", [16000, 22050, 24000])
def test_same_band_limit_for_every_sample_rate(tmp_path, native_sr):
    # real (16k) and fake (22.05k/24k) clips must not differ near the 8 kHz band edge
    rng = np.random.default_rng(0)
    p = tmp_path / f"noise{native_sr}.wav"
    sf.write(p, (0.3 * rng.standard_normal(3 * native_sr)).astype(np.float32), native_sr)
    out = load_clip(p)
    assert _band_db(out, 1000, 6000) - _band_db(out, 7300, 8000) >= 30


def test_trims_leading_and_trailing_silence(tmp_path):
    p = tmp_path / "padded.wav"
    body = _sine(2, 16000)
    sf.write(p, np.concatenate([np.zeros(16000, np.float32), body, np.zeros(16000, np.float32)]), 16000)
    out = load_clip(p)
    assert abs(len(out) - 32000) <= 2 * 320  # within two 20 ms frames


def test_trim_uses_room_noise_floor_too(tmp_path):
    # crowd-recorded audio has a noise floor, not digital zeros; it is trimmed the same way
    rng = np.random.default_rng(1)
    floor = (0.001 * rng.standard_normal(16000)).astype(np.float32)
    p = tmp_path / "room.wav"
    sf.write(p, np.concatenate([floor, _sine(2, 16000), floor]), 16000)
    assert abs(len(load_clip(p)) - 32000) <= 2 * 320


def test_too_short_after_trim(tmp_path):
    p = tmp_path / "mostly_silence.wav"
    sf.write(p, np.concatenate([np.zeros(32000, np.float32), _sine(0.5, 16000)]), 16000)
    with pytest.raises(ClipTooShortError):
        load_clip(p)


def test_quantize_leaves_pcm16_unchanged():
    k = np.arange(-32768, 32768, 7, dtype=np.int32)
    x = (k / 32768).astype(np.float32)
    assert np.array_equal(quantize_16bit(x), x)


def test_quantize_clips_to_int16_range():
    assert quantize_16bit(np.array([1.0, -1.5], np.float32)).tolist() == [32767 / 32768, -1.0]


def test_load_clip_same_for_24bit_and_its_16bit_version(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(32000) / 16000
    speech = 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))
    k = np.round(speech * 32768).astype(np.int32)
    d = rng.integers(-127, 128, len(k))  # sub-half-LSB offsets in 24-bit units (1 LSB16 = 256)
    p16, p24 = tmp_path / "a16.wav", tmp_path / "a24.wav"
    sf.write(p16, k.astype(np.int16), 16000, subtype="PCM_16")
    sf.write(p24, ((k * 256 + d) * 256).astype(np.int32), 16000, subtype="PCM_24")
    assert sf.info(p24).subtype == "PCM_24"
    assert not np.array_equal(sf.read(p24, dtype="float32")[0], sf.read(p16, dtype="float32")[0])
    assert np.array_equal(load_clip(p24), load_clip(p16))


def test_preprocess_version_is_2():
    assert audio.PREPROCESS_VERSION == 2


def test_load_clip_with_offset_reports_trimmed_lead_and_matches_load_clip(tmp_path):
    from zigard.data.audio import TRIM_FRAME, load_clip, load_clip_with_offset

    rng = np.random.default_rng(0)
    wav = np.concatenate([rng.uniform(-1e-4, 1e-4, 24000), rng.uniform(-0.5, 0.5, 48000)]).astype(np.float32)
    path = tmp_path / "lead.wav"
    sf.write(path, wav, 16000, subtype="PCM_16")
    clip, lead = load_clip_with_offset(path)
    assert abs(lead - 1.5) <= TRIM_FRAME / 16000  # 1.5 s of near-silence trimmed off the front
    assert np.array_equal(clip, load_clip(path))  # same preprocessing: caches and calibration stay valid
    _, lead0 = load_clip_with_offset(_write(tmp_path, wav[24000:]))  # nothing to trim
    assert lead0 == 0.0


def _write(tmp_path, wav):
    p = tmp_path / "loud.wav"
    sf.write(p, wav, 16000, subtype="PCM_16")
    return p


def test_empty_file_is_reported_as_too_short(tmp_path):
    sf.write(tmp_path / "empty.wav", np.zeros(0, np.float32), 24000)  # not 16 kHz: resampling an empty clip crashed (F45)
    with pytest.raises(ClipTooShortError):
        load_clip(tmp_path / "empty.wav")

import numpy as np
import pytest

from zigard.channel import simulator
from zigard.channel.simulator import PRESETS, ChannelError, apply_channel, random_channel

SR = 16000
ALL = ["clean", "g711_mulaw", "g711_alaw", "opus_nb", "g722", "g711_mulaw_noisy"]


def _sine(freq, seconds=2.0, amp=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _band_energy_db(x, freq, width=200):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    band = (f > freq - width) & (f < freq + width)
    return 10 * np.log10(spec[band].sum() + 1e-12)


def test_all_presets_exist():
    assert set(PRESETS) == set(ALL)


def test_clean_is_identity():
    w = _sine(440)
    assert np.allclose(apply_channel(w, "clean"), w)


@pytest.mark.parametrize("preset", ALL)
def test_length_preserved(preset):
    w = _sine(440)
    out = apply_channel(w, preset, rng=np.random.default_rng(0))
    assert out.dtype == np.float32
    assert abs(len(out) - len(w)) <= 0.01 * len(w)


def test_narrowband_removes_high_freq():
    w = _sine(6000)
    out = apply_channel(w, "g711_mulaw")
    assert _band_energy_db(w, 6000) - _band_energy_db(out, 6000) >= 20


def test_noisy_is_seeded():
    w = _sine(440)
    a = apply_channel(w, "g711_mulaw_noisy", rng=np.random.default_rng(1))
    b = apply_channel(w, "g711_mulaw_noisy", rng=np.random.default_rng(1))
    c = apply_channel(w, "g711_mulaw_noisy", rng=np.random.default_rng(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        apply_channel(_sine(440), "amr")


def test_ffmpeg_failure_raises_channel_error(monkeypatch):
    monkeypatch.setattr(simulator, "FFMPEG", "/nonexistent/ffmpeg")
    with pytest.raises(ChannelError, match="g711_alaw"):
        apply_channel(_sine(440), "g711_alaw")


def test_random_channel_returns_known_preset():
    out, name = random_channel(_sine(440), np.random.default_rng(3))
    assert name in PRESETS
    assert out.dtype == np.float32


def test_presets_fingerprint_changes_with_presets(monkeypatch):
    import dataclasses
    before = simulator.presets_fingerprint()
    monkeypatch.setitem(simulator.PRESETS, "clean", dataclasses.replace(simulator.PRESETS["clean"], snr_db=10.0))
    assert simulator.presets_fingerprint() != before

import json

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from zigard.data import audio
from zigard.data.audio import TARGET_PEAK, normalize
from zigard.models.head import LayerWeightedHead, XLSRDetector
from zigard.models.ssl import SSLEncoder
from zigard.predict import (NoSpeechError, Predictor, StaleCalibrationError, calibrate, check_calibration,
                            real_percent, speech_fraction, split_windows, verdict)

SR = 16000


def _noise(seconds, seed=0, amp=0.3):
    return np.random.default_rng(seed).uniform(-amp, amp, int(seconds * SR)).astype(np.float32)


def test_split_windows_last_window_is_final_4s_not_tiled():
    wav = _noise(9.5)
    w = split_windows(wav)
    assert [(x.start_s, x.end_s) for x in w] == [(0.0, 4.0), (4.0, 8.0), (5.5, 9.5)]
    assert all(len(x.samples) == 4 * SR for x in w)
    assert np.allclose(w[2].samples, normalize(wav[int(5.5 * SR):]))  # real audio, no repetition
    assert all(np.isclose(np.abs(x.samples).max(), TARGET_PEAK) for x in w)
    assert [(x.start_s, x.end_s) for x in split_windows(wav[: 8 * SR])] == [(0.0, 4.0), (4.0, 8.0)]


def test_split_windows_tiles_only_recordings_under_4s():
    wav = _noise(1.5)
    (w,) = split_windows(wav)
    assert (w.start_s, w.end_s) == (0.0, 1.5) and len(w.samples) == 4 * SR
    assert np.allclose(w.samples[len(wav):2 * len(wav)], w.samples[:len(wav)])  # tiled like ClipDataset
    assert split_windows(wav[: SR // 2]) == []


def test_split_windows_marks_quiet_windows_as_not_speech():
    wav = np.concatenate([_noise(4.0), _noise(4.0, amp=1e-4), _noise(4.0)])  # loud, near-silent hold, loud
    w = split_windows(wav)
    assert [x.speech for x in w] == [True, False, True]
    assert speech_fraction(_noise(4.0, amp=1e-4), ref_db=20 * np.log10(0.3)) < 0.5


def test_calibrate_stores_sorted_reals_and_identity():
    cal = calibrate(np.arange(1000, dtype=float)[::-1], head_sha256="abc")
    assert cal["real_scores"] == sorted(cal["real_scores"]) and cal["n_real"] == 1000
    assert cal["window_cloned_threshold"] == pytest.approx(np.quantile(np.arange(1000), 0.99))
    assert cal["window_unsure_threshold"] == pytest.approx(np.quantile(np.arange(1000), 0.90))
    assert cal["head_sha256"] == "abc" and cal["preprocess_version"] == audio.PREPROCESS_VERSION


def test_percent_accounts_for_number_of_windows():
    cal = calibrate(np.arange(1001, dtype=float), head_sha256="x")
    assert real_percent(500.0, cal, n_windows=1) == pytest.approx(50.0, abs=0.1)
    assert real_percent(500.0, cal, n_windows=2) == pytest.approx(25.0, abs=0.1)  # max of 2 reals
    assert real_percent(-5.0, cal, 1) == 0.0 and real_percent(5000.0, cal, 15) == 100.0
    # the 1-window "likely cloned" score is only "unsure" for a 15-window call
    s = cal["window_cloned_threshold"]
    assert verdict(real_percent(s, cal, 1)) == "likely cloned"
    assert verdict(real_percent(s, cal, 15)) != "likely cloned"


def test_verdict_bands():
    assert verdict(99.0) == "likely cloned"
    assert verdict(95.0) == "unsure" and verdict(90.0) == "unsure"
    assert verdict(89.9) == "likely real"


def test_check_calibration_rejects_stale_or_incomplete():
    good = calibrate(np.arange(10, dtype=float), head_sha256="abc")
    check_calibration(good, head_sha256="abc")
    with pytest.raises(StaleCalibrationError, match="head"):
        check_calibration(good, head_sha256="other")
    with pytest.raises(StaleCalibrationError, match="preprocess"):
        check_calibration({**good, "preprocess_version": -1}, head_sha256="abc")
    with pytest.raises(StaleCalibrationError, match="real_scores"):
        check_calibration({k: v for k, v in good.items() if k != "real_scores"}, head_sha256="abc")


def _tiny_detector():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    enc = SSLEncoder(model=Wav2Vec2Model(cfg), device="cpu")
    return XLSRDetector(enc, LayerWeightedHead(n_layers=3, feat_dim=64, hidden=8).eval()).eval()


def test_predictor_takes_max_over_speech_windows_only(tmp_path):
    path = tmp_path / "call.wav"
    wav = np.concatenate([_noise(4.0, 1, 0.5), _noise(4.0, 2, 1e-4), _noise(2.0, 3, 0.5)])
    sf.write(path, wav, SR, subtype="PCM_16")
    cal = calibrate(np.linspace(-1e3, 1e3, 11), head_sha256="x")
    p = Predictor(_tiny_detector(), cal)(path)
    assert [w[:2] for w in p.windows] == [(0.0, 4.0), (4.0, 8.0), (6.0, 10.0)]
    assert p.windows[1][2] is None  # the quiet window is not scored
    scored = [s for _, _, s in p.windows if s is not None]
    assert len(scored) == 2 and p.score == max(scored)
    assert p.percent == pytest.approx(real_percent(p.score, cal, n_windows=2))
    assert p.verdict == verdict(p.percent)


def test_predictor_rejects_file_without_speech(tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(5 * SR, dtype=np.float32), SR, subtype="PCM_16")
    with pytest.raises((NoSpeechError, audio.ClipTooShortError)):
        Predictor(_tiny_detector(), calibrate(np.arange(10.0), head_sha256="x"))(path)


def test_from_run_refuses_stale_calibration(tmp_path):
    head = LayerWeightedHead(n_layers=3, feat_dim=8, hidden=4)
    torch.save(head.state_dict(), tmp_path / "head.pt")
    (tmp_path / "config.json").write_text(json.dumps({"hidden": 4}))
    (tmp_path / "calibration.json").write_text(json.dumps(calibrate(np.arange(10.0), head_sha256="old")))
    with pytest.raises(StaleCalibrationError):
        Predictor.from_run(tmp_path, encoder=object())


def test_predictor_reports_window_times_in_original_file_seconds(tmp_path):
    path = tmp_path / "ring-then-voice.wav"
    wav = np.concatenate([_noise(2.0, 4, 1e-4), _noise(6.0, 5, 0.5)])  # 2 s near-silence, then 6 s of "voice"
    sf.write(path, wav, SR, subtype="PCM_16")
    p = Predictor(_tiny_detector(), calibrate(np.linspace(-1e3, 1e3, 11), head_sha256="x"))(path)
    frame = audio.TRIM_FRAME / SR
    assert p.offset_s == pytest.approx(2.0, abs=frame)
    starts = [w[0] for w in p.windows]
    assert starts[0] == pytest.approx(2.0, abs=frame)  # was 0.0 (trimmed-audio time) before F23
    assert p.windows[-1][1] == pytest.approx(8.0, abs=frame)  # the last window ends at the file's end

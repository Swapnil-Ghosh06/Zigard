import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from zigard.data.audio import TARGET_PEAK, normalize
from zigard.models.head import LayerWeightedHead, XLSRDetector
from zigard.models.ssl import SSLEncoder
from zigard.predict import Predictor, calibrate, real_percent, split_windows, verdict

SR = 16000


def test_split_windows_last_window_is_final_4s_not_tiled():
    wav = np.random.default_rng(0).uniform(-0.3, 0.3, int(9.5 * SR)).astype(np.float32)
    w = split_windows(wav)
    assert [(x.start_s, x.end_s) for x in w] == [(0.0, 4.0), (4.0, 8.0), (5.5, 9.5)]
    assert all(len(x.samples) == 4 * SR for x in w)
    assert np.allclose(w[2].samples, normalize(wav[int(5.5 * SR):]))  # real audio, no repetition
    assert all(np.isclose(np.abs(x.samples).max(), TARGET_PEAK) for x in w)
    assert [(x.start_s, x.end_s) for x in split_windows(wav[: 8 * SR])] == [(0.0, 4.0), (4.0, 8.0)]


def test_split_windows_tiles_only_recordings_under_4s():
    wav = np.random.default_rng(0).uniform(-0.3, 0.3, int(1.5 * SR)).astype(np.float32)
    (w,) = split_windows(wav)
    assert (w.start_s, w.end_s) == (0.0, 1.5) and len(w.samples) == 4 * SR
    assert np.allclose(w.samples[len(wav):2 * len(wav)], w.samples[:len(wav)])  # tiled like ClipDataset
    assert split_windows(wav[: SR // 2]) == []


def test_calibrate_uses_real_quantiles():
    cal = calibrate(np.arange(1000, dtype=float))
    assert cal["cloned_threshold"] == pytest.approx(np.quantile(np.arange(1000), 0.99))
    assert cal["unsure_threshold"] == pytest.approx(np.quantile(np.arange(1000), 0.90))
    assert cal["n_real"] == 1000 and len(cal["real_percentiles"]) == 101


def test_percent_is_share_of_reals_below():
    cal = calibrate(np.arange(1001, dtype=float))
    assert real_percent(500.0, cal) == pytest.approx(50.0)
    assert real_percent(-5.0, cal) == 0.0 and real_percent(5000.0, cal) == 100.0


def test_verdict_bands():
    cal = {"cloned_threshold": 2.0, "unsure_threshold": 0.0}
    assert verdict(2.0, cal) == "likely cloned"
    assert verdict(1.0, cal) == "unsure"
    assert verdict(0.0, cal) == "unsure"
    assert verdict(-1.0, cal) == "likely real"


def _tiny_detector():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    enc = SSLEncoder(model=Wav2Vec2Model(cfg), device="cpu")
    return XLSRDetector(enc, LayerWeightedHead(n_layers=3, feat_dim=64, hidden=8).eval()).eval()


def test_predictor_scores_every_window_and_takes_max(tmp_path):
    rng = np.random.default_rng(1)
    path = tmp_path / "call.wav"
    sf.write(path, rng.uniform(-0.5, 0.5, int(10 * SR)).astype(np.float32), SR, subtype="PCM_16")
    det = _tiny_detector()
    cal = {**calibrate(np.linspace(-1e3, 1e3, 11)), "cloned_threshold": 1e9, "unsure_threshold": -1e9}
    p = Predictor(det, cal)(path)
    assert [w[:2] for w in p.windows] == [(0.0, 4.0), (4.0, 8.0), (6.0, 10.0)]
    assert p.score == max(s for _, _, s in p.windows)
    assert p.percent == pytest.approx(real_percent(p.score, cal))
    assert p.verdict == "unsure"

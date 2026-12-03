import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from zigard.features.cache import FeatureStore, StaleCacheError
from zigard.models.ssl import SSLEncoder


def _tiny_encoder():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    return SSLEncoder(model=Wav2Vec2Model(cfg), device="cpu")


def test_encode_shape():
    enc = _tiny_encoder()
    out = enc.encode(torch.randn(3, 16000))
    assert out.shape == (3, 3, 64)  # (B, n_layers + 1, 2 * hidden)


def test_encode_deterministic():
    enc = _tiny_encoder()
    x = torch.randn(2, 16000)
    assert torch.equal(enc.encode(x), enc.encode(x))


def _store(tmp_path, manifest_text="a,b\n1,2\n"):
    m = tmp_path / "m.csv"
    m.write_text(manifest_text)
    return FeatureStore.open(tmp_path / "feats", encoder="tiny", manifest_path=m, clip_seconds=4.0)


def test_store_roundtrip(tmp_path):
    store = _store(tmp_path)
    feats = np.random.default_rng(0).standard_normal((5, 3, 8)).astype(np.float32)
    idx = np.array([4, 2, 0, 1, 3])
    store.write("train", "clean", feats, idx)
    got, got_idx = store.read("train", "clean")
    assert got.dtype == np.float16
    assert np.array_equal(got_idx, idx)
    assert np.allclose(got, feats, atol=1e-2)


def test_store_has(tmp_path):
    store = _store(tmp_path)
    assert not store.has("val", "g722")
    store.write("val", "g722", np.zeros((1, 3, 8), np.float32), np.array([0]))
    assert store.has("val", "g722")


def test_store_rejects_stale_manifest(tmp_path):
    _store(tmp_path, "a,b\n1,2\n")
    with pytest.raises(StaleCacheError):
        _store(tmp_path, "a,b\n1,3\n")


def test_store_rejects_other_encoder(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("x\n")
    FeatureStore.open(tmp_path / "feats", encoder="tiny", manifest_path=m, clip_seconds=4.0)
    with pytest.raises(StaleCacheError):
        FeatureStore.open(tmp_path / "feats", encoder="other", manifest_path=m, clip_seconds=4.0)


def test_store_rejects_other_preprocess_version(tmp_path, monkeypatch):
    from zigard.data import audio
    _store(tmp_path)
    monkeypatch.setattr(audio, "PREPROCESS_VERSION", audio.PREPROCESS_VERSION + 1)
    with pytest.raises(StaleCacheError):
        _store(tmp_path)


def test_open_old_for_reuse_accepts_its_own_manifest(tmp_path):
    _store(tmp_path, "a,b\n1,2\n")
    old = FeatureStore.open_old(tmp_path / "feats", encoder="tiny", manifest_path=tmp_path / "m.csv", clip_seconds=4.0)
    assert old.root == tmp_path / "feats"


def test_open_old_for_reuse_rejects_other_manifest(tmp_path):
    _store(tmp_path, "a,b\n1,2\n")
    other = tmp_path / "other.csv"
    other.write_text("a,b\n9,9\n")
    with pytest.raises(StaleCacheError):
        FeatureStore.open_old(tmp_path / "feats", encoder="tiny", manifest_path=other, clip_seconds=4.0)


def test_open_old_for_reuse_rejects_other_encoder(tmp_path):
    _store(tmp_path)
    with pytest.raises(StaleCacheError):
        FeatureStore.open_old(tmp_path / "feats", encoder="other", manifest_path=tmp_path / "m.csv", clip_seconds=4.0)

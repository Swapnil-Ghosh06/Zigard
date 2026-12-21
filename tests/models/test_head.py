import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from zigard.models.head import EnsembleHead, LayerWeightedHead, OCHead, XLSRDetector, load_head
from zigard.models.ssl import SSLEncoder


def test_head_output_shape():
    head = LayerWeightedHead(n_layers=3, feat_dim=8, hidden=4)
    assert head(torch.randn(5, 3, 8)).shape == (5,)


def test_layer_weights_sum_to_one():
    head = LayerWeightedHead(n_layers=7, feat_dim=8)
    w = head.layer_weights()
    assert w.shape == (7,)
    assert torch.isclose(w.sum(), torch.tensor(1.0))


def test_detector_matches_cached_head():
    torch.manual_seed(0)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    enc = SSLEncoder(model=Wav2Vec2Model(cfg), device="cpu")
    head = LayerWeightedHead(n_layers=3, feat_dim=64, hidden=8).eval()
    wav = torch.randn(2, 16000)
    cached = head(enc.encode(wav).half().float())  # the cache stores float16
    live = XLSRDetector(enc, head).eval()(wav)
    assert torch.allclose(live, cached, atol=1e-5)


def test_head_keeps_per_layer_offsets():
    # a constant shift of one layer's features must stay visible to the head (LayerNorm would erase it)
    head = LayerWeightedHead(n_layers=2, feat_dim=4, hidden=4).eval()
    head.set_normalization(torch.zeros(2, 4), torch.ones(2, 4))
    x = torch.zeros(1, 2, 4)
    shifted = x.clone()
    shifted[:, 1] += 1.0
    assert not torch.allclose(head.normalized(x), head.normalized(shifted))


def test_load_head_roundtrip(tmp_path):
    from zigard.models.head import load_head
    torch.manual_seed(0)
    head = LayerWeightedHead(n_layers=3, feat_dim=4, hidden=8)
    head.set_normalization(torch.randn(3, 4), torch.rand(3, 4) + 0.5)
    torch.save(head.state_dict(), tmp_path / "head.pt")
    (tmp_path / "config.json").write_text('{"hidden": 8, "dropout": 0.2}')
    x = torch.randn(2, 3, 4)
    loaded = load_head(tmp_path)
    assert not loaded.training
    assert torch.allclose(loaded(x), head.eval()(x))


def test_load_head_from_v0_style_config(tmp_path):
    import json
    from zigard.models.head import load_head
    head = LayerWeightedHead(n_layers=25, feat_dim=2048)  # v0: default hidden 256, dropout 0.2
    torch.save(head.state_dict(), tmp_path / "head.pt")
    v0 = {"model": "xlsr-head", "encoder": "facebook/wav2vec2-xls-r-300m", "manifest": "data/manifests/hindi_v1.csv",
          "epochs": 30, "lr": 0.001, "weight_decay": 0.01, "batch_size": 64, "patience": 5, "hidden": 256,
          "dropout": 0.2, "seed": 0, "presets": ["clean"], "val_presets": ["clean"]}
    (tmp_path / "config.json").write_text(json.dumps(v0))
    assert load_head(tmp_path).layer_weights().shape == (25,)


def test_ensemble_head_averages_zscores_and_reloads(tmp_path):
    import json
    torch.manual_seed(0)
    heads = [OCHead(n_layers=3, feat_dim=8, hidden=4).eval() for _ in range(3)]
    ens = EnsembleHead(heads, torch.tensor([0.1, -0.2, 0.3]), torch.tensor([1.0, 2.0, 0.5])).eval()
    x = torch.randn(5, 3, 8)
    want = sum((h(x) - m) / s for h, m, s in zip(heads, [0.1, -0.2, 0.3], [1.0, 2.0, 0.5])) / 3
    assert torch.allclose(ens(x), want, atol=1e-6)
    torch.save(ens.state_dict(), tmp_path / "head.pt")
    (tmp_path / "config.json").write_text(json.dumps({"hidden": 4, "loss": "ocsoftmax", "ensemble": 3}))
    assert torch.allclose(load_head(tmp_path)(x), ens(x), atol=1e-6)


def test_run_encoder_name_prefers_the_runs_own_encoder(tmp_path):
    import json

    from zigard.models.head import run_encoder_name
    from zigard.models.ssl import DEFAULT_ENCODER

    (tmp_path / "config.json").write_text(json.dumps({"encoder": DEFAULT_ENCODER}))
    assert run_encoder_name(tmp_path) == DEFAULT_ENCODER  # frozen-encoder runs (v1, v2, v2c, v2c1)
    (tmp_path / "config.json").write_text(json.dumps({"ensemble": 3}))
    assert run_encoder_name(tmp_path) == DEFAULT_ENCODER  # no encoder key
    (tmp_path / "config.json").write_text(json.dumps({"model": "xlsr-head", "encoder": "facebook/wav2vec2-xls-r-1b"}))
    assert run_encoder_name(tmp_path) == "facebook/wav2vec2-xls-r-1b"  # F40: a frozen head on another encoder
    (tmp_path / "config.json").write_text(json.dumps({"model": "xlsr-ft", "encoder": "encoder"}))
    with pytest.raises(FileNotFoundError):  # fine-tuned head without its encoder: never the frozen one
        run_encoder_name(tmp_path)
    (tmp_path / "encoder").mkdir()
    assert run_encoder_name(tmp_path) == str(tmp_path / "encoder")  # F36 fine-tuned run

import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from zigard.models.head import LayerWeightedHead, XLSRDetector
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

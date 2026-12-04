import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification

from zigard.models.hf_classifier import HFClassifierDetector, fake_real_indices


def _tiny(id2label):
    cfg = Wav2Vec2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                         conv_dim=(8, 8), conv_stride=(5, 4), conv_kernel=(10, 4), num_labels=2,
                         id2label=id2label, label2id={v: k for k, v in id2label.items()},
                         num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2)
    return Wav2Vec2ForSequenceClassification(cfg).eval()


@pytest.mark.parametrize("id2label,expected", [({0: "real", 1: "fake"}, (1, 0)), ({0: "fake", 1: "real"}, (0, 1)),
                                               ({"0": "bonafide", "1": "spoof"}, (1, 0))])
def test_label_mapping(id2label, expected):
    assert fake_real_indices(id2label) == expected


def test_unknown_labels_raise():
    with pytest.raises(ValueError):
        fake_real_indices({0: "cat", 1: "dog"})


def test_fake_logit_follows_label_order():
    torch.manual_seed(0)
    x = torch.randn(3, 16000)
    for id2label in ({0: "real", 1: "fake"}, {0: "fake", 1: "real"}):
        det = HFClassifierDetector("unused", model=_tiny(id2label), normalize=True)
        with torch.no_grad():
            xn = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)
            logits = det.net(xn).logits
            fake, real = fake_real_indices(id2label)
            assert det(x).shape == (3,)
            assert torch.allclose(det(x), logits[:, fake] - logits[:, real])


def test_normalize_makes_score_gain_invariant():
    det = HFClassifierDetector("unused", model=_tiny({0: "real", 1: "fake"}), normalize=True)
    x = torch.randn(2, 16000)
    with torch.no_grad():
        assert torch.allclose(det(x), det(0.1 * x), atol=1e-4)

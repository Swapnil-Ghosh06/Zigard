from pathlib import Path

import pytest
import torch

from zigard.models.aasist import AASISTDetector, WEIGHTS_PATH
from zigard.models.base import Detector, detector_score_fn

has_weights = pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="run scripts/download_weights.py aasist")


def test_output_shape():
    model = AASISTDetector(None).eval()
    assert model(torch.randn(2, 64000)).shape == (2,)


def test_score_fn_hides_labels():
    class Stub(Detector):
        def __init__(self):
            super().__init__()
            self.seen = []

        def forward(self, wav):
            self.seen.append(wav)
            return torch.zeros(len(wav))

    stub = Stub()
    batch = {"wav": torch.randn(3, 1600), "label": torch.tensor([1, 0, 1]), "preset": ["clean"] * 3, "idx": torch.arange(3)}
    scores = detector_score_fn(stub, "cpu")(batch)
    assert scores.shape == (3,)
    assert len(stub.seen) == 1 and stub.seen[0].shape == (3, 1600)


def test_fake_logit_is_class0_minus_class1():
    model = AASISTDetector(None).eval()
    x = torch.randn(2, 64000)
    with torch.no_grad():
        _, out = model.net(x)
        assert torch.allclose(model(x), out[:, 0] - out[:, 1])


@has_weights
def test_published_weights_load_strict():
    AASISTDetector(WEIGHTS_PATH)  # raises on missing/unexpected keys

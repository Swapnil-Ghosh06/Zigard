import torch

from zigard.models.lcnn import LCNN, lfcc_extractor, with_deltas


def test_lfcc_lcnn_shapes_and_learns():
    wav = torch.randn(4, 64000) * 0.1
    feats = with_deltas(lfcc_extractor()(wav))
    assert feats.shape == (4, 60, 401)
    torch.manual_seed(0)
    net = LCNN(dropout=0.0)
    assert net(feats).shape == (4,)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    first = None
    for _ in range(20):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(feats), y)
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first * 0.5

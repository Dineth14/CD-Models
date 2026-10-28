"""EGRCNN adapter: CPU build / forward / backward / loss components (skipped without the pinned clone)."""
import numpy as np
import pytest
import torch

from cdbench.adapters.edge import egrcnn as eg

pytestmark = pytest.mark.skipif(not (eg.source_dir() / "model" / "UNet_mtask.py").exists(),
                                reason="EGRCNN clone (third_party/src_edge/EGRCNN) not present")

CFG = {"training": {"input_size": [64, 64]}}


@pytest.fixture(scope="module")
def built():
    ad = eg.EGRCNNAdapter({})
    return ad, ad.build_model(CFG)


def _run(built, bs=2):
    ad, m = built
    m.train()
    torch.manual_seed(0)
    x1, x2 = torch.rand(bs, 3, 64, 64), torch.rand(bs, 3, 64, 64)
    y = torch.zeros(bs, 1, 64, 64); y[:, :, 16:40, 20:44] = 1
    from cdbench.data.edge import EdgeSpec, make_edge_target
    spec = EdgeSpec.from_cfg(eg.NATIVE_EDGE_TARGETS)
    edge = torch.from_numpy(np.stack([make_edge_target(a.astype(np.uint8), spec) for a in y[:, 0].numpy()])[:, None].astype(np.float32))
    return x1, x2, y, edge, ad.forward(m, x1, x2)


def test_forward_shapes_and_final_logits(built):
    ad, _ = built
    x1, x2, y, edge, out = _run(built)
    assert len(out) == 7 and all(tuple(o.shape) == (2, 2, 64, 64) for o in out)
    lg = ad.get_prediction_logits(out)
    assert tuple(lg.shape) == (2, 1, 64, 64) and torch.isfinite(lg).all()
    # final prediction is d2_out, never an edge map
    assert ad.final_prediction(out) is out[4]
    assert torch.allclose(lg, out[4][:, 1:2] - out[4][:, 0:1])
    el = ad.get_edge_logits(out)
    assert tuple(el.shape) == (2, 1, 64, 64) and not torch.equal(el, lg)


def test_loss_components_finite_and_backward(built):
    ad, m = built
    x1, x2, y, edge, out = _run(built)
    assert ad.needs_edge_target and edge.sum() > 0
    loss = ad.compute_loss(out, y, CFG, edge=edge)
    for k in ("total", "seg", "edge", "edge_mse_d2", "edge_mse_d3", "seg_d2", "seg_d3", "seg_d4", "seg_d5", "seg_d6"):
        assert k in loss and torch.isfinite(loss[k]), k
    assert torch.allclose(loss["total"], loss["seg"] + loss["edge"], rtol=1e-5)
    assert torch.allclose(loss["edge"], 10 * (loss["edge_mse_d2"] + loss["edge_mse_d3"]), rtol=1e-5)
    m.zero_grad(); loss["total"].backward()
    assert sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0) > 0
    # edge heads receive gradient (edge supervision is live)
    assert m.Conv_1x1_2_edge.weight.grad.abs().sum() > 0 and m.Conv_1x1_3_edge.weight.grad.abs().sum() > 0


def test_edge_fusion_is_in_the_inference_path(built):
    """The final 1x1 conv consumes [edge channels | features]; shifting its first two input channels must change the
    official prediction (structural check, independent of random initial weights)."""
    ad, m = built
    m.eval()
    torch.manual_seed(1)
    x1, x2 = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    seen = {}

    def grab(mod, inp):
        seen["in"] = inp[0].detach().clone()

    def shift(mod, inp):
        x = inp[0].clone()
        x[:, :2] += 1.0
        return (x,)

    h = m.Conv_1x1_2.register_forward_pre_hook(grab)
    with torch.no_grad():
        a = ad.get_prediction_logits(ad.forward(m, x1, x2))
    h.remove()
    assert seen["in"].shape[1] == 18                      # 2 edge channels + 16 feature channels
    h = m.Conv_1x1_2.register_forward_pre_hook(shift)
    with torch.no_grad():
        b = ad.get_prediction_logits(ad.forward(m, x1, x2))
    h.remove()
    assert (a - b).abs().max() > 1e-4


def test_fallback_edge_matches_explicit_edge(built):
    ad, _ = built
    x1, x2, y, edge, out = _run(built)
    a = ad.compute_loss(out, y, CFG, edge=edge)["total"]
    b = ad.compute_loss(out, y, CFG)["total"]
    assert torch.allclose(a, b)


def test_patch_size_validation():
    with pytest.raises(ValueError):
        eg.EGRCNNAdapter({}).build_model({"training": {"input_size": [250, 250]}})

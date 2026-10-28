"""EGAFNet adapter: build, forward/backward, loss components, edge head is not the official prediction (CPU)."""
import importlib.util

import numpy as np
import pytest
import torch

from cdbench.adapters.edge import egafnet as eg

pytestmark = pytest.mark.skipif(
    not (eg.upstream_root() / "model" / "network_edge.py").exists()
    or any(importlib.util.find_spec(m) is None for m in ("kornia", "pywt", "timm", "einops")),
    reason="EGAFNet third-party clone or dependencies (kornia, PyWavelets, timm, einops) missing")


@pytest.fixture(scope="module")
def built():
    torch.manual_seed(0)
    ad = eg.EGAFNetAdapter({"arch": {"imagenet_pretrained": False}})
    return ad, ad.build_model({})


def test_forward_backward_loss_and_edge_head(built):
    ad, m = built
    m.train()
    a, b = torch.randn(2, 3, 192, 192), torch.randn(2, 3, 192, 192)
    y = (torch.rand(2, 1, 192, 192) > 0.7).float()
    e = (torch.rand(2, 1, 192, 192) > 0.8).float()
    out = ad.forward(m, a, b)
    lg = ad.get_prediction_logits(out)
    assert tuple(lg.shape) == (2, 1, 192, 192) and torch.isfinite(lg).all()
    el = ad.get_edge_logits(out)
    assert tuple(el.shape) == (2, 1, 192, 192)
    assert el is not lg and not torch.equal(el, lg)          # auxiliary head is not the official prediction
    assert ad.final_prediction(out) is out[0] and ad.needs_edge_target

    losses = ad.compute_loss(out, y, {}, edge=e)
    for k in ("total", "semantic_focal", "semantic_dice", "deep_p3", "deep_p4", "deep_p5", "edge"):
        assert k in losses and torch.isfinite(losses[k]), k
    # upstream trainval_edge.py recipe: focal*0.5 + dice + p3 + p4 + p5 + 1.0*edge
    expect = (0.5 * losses["semantic_focal"] + losses["semantic_dice"] + losses["deep_p3"] + losses["deep_p4"]
              + losses["deep_p5"] + losses["edge"])
    assert torch.allclose(losses["total"], expect, atol=1e-5)
    losses["total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    # without edge= the adapter derives it from the mask with the declared EdgeSpec (scripts/smoke_model.py path)
    fb = ad.compute_loss(out, y, {})
    assert torch.isfinite(fb["total"]) and fb["edge"] > 0


def test_state_dict_roundtrip_into_fresh_model(built):
    """Upstream builds its Gram-Schmidt filter bank lazily on first forward; the adapter materialises it so a fresh model loads strictly."""
    ad, m = built
    m2 = ad.build_model({})
    m2.load_state_dict(m.state_dict())     # strict
    assert any(k.endswith("F_C_A.constant_filter") for k in m.state_dict())


def test_upstream_edge_recipe_equals_edgespec():
    """edge_make.py (Sobel ksize 3, 0.5|gx|+0.5|gy|, >20 on a 0/255 mask) == EdgeSpec sobel threshold 0."""
    cv2 = pytest.importorskip("cv2")
    from cdbench.data.edge import EdgeSpec, make_edge_target
    rng = np.random.default_rng(0)
    spec = EdgeSpec.from_cfg(eg.EDGE_TARGETS)
    for _ in range(20):
        m = (cv2.resize(rng.random((8, 8)).astype(np.float32), (64, 64), interpolation=cv2.INTER_NEAREST) > 0.6).astype(np.uint8)
        m[rng.integers(0, 64, 5), rng.integers(0, 64, 5)] ^= 1           # isolated pixels
        img = m * 255
        sx, sy = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.convertScaleAbs(cv2.addWeighted(np.absolute(sx), 0.5, np.absolute(sy), 0.5, 0))
        up = (mag > 20).astype(np.uint8)
        assert np.array_equal(up, make_edge_target(m, spec))

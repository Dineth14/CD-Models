"""EGENet adapter: CPU plumbing test on a small input (skipped when the upstream clone or its deps are missing).

Verifies adapter plumbing only (build, forward/backward, shapes, finite named losses, edge head kept out of the
official prediction, loss equals the upstream ``myloss``); it says nothing about benchmark performance.
"""
import pytest
import torch

pytest.importorskip("einops")
pytest.importorskip("timm")

from cdbench.adapters.edge import egenet as eg  # noqa: E402

if not (eg.source_dir() / "models" / "networks.py").exists():
    pytest.skip("EGENet clone not present (third_party/src_edge/EGENet-IG24)", allow_module_level=True)

S = 256  # the upstream HFAB blocks hard-code the 256x256 feature sizes (AvgPool2d(input_size))


@pytest.fixture(scope="module")
def built():
    # random backbone init: the test must not depend on a downloaded ResNet18 file
    ad = eg.EGENetAdapter({"pretrained_backbone": False})
    try:
        model = ad.build_model({})
    except Exception as e:  # missing optional dependency of the upstream package
        pytest.skip(f"upstream EGENet could not be imported/built here: {type(e).__name__}: {e}")
    return ad, model


def _batch(b=1):
    g = torch.Generator().manual_seed(0)
    x1, x2 = torch.randn(b, 3, S, S, generator=g), torch.randn(b, 3, S, S, generator=g)
    y = (torch.rand(b, 1, S, S, generator=g) > 0.8).float()
    e = (torch.rand(b, 1, S, S, generator=g) > 0.9).float()
    return x1, x2, y, e


def test_forward_shapes_and_official_prediction_is_change_head(built):
    ad, model = built
    model.eval()
    x1, x2, _, _ = _batch(2)
    with torch.no_grad():
        out = ad.forward(model, x1, x2)
    assert len(out) == 2 and out[0].shape == (2, 2, S, S) and out[1].shape == (2, 2, S, S)
    logits = ad.get_prediction_logits(out)
    assert logits.shape == (2, 1, S, S) and torch.isfinite(logits).all()
    # official prediction == change head (out[-1]); the edge head is exposed separately and is a different tensor
    assert torch.allclose(logits, out[1][:, 1:2] - out[1][:, 0:1])
    edge = ad.get_edge_logits(out)
    assert edge.shape == (2, 1, S, S) and not torch.allclose(edge, logits)


def test_loss_components_backward_and_match_upstream_myloss(built):
    ad, model = built
    model.train()
    x1, x2, y, e = _batch(1)
    out = ad.forward(model, x1, x2)
    losses = ad.compute_loss(out, y, {}, edge=e)
    assert set(losses) == {"total", "ce", "edge_wmse"}
    assert all(torch.isfinite(v) for v in losses.values())
    assert torch.allclose(losses["total"].detach(), losses["ce"] + losses["edge_wmse"], atol=1e-6)
    _, _, up = eg._load_upstream()
    ref = up.myloss(apply_nonlin=up.softmax_helper, alpha=None, gamma=2, smooth=1e-5)(out[-1].float(), y, out[-2].float(), e)
    assert torch.allclose(losses["total"].detach(), ref.detach(), atol=1e-6)
    losses["total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    # the auxiliary edge head receives gradient (it is trained by the edge loss)
    assert model.edge_classifier.weight.grad is not None and model.edge_classifier.weight.grad.abs().sum() > 0


def test_input_renormalisation_roundtrip():
    from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD
    ad = eg.EGENetAdapter({})
    raw = torch.rand(1, 3, 8, 8)
    mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    seen = {}

    class Probe(torch.nn.Module):
        def forward(self, a, b):
            seen["a"] = a
            return [a, a]

    ad.forward(Probe(), (raw - mean) / std, (raw - mean) / std)
    assert torch.allclose(seen["a"], (raw - 0.5) / 0.5, atol=1e-5)    # upstream: Normalize(mean=0.5, std=0.5)


def test_native_edge_spec_is_canny_100_200():
    from cdbench.data.edge import EdgeSpec
    spec = EdgeSpec.from_cfg(eg.NATIVE_EDGE_TARGETS)
    assert spec.method == "canny" and (spec.canny_low, spec.canny_high) == (100, 200)

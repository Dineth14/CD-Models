"""CD-Lamba adapter: GPU build / forward / backward / loss == upstream loss.

CD-Lamba is GPU-only (Triton + selective-scan kernels), so this test is skipped without CUDA, without the pinned clone
(third_party/src_mamba/rschange) or when the upstream imports (mmcv, timm, selective_scan_cuda_oflex, ...) are unavailable --
run it with the ``cdbench-mamba`` python.  Encoder weights are NOT required (random init is used here).
"""
import pytest
import torch

from cdbench.adapters import cdlamba as cl

pytestmark = [
    pytest.mark.skipif(not (cl.source_dir() / "rscd" / "models" / "backbones" / "cdlamba.py").exists(),
                       reason="CD-Lamba clone (third_party/src_mamba/rschange) not present"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CD-Lamba needs CUDA"),
]

CFG = {"training": {"input_size": [64, 64]}}
MODEL_CFG = {"encoder_pretrained": None}


@pytest.fixture(scope="module")
def built():
    ad = cl.CDLambaAdapter(MODEL_CFG)
    try:
        m = ad.build_model(CFG)
    except ImportError as e:   # missing optional upstream deps in this interpreter
        pytest.skip(f"upstream dependencies unavailable: {e}")
    return ad, m.cuda()


def _batch(bs=2, hw=64):
    g = torch.Generator().manual_seed(0)
    x1, x2 = torch.randn(bs, 3, hw, hw, generator=g).cuda(), torch.randn(bs, 3, hw, hw, generator=g).cuda()
    y = torch.zeros(bs, 1, hw, hw); y[:, :, 8:30, 12:40] = 1
    return x1, x2, y.cuda()


def test_forward_shape_and_logits(built):
    ad, m = built
    m.train()
    x1, x2, _ = _batch()
    out = ad.forward(m, x1, x2)
    assert tuple(out.shape) == (2, 2, 64, 64)
    lg = ad.get_prediction_logits(out)
    assert tuple(lg.shape) == (2, 1, 64, 64) and torch.isfinite(lg).all()
    assert torch.allclose(lg, out[:, 1:2] - out[:, 0:1])
    assert ad.output_kind == "logits2" and ad.native_threshold == 0.5


def test_loss_components_equal_upstream_myloss_formula_and_backward(built):
    ad, m = built
    m.train()
    x1, x2, y = _batch()
    out = ad.forward(m, x1, x2)
    loss = ad.compute_loss(out, y, CFG)
    for k in ("total", "focal", "dice"):
        assert k in loss and torch.isfinite(loss[k]), k
    # upstream myLoss == 0.5 * FocalLoss(gamma=0, alpha=None) + 0.5 * dice_loss(eps=1e-7) on [B,2,H,W] logits and [B,H,W] long mask
    lf = cl._import_upstream()["loss_func"]
    mask = y.squeeze(1).long()
    ref_f = lf.FocalLoss(gamma=0, alpha=None)(out.float(), mask)
    ref_d = lf.dice_loss(eps=1e-7)(out.float(), mask)
    assert torch.allclose(loss["focal"], ref_f) and torch.allclose(loss["dice"], ref_d)
    assert torch.allclose(loss["total"], 0.5 * ref_f + 0.5 * ref_d, rtol=1e-6)
    # focal(gamma=0, alpha=None) is plain cross-entropy
    assert torch.allclose(loss["focal"], torch.nn.functional.cross_entropy(out.float(), mask), rtol=1e-5)
    m.zero_grad()
    loss["total"].backward()
    assert sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0) > 0


def test_loss_equals_upstream_build_loss_when_importable(built):
    """Compare against upstream's own ``myLoss`` (rscd/losses/build_loss.py) built from configs/cdlamba.py's loss_config."""
    import importlib
    ad, m = built
    x1, x2, y = _batch()
    with torch.no_grad():
        out = ad.forward(m, x1, x2)
    try:
        with cl._upstream_namespace(cl.source_dir()):
            bl = importlib.import_module("rscd.losses.build_loss")
            my = bl.myLoss(loss_name=["FocalLoss", "dice_loss"], loss_weight=[0.5, 0.5],
                           param=dict(FocalLoss=dict(gamma=0, alpha=None), dice_loss=dict(eps=1e-7)))
            with torch.cuda.device(out.device):
                ref = my(out.float(), y.squeeze(1).long())
    except ImportError as e:   # upstream build_loss pulls in Mask2Former deps
        pytest.skip(f"upstream build_loss not importable here: {e}")
    assert torch.allclose(ad.compute_loss(out, y, CFG)["total"], ref, rtol=1e-6)


def test_missing_encoder_weights_is_an_error_not_random_init():
    ad = cl.CDLambaAdapter({"encoder_pretrained": "pretrained/cache/cd_lamba/does_not_exist.pth.tar"})
    with pytest.raises(FileNotFoundError):
        ad.build_model(CFG)


def test_upstream_clone_untouched():
    import subprocess
    r = subprocess.run(["git", "-C", str(cl.source_dir()), "status", "--porcelain"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("clone is not a git checkout")
    assert r.stdout.strip() == "", f"upstream clone modified: {r.stdout[:200]}"

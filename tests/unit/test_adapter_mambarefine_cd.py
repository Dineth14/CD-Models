"""MambaRefine-CD adapter on CPU: upstream decoder/loss from the pinned clone with a FAKE 4-stage encoder (the MambaVision kernels need CUDA).
The real MambaVision build / forward / weight verification is covered by scripts/smoke_model.py on a GPU."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from cdbench.adapters import mambarefine_cd as M
from cdbench.registry import get_spec

pytestmark = pytest.mark.skipif(not (M.source_dir() / "src" / "models" / "mambarefine_cd.py").exists(), reason="needs the pinned MambaRefine-CD clone")


class FakePyramid(nn.Module):
    """Same interface as MambaVisionPyramid: out_channels and four maps at strides 4/8/16/32."""
    def __init__(self):
        super().__init__()
        self.out_channels = list(M.MV_S_CHANNELS)
        self.stem = nn.Conv2d(3, 96, 4, stride=4)
        self.downs = nn.ModuleList([nn.Conv2d(c, n, 2, stride=2) for c, n in zip(self.out_channels[:-1], self.out_channels[1:])])

    def forward(self, x):
        f = [self.stem(x)]
        for d in self.downs:
            f.append(d(f[-1]))
        return f


@pytest.fixture()
def adapter(monkeypatch):
    monkeypatch.setattr(M.MambaRefineCDAdapter, "_encoder", lambda self: FakePyramid())
    return M.MambaRefineCDAdapter({"arch": {"decoder_channels": 32}, "loss": {}})


def test_forward_returns_four_single_channel_maps_at_input_size(adapter):
    model = adapter.build_model({}).eval()
    x1, x2 = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = adapter.forward(model, x1, x2)
    assert set(out) == {"logits", "main_logits", "boundary_logits", "residual"}
    for k in out:
        assert tuple(out[k].shape) == (2, 1, 64, 64) and torch.isfinite(out[k]).all(), k
    lg = adapter.get_prediction_logits(out)
    assert tuple(lg.shape) == (2, 1, 64, 64) and torch.equal(lg, out["logits"])


def test_loss_is_the_upstream_loss_with_upstream_weights(adapter):
    model = adapter.build_model({})
    torch.manual_seed(0)
    out = adapter.forward(model, torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    mask = (torch.rand(2, 1, 64, 64) > 0.8).float()
    got = adapter.compute_loss(out, mask, {})
    f = torch.nn.functional
    bce = lambda a: f.binary_cross_entropy_with_logits(a, mask)
    dice = lambda a: 1 - (2 * (torch.sigmoid(a) * mask).sum() + 1) / (torch.sigmoid(a).sum() + mask.sum() + 1)
    want = (bce(out["logits"]) + dice(out["logits"]) + 0.2 * (bce(out["main_logits"]) + dice(out["main_logits"]))
            + 0.2 * (bce(out["boundary_logits"]) + dice(out["boundary_logits"])) + 0.02 * out["residual"].abs().mean())
    assert torch.allclose(got["total"], want, atol=1e-5) and got["total"].requires_grad


def test_every_parameter_group_receives_gradients(adapter):
    model = adapter.build_model({}).train()
    out = adapter.forward(model, torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    adapter.compute_loss(out, (torch.rand(2, 1, 64, 64) > 0.7).float(), {})["total"].backward()
    groups = {}
    for n, p in model.named_parameters():
        g = n.split(".")[0]
        groups.setdefault(g, [0, 0])
        groups[g][0] += 1
        groups[g][1] += int(p.grad is not None and p.grad.abs().sum() > 0)
    assert groups["encoder"][1] > 0 and groups["drbi_blocks"][1] > 0 and groups["decoder"][1] > 0 and groups["boundary_refinement"][1] > 0


def test_loss_weights_come_from_the_model_yaml(monkeypatch):
    monkeypatch.setattr(M.MambaRefineCDAdapter, "_encoder", lambda self: FakePyramid())
    a = M.MambaRefineCDAdapter({"arch": {"decoder_channels": 32}, "loss": {"dice_weight": 0.0, "aux_weight": 0.0, "boundary_weight": 0.0, "residual_reg_weight": 0.0}})
    model = a.build_model({})
    out = a.forward(model, torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    mask = (torch.rand(1, 1, 64, 64) > 0.8).float()
    assert torch.allclose(a.compute_loss(out, mask, {})["total"], torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], mask), atol=1e-6)


def test_upstream_import_scope_does_not_leak_into_the_process(adapter):
    before = {n for n in sys.modules if n == "src" or n.startswith("src.")}
    pyc = list((M.source_dir() / "src").rglob("*.pyc"))
    adapter.build_model({})
    assert {n for n in sys.modules if n == "src" or n.startswith("src.")} == before
    assert list((M.source_dir() / "src").rglob("*.pyc")) == pyc                  # nothing written into the clone
    assert str(M.source_dir()) not in sys.path


def test_pyramid_captures_pre_downsample_stage_outputs():
    class Layer(nn.Module):
        def __init__(self, c, down):
            super().__init__()
            self.body = nn.Conv2d(c, c, 3, padding=1)
            self.downsample = nn.Conv2d(c, 2 * c, 2, stride=2) if down else None

        def forward(self, x):
            x = self.body(x)
            return x if self.downsample is None else self.downsample(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, 96, 4, stride=4)
            self.levels = nn.ModuleList([Layer(96, True), Layer(192, True), Layer(384, True), Layer(768, False)])

    p = M.MambaVisionPyramid(Net())
    f = p(torch.randn(1, 3, 128, 128))
    assert [tuple(t.shape) for t in f] == [(1, 96, 32, 32), (1, 192, 16, 16), (1, 384, 8, 8), (1, 768, 4, 4)]
    assert p._feats == [] and len(p(torch.randn(1, 3, 64, 64))) == 4            # no state leaks between calls


def test_weight_verification_requires_a_complete_identical_load():
    net = {"a.weight": torch.ones(3, 3), "a.bn.num_batches_tracked": torch.tensor(0), "head.weight": torch.zeros(2, 3)}
    ok = {"a.weight": torch.ones(3, 3), "head.weight": torch.zeros(2, 3), "extra.bias": torch.zeros(1)}
    info = M.verify_encoder_weights(net, ok)
    assert info["loaded_tensors"] == 2 and info["unused_checkpoint_tensors"] == 1
    with pytest.raises(RuntimeError, match="missing"):
        M.verify_encoder_weights(net, {"head.weight": torch.zeros(2, 3)})
    with pytest.raises(RuntimeError, match="shape"):
        M.verify_encoder_weights(net, {**ok, "a.weight": torch.ones(4, 4)})
    differ = {"a.weight": torch.full((3, 3), 2.0), "head.weight": torch.zeros(2, 3)}
    with pytest.raises(RuntimeError, match="identical"):
        M.verify_encoder_weights(net, differ)


def test_missing_weights_or_sources_fail_loudly(tmp_path, monkeypatch):
    a = M.MambaRefineCDAdapter({"encoder_pretrained": str(tmp_path / "nope.safetensors")})
    with pytest.raises(FileNotFoundError, match="weights not found"):
        a._encoder()
    monkeypatch.setenv("CDBENCH_MRCD_SRC", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="source not found"):
        M.MambaRefineCDAdapter({}).build_model({})


def test_registry_entry_is_unverified_until_the_gpu_smoke_passes():
    s = get_spec("mambarefine_cd")
    assert s.status in ("UNVERIFIED", "READY") and s.adapter == "cdbench.adapters.mambarefine_cd:MambaRefineCDAdapter" and s.environment == "cdbench-mamba"
    assert s.source["commit"] == M.UPSTREAM_COMMIT and s.raw["training"]["mixed_precision"] == "fp16" and s.raw["training"]["grad_clip_norm"] == 1.0

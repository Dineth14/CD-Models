"""PeftCD-SAM2 with the REAL SAM2 Hiera-Large weights, on CPU (no GPU is used).  Run inside the cdbench-peftcd environment:

    /path/to/envs/cdbench-peftcd/bin/python -m pytest tests/integration/test_peftcd_sam2_real.py

Skipped where peft / mmseg or the checkpoint are not available.  The GPU two-epoch smoke test and the resume test are separate (scripts/smoke_model.py).
"""
import pytest
import torch

pytest.importorskip("peft")
pytest.importorskip("mmseg")
pytest.importorskip("hydra")

from cdbench.configuration.loader import resolve_run_config  # noqa: E402
from cdbench.engine.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from cdbench.registry import build_adapter  # noqa: E402
from cdbench.utils.paths import repo_root  # noqa: E402

CKPT = repo_root() / "pretrained" / "cache" / "peftcd" / "sam2" / "sam2_hiera_large.pt"
SRC = repo_root() / "third_party" / "src_foundation" / "PeftCD"
pytestmark = pytest.mark.skipif(not (CKPT.exists() and SRC.exists()), reason="needs the SAM2 Hiera-L checkpoint and the pinned PeftCD clone")
VARIANTS = ("adapter", "lora")
_BUILT: dict = {}
import os  # noqa: E402
DEV = os.environ.get('CDBENCH_TEST_DEVICE', 'cpu')            # set to cuda:0 to run the resume test on a verified-free GPU (fp16 + GradScaler)


def built(variant):
    if variant not in _BUILT:
        torch.manual_seed(0)
        cfg = resolve_run_config(f"peftcd_sam2_{variant}", "dsifn", protocol="orbit_v1")
        ad = build_adapter(cfg)
        _BUILT[variant] = (cfg, ad, ad.build_model(cfg))
    return _BUILT[variant]


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_checkpoint_trunk_tensor_is_in_the_encoder(variant):
    _, ad, _ = built(variant)
    info = ad.pretrained_info
    assert info["checkpoint_trunk_tensors"] > 300 and info["matched_identical"] == info["checkpoint_trunk_tensors"]
    assert info["size_bytes"] == 897952466                                                      # Hiera-Large, not the 323,493,298-byte Base+ file


@pytest.mark.parametrize("variant", VARIANTS)
def test_trainable_and_frozen_parameters(variant):
    _, ad, model = built(variant)
    rep = ad.parameter_info
    assert rep["total"] == rep["trainable"] + rep["frozen"] and rep["frozen"] > 200e6            # the Hiera-L trunk stays frozen
    names = dict(model.named_parameters())
    base = [n for n in names if n.startswith("encoder.") and "lora_" not in n and "prompt_learn" not in n]
    assert base and not any(names[n].requires_grad for n in base)                                # frozen: every base trunk weight
    new = [n for n in names if n.startswith("encoder.") and ("lora_" in n or "prompt_learn" in n)]
    n_blocks = len(model.encoder.base_model.model.blocks) if variant == "lora" else len(model.encoder.blocks)
    assert n_blocks == 48 and all(names[n].requires_grad for n in new)
    assert len(new) == (2 * n_blocks if variant == "lora" else 4 * n_blocks)                     # lora: A,B per qkv ; adapter: 2 Linear (w,b) per block
    for top in ("fpn", "decode_layersA", "decode_conv", "conv_seg"):                              # FPN, decoder and head are fully trainable
        assert all(p.requires_grad for n, p in names.items() if n.startswith(top + ".")), top


@pytest.mark.parametrize("variant", VARIANTS)
def test_batch1_forward_output_resolution_and_determinism(variant):
    cfg, ad, model = built(variant)
    model.eval()
    x1, x2 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = ad.forward(model, x1, x2)
        out2 = ad.forward(model, x1, x2)
        logits = ad.get_prediction_logits(out)
    assert isinstance(out, list) and len(out) == 2 and all(o.shape == (1, 2, 256, 256) for o in out) and logits.shape == (1, 1, 256, 256)
    assert all(torch.isfinite(o).all() for o in out) and torch.equal(out[0], out2[0])           # eval mode is deterministic
    with torch.no_grad():
        big = ad.forward(model, torch.randn(1, 3, 320, 320), torch.randn(1, 3, 320, 320))
    assert big[0].shape == (1, 2, 320, 320)                                                      # output resolution follows the input


@pytest.mark.parametrize("variant", VARIANTS)
def test_batch1_backward_gradients(variant):
    cfg, ad, model = built(variant)
    model.train(); model.zero_grad(set_to_none=True)
    x1, x2 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    y = (torch.rand(1, 1, 256, 256) > 0.7).float()
    loss = ad.compute_loss(ad.forward(model, x1, x2), y, cfg)["total"]
    assert torch.isfinite(loss)
    loss.backward()
    named = dict(model.named_parameters())
    train_names = [n for n, p in named.items() if p.requires_grad]
    assert all(named[n].grad is not None and torch.isfinite(named[n].grad).all() for n in train_names)
    assert all(p.grad is None for n, p in named.items() if not p.requires_grad)                  # nothing flows into the frozen trunk weights
    assert any(named[n].grad.abs().sum() > 0 for n in train_names if n.startswith(("fpn.", "decode_layersA.", "conv_seg.")))
    if variant == "lora":                                                                         # B starts at zero, so A's gradient is zero at step 0 and B's is not
        assert any(named[n].grad.abs().sum() > 0 for n in train_names if "lora_B" in n)
    else:
        assert any(named[n].grad.abs().sum() > 0 for n in train_names if "prompt_learn" in n)


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_save_and_reload_reproduces_the_outputs(variant, tmp_path):
    cfg, ad, model = built(variant)
    model.eval()
    path = tmp_path / "ck.pth"
    save_checkpoint(path, {"model": model.state_dict(), "meta": {"epoch": 1, "val_f1": 0.0, "threshold": 0.5}})
    fresh = build_adapter(cfg).build_model(cfg)
    fresh.load_state_dict(load_checkpoint(path)["model"])
    fresh.eval()
    x1, x2 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        a, b = ad.forward(model, x1, x2), ad.forward(fresh, x1, x2)
    assert all(torch.equal(u, v) for u, v in zip(a, b))


# ------------------------------------------------------------------ resume with the real model (CPU, synthetic 128x128 data)
@pytest.mark.parametrize("variant", VARIANTS)
def test_crash_then_resume_restores_peft_state_and_keeps_trunk_frozen(variant, synthetic):
    import csv
    import json

    from cdbench.engine import pipeline
    from cdbench.engine.pipeline import execute_run
    from cdbench.engine.run import find_run
    from cdbench.engine.trainer import train_run
    from tests.conftest import make_cfg

    dcfg, ms, exp = synthetic
    dcfg = dict(dcfg, input_size=[128, 128])
    real = resolve_run_config(f"peftcd_sam2_{variant}", "dsifn", protocol="orbit_v1")
    cfg = make_cfg(dcfg, epochs=3, input_size=[128, 128], batch_size=4, mixed_precision=("fp16" if DEV.startswith("cuda") else "off"), grad_clip_norm=1.0,
                   optimizer={"name": "adamw", "lr": 3e-4, "weight_decay": 1e-4},
                   scheduler={"name": "poly", "power": 3.0, "floor": True, "warmup_epochs": 1, "min_lr_ratio": 0.1})
    cfg["model"] = real["model"]

    class Boom(type(build_adapter(real))):
        n = 0

        def compute_loss(self, outputs, target, config):
            if outputs[0].requires_grad:
                Boom.n += 1
                if Boom.n > 7:                                               # 3 steps per epoch: dies in epoch 3
                    raise RuntimeError("simulated crash")
            return super().compute_loss(outputs, target, config)

    with pytest.raises(RuntimeError, match="simulated"):
        execute_run(cfg, Boom(real["model"]), family="foundation", device=DEV, experiments=exp)
    (rd,) = sorted(exp.glob("*/*/*/run_*"))
    ck_path = rd / "checkpoints" / "latest.pth"
    assert ck_path.exists() and torch.load(ck_path, weights_only=False)["meta"]["epoch"] == 2
    run = find_run(str(rd))
    ad2 = build_adapter(real)
    train_run(cfg, ad2, run, ms, resume=True, device=DEV)
    rows = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    lrs = [float(r["lr"]) for r in rows]
    assert lrs[0] <= 3e-4 and min(lrs) >= 3e-5 * 0.999                      # warm-up then poly decay with the 0.1 floor
    pipeline.finish_run(cfg, ad2, run, ms, device=DEV)
    assert not (rd / "checkpoints" / "latest.pth").exists() and (rd / "checkpoints" / "best.pth").exists()
    assert json.loads((rd / "run_manifest.json").read_text())["status"] == "completed"
    # the trained model: base trunk weights are still bit-identical to the official checkpoint, PEFT/FPN/decoder weights moved
    best = torch.load(rd / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    state = best["model"] if "model" in best else best["model_state"]
    fresh = build_adapter(real).build_model(real).state_dict()
    base = [k for k in fresh if k.startswith("encoder.") and "lora_" not in k and "prompt_learn" not in k]
    assert base and all(torch.equal(state[k], fresh[k]) for k in base)
    moved = [k for k in fresh if k not in base and k in state and fresh[k].is_floating_point() and not torch.equal(state[k], fresh[k])]
    assert any(k.startswith("fpn.") or k.startswith("decode") or k.startswith("conv_seg") for k in moved)

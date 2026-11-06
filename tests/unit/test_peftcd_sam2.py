"""PeftCD-SAM2 adapters: everything that needs neither the cdbench-peftcd environment nor the 900 MB checkpoint.
(Model build, parameter counts, forward/backward and checkpoint tests: tests/integration/test_peftcd_sam2_real.py, run inside cdbench-peftcd.)"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from cdbench.adapters import peftcd_sam2 as P
from cdbench.engine.trainer import lr_lambda

ROOT = Path(__file__).resolve().parents[2]


def test_trunk_names_map_back_through_both_peft_wrappers():
    assert P.canonical_trunk_name("blocks.0.attn.qkv.weight") == "blocks.0.attn.qkv.weight"
    assert P.canonical_trunk_name("base_model.model.blocks.3.attn.qkv.base_layer.weight") == "blocks.3.attn.qkv.weight"           # lora
    assert P.canonical_trunk_name("base_model.model.blocks.3.mlp.layers.0.weight") == "blocks.3.mlp.layers.0.weight"
    assert P.canonical_trunk_name("blocks.12.block.attn.qkv.bias") == "blocks.12.attn.qkv.bias"                                  # adapter
    assert P.canonical_trunk_name("patch_embed.proj.weight") == "patch_embed.proj.weight"


def _trunk():
    return {"patch_embed.proj.weight": torch.randn(4, 3, 7, 7), "blocks.0.attn.qkv.weight": torch.randn(12, 4), "blocks.0.attn.qkv.bias": torch.randn(12)}


def test_trunk_verification_accepts_a_lora_wrapped_encoder():
    ck = _trunk()
    built = {"base_model.model.patch_embed.proj.weight": ck["patch_embed.proj.weight"].clone(), "base_model.model.blocks.0.attn.qkv.base_layer.weight": ck["blocks.0.attn.qkv.weight"].clone(),
             "base_model.model.blocks.0.attn.qkv.base_layer.bias": ck["blocks.0.attn.qkv.bias"].clone(), "base_model.model.blocks.0.attn.qkv.lora_A.default.weight": torch.randn(8, 4)}
    info = P.verify_trunk_loaded(built, ck)
    assert info["checkpoint_trunk_tensors"] == 3 and info["matched_identical"] == 3 and info["encoder_tensors_not_in_checkpoint"] == 0     # lora_* are not "extra"


def test_trunk_verification_accepts_an_adapter_wrapped_encoder():
    ck = _trunk()
    built = {"patch_embed.proj.weight": ck["patch_embed.proj.weight"].clone(), "blocks.0.block.attn.qkv.weight": ck["blocks.0.attn.qkv.weight"].clone(),
             "blocks.0.block.attn.qkv.bias": ck["blocks.0.attn.qkv.bias"].clone(), "blocks.0.prompt_learn.0.weight": torch.randn(32, 4)}
    assert P.verify_trunk_loaded(built, ck)["matched_identical"] == 3


def test_trunk_verification_raises_on_random_missing_or_different_tensors():
    ck = _trunk()
    with pytest.raises(RuntimeError, match="not in the encoder"):
        P.verify_trunk_loaded({k: torch.randn_like(v) for k, v in ck.items()}, ck)                  # random init
    with pytest.raises(RuntimeError):
        P.verify_trunk_loaded({"patch_embed.proj.weight": ck["patch_embed.proj.weight"]}, ck)       # tensors missing
    wrong_shape = {k: v.clone() for k, v in ck.items()}; wrong_shape["blocks.0.attn.qkv.bias"] = torch.zeros(5)
    with pytest.raises(RuntimeError):
        P.verify_trunk_loaded(wrong_shape, ck)


def _adapter(cls=P.PeftCDSAM2LoraVariant, **cfg):
    return cls(cfg)


def test_prediction_is_the_argmax_of_the_averaged_logit_maps():
    ad = _adapter()
    a, b = torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8)
    out = ad.get_prediction_logits([a, b])
    assert out.shape == (2, 1, 8, 8) and torch.equal(out > 0, ((a + b) / 2).argmax(1, keepdim=True) == 1)          # upstream: logits = (outs[0]+outs[1])/2, argmax
    with pytest.raises(ValueError):
        ad.final_prediction(a)                                                                                      # a single tensor is not what SAM2CD returns


def test_loss_is_upstream_mean_of_the_two_branch_cross_entropies():
    ad = _adapter()
    a, b = torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8)
    y = (torch.rand(2, 1, 8, 8) > 0.5).float()
    ce = torch.nn.CrossEntropyLoss()
    want = (ce(a, y.squeeze(1).long()) + ce(b, y.squeeze(1).long())) / 2.0
    got = ad.compute_loss([a, b], y, {})
    assert torch.allclose(got["total"], want) and set(got) >= {"total", "ce_branch_a", "ce_branch_b"}
    weighted = _adapter(loss_weights=[0.5, 1.5]).compute_loss([a, b], y, {})["total"]
    assert torch.allclose(weighted, (0.5 * ce(a, y.squeeze(1).long()) + 1.5 * ce(b, y.squeeze(1).long())) / 2.0)


def test_engine_schedule_with_floor_equals_upstream_formula():
    """Upstream (ModelFactory.SEED_PEFT.configure_optimizers): raw = step/warmup, then (1-progress)**3; factor = max(raw, min_lr/lr)."""
    warm, max_steps, lr, min_lr = 3000, 15000, 3e-4, 3e-5
    def upstream(step):
        raw = step / max(1, warm) if step < warm else max(0.0, (1.0 - (step - warm) / max(1, max_steps - warm)) ** 3.0)
        return max(raw, min_lr / lr)
    spe = 750                                                                                                          # SYSU-CD at batch 16 -> warm-up 4 epochs, 20 epochs
    f = lr_lambda({"name": "poly", "power": 3.0, "floor": True, "warmup_epochs": 4, "min_lr_ratio": 0.1}, 20 * spe, spe)
    for step in (0, 1, 150, 1499, 2999, 3000, 3001, 6000, 9000, 12000, 14999):
        assert f(step) == pytest.approx(upstream(step), abs=1e-12), step
    # the shared (affine) polynomial is a different curve and is untouched
    g = lr_lambda({"name": "poly", "power": 3.0, "warmup_epochs": 4, "min_lr_ratio": 0.1}, 20 * spe, spe)
    assert g(9000) != pytest.approx(f(9000)) and g(14999) == pytest.approx(0.1, abs=1e-6)


def test_native_translation_of_steps_to_epochs():
    spec = importlib.util.spec_from_file_location("peftcd_native_overrides", ROOT / "scripts" / "peftcd_native_overrides.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    t = m.translate(12000)
    assert (t["steps_per_epoch"], t["epochs"], t["realised_steps"], t["warmup_epochs"]) == (750, 20, 15000, 4.0)
    t = m.translate(3600)
    assert t["steps_per_epoch"] == 225 and t["epochs"] == 67 and t["realised_steps"] >= 15000                      # never fewer steps than upstream


def test_import_scope_restores_modules_path_and_pretrain_untouched(tmp_path, monkeypatch):
    src = tmp_path / "up"; (src / "utils").mkdir(parents=True); (src / "utils" / "__init__.py").write_text("MARK='upstream'\n")
    mine = type(sys)("utils"); mine.MARK = "mine"; sys.modules["utils"] = mine
    before = list(sys.path)
    try:
        with P._upstream_import_scope(src):
            import utils as inside
            assert inside.MARK == "upstream"
        assert sys.modules["utils"] is mine and sys.path == before
    finally:
        sys.modules.pop("utils", None)


def test_missing_source_checkpoint_and_pretrained_are_clear_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("CDBENCH_PEFTCD_SRC", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="PeftCD source not found"):
        _adapter(encoder_pretrained=str(tmp_path / "x.pt")).build_model({})
    src = tmp_path / "src"; src.mkdir(); (src / "SAM2CD.py").write_text("")
    monkeypatch.setenv("CDBENCH_PEFTCD_SRC", str(src))
    with pytest.raises(FileNotFoundError, match="Hiera-Large checkpoint not found"):
        _adapter(encoder_pretrained=str(tmp_path / "missing.pt")).build_model({})
    with pytest.raises(ValueError, match="requires encoder_pretrained"):
        _adapter(encoder_pretrained=None).build_model({})


def test_registry_entries_are_separate_unverified_and_use_the_dedicated_environment():
    from cdbench.registry import load_specs
    specs = load_specs()
    assert "peftcd_sam2" not in specs                                                                              # the old placeholder (no adapter) is gone
    for v, cls in (("adapter", "PeftCDSAM2AdapterVariant"), ("lora", "PeftCDSAM2LoraVariant")):
        s = specs[f"peftcd_sam2_{v}"]
        assert s.status == "UNVERIFIED" and s.environment == "cdbench-peftcd" and s.adapter == f"cdbench.adapters.peftcd_sam2:{cls}" and s.family == "foundation"
    assert specs["peftcd_dinov3"].status == "SOURCE_UNVERIFIED"                                                    # gated weights: untouched


def test_resolved_configs_keep_upstream_precision_clipping_and_peft_choice():
    from cdbench.configuration.loader import resolve_run_config
    for v in ("adapter", "lora"):
        c = resolve_run_config(f"peftcd_sam2_{v}", "sysu", protocol="orbit_v1")
        t, m = c["training"], c["model"]
        assert (t["mixed_precision"], t["grad_clip_norm"], t["epochs"], t["early_stopping"]["enabled"]) == ("fp16", 1.0, 200, False)
        assert m["peft_method"] == v and m["encoder_pretrained"].endswith("sam2_hiera_large.pt") and "base_plus" not in m["encoder_pretrained"]
        assert t["optimizer"]["name"] == "adamw"                                                                   # shared recipe for the standardized benchmark
        n = resolve_run_config(f"peftcd_sam2_{v}", "sysu", protocol="native")["training"]
        assert n["optimizer"]["lr"] == 3e-4 and n["scheduler"]["floor"] is True and n["scheduler"]["power"] == 3.0 and n["batch_size"] == 16

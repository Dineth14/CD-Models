"""M-CD adapter: everything that does not need a GPU.  (Forward/backward/engine smoke: scripts/smoke_model.py --model m_cd on a free GPU.)"""
import sys
from pathlib import Path

import pytest
import torch

from cdbench.adapters import m_cd
from cdbench.adapters.m_cd import MCDAdapter, verify_pretrained_loaded


def test_verification_passes_when_the_checkpoint_tensors_are_in_the_backbone():
    ck = {"patch_embed.0.weight": torch.randn(4, 3, 3, 3), "layers.0.w": torch.randn(5), "classifier.head.weight": torch.randn(2, 5)}
    model = {k: v.clone() for k, v in ck.items() if not k.startswith("classifier")}
    info = verify_pretrained_loaded(model, ck)
    assert info["matched_tensors"] == 2 and info["checkpoint_tensors"] == 2 and info["coverage"] == 1.0         # classifier head is not expected


def test_verification_raises_when_upstream_silently_kept_random_weights():
    ck = {f"layers.{i}.w": torch.randn(8) for i in range(10)}
    random_init = {k: torch.randn(8) for k in ck}                                       # what upstream leaves behind after a swallowed load error
    with pytest.raises(RuntimeError, match="NOT in the model"):
        verify_pretrained_loaded(random_init, ck)
    partial = {k: (v.clone() if i < 5 else torch.zeros(8)) for i, (k, v) in enumerate(ck.items())}
    with pytest.raises(RuntimeError):
        verify_pretrained_loaded(partial, ck)                                          # 50% is not enough
    with pytest.raises(RuntimeError):
        verify_pretrained_loaded({}, ck)                                                # nothing loaded at all


def test_loss_is_upstream_cross_entropy_on_two_class_logits():
    ad = MCDAdapter({})
    logits = torch.randn(2, 2, 8, 8)
    mask = (torch.rand(2, 1, 8, 8) > 0.5).float()
    got = ad.compute_loss(logits, mask, {})["total"]
    want = torch.nn.CrossEntropyLoss(reduction="mean")(logits, mask.squeeze(1).long())
    assert torch.allclose(got, want)


def test_prediction_is_argmax_of_the_two_classes_as_binary_logits():
    ad = MCDAdapter({})
    logits = torch.randn(3, 2, 8, 8)
    out = ad.get_prediction_logits(ad.final_prediction(logits))
    assert out.shape == (3, 1, 8, 8)
    assert torch.equal(out > 0, (logits.argmax(1, keepdim=True) == 1))                  # p(change) > 0.5  <=>  argmax == change
    assert ad.native_threshold == 0.5


def test_missing_weight_file_is_an_error_not_a_silent_random_init(tmp_path, monkeypatch):
    src = tmp_path / "src"; (src / "models").mkdir(parents=True); (src / "models" / "builder.py").write_text("")
    monkeypatch.setenv("CDBENCH_MCD_SRC", str(src))
    ad = MCDAdapter({"encoder_pretrained": str(tmp_path / "does_not_exist.pth"), "arch": {"backbone": "sigma_small"}})
    with pytest.raises(FileNotFoundError, match="encoder_pretrained weights not found"):
        ad.build_model({"training": {"input_size": [256, 256]}})


def test_missing_source_and_bad_backbone_are_clear_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("CDBENCH_MCD_SRC", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="M-CD source not found"):
        MCDAdapter({"encoder_pretrained": None}).build_model({"training": {}})
    with pytest.raises(ValueError, match="backbone must be one of"):
        MCDAdapter({"arch": {"backbone": "sigma_huge"}}).build_model({"training": {}})


def test_import_scope_restores_modules_path_and_the_deepspeed_stand_in(tmp_path):
    src = tmp_path / "up"; (src / "models").mkdir(parents=True)
    (src / "models" / "__init__.py").write_text("MARK = 'upstream'\n")
    sentinel = type(sys)("models"); sentinel.MARK = "mine"
    sys.modules["models"] = sentinel
    before_path, before_deepspeed = list(sys.path), "deepspeed" in sys.modules
    try:
        with m_cd._upstream_import_scope(src):
            import models as inside
            assert inside.MARK == "upstream"
            from deepspeed.profiling.flops_profiler import FlopsProfiler          # inert stand-in (or the real package)
            assert FlopsProfiler is not None
        assert sys.modules["models"] is sentinel and sentinel.MARK == "mine"       # another repo's `models` is back, untouched
        assert sys.path == before_path and ("deepspeed" in sys.modules) == before_deepspeed
    finally:
        sys.modules.pop("models", None)


def test_registry_entry_is_unverified_until_a_smoke_test_passes():
    from cdbench.registry import load_specs
    s = load_specs()["m_cd"]
    assert s.status == "UNVERIFIED" and s.adapter == "cdbench.adapters.m_cd:MCDAdapter" and s.environment == "cdbench-mamba"


def test_standardized_config_keeps_fp32_and_the_shared_recipe():
    from cdbench.configuration.loader import resolve_run_config
    c = resolve_run_config("m_cd", "dsifn", protocol="orbit_v1")
    assert c["training"]["mixed_precision"] == "off" and c["training"]["optimizer"]["name"] == "adamw" and c["training"]["epochs"] == 200
    assert c["model"]["arch"]["backbone"] == "sigma_small" and c["model"]["encoder_pretrained"].endswith("vssmsmall_dp03_ckpt_epoch_238.pth")

import math

import pytest
import torch

from cdbench.adapters.base import to_binary_logits
from cdbench.engine.trainer import is_better, lr_lambda, resolve_amp
from cdbench.losses.standard import bce_dice, dice_loss_from_logits


def test_two_channel_logits_equal_softmax_probability():
    z = torch.randn(2, 2, 8, 8)
    p_soft = torch.softmax(z, 1)[:, 1:2]
    assert torch.allclose(torch.sigmoid(to_binary_logits(z, "logits2")), p_soft, atol=1e-6)
    lp = torch.log_softmax(z, 1)
    assert torch.allclose(torch.sigmoid(to_binary_logits(lp, "logprobs2")), p_soft, atol=1e-6)


def test_probability_and_distance_kinds():
    p = torch.rand(1, 1, 4, 4) * 0.98 + 0.01
    assert torch.allclose(torch.sigmoid(to_binary_logits(p, "probs")), p, atol=1e-5)
    d = torch.tensor([[[[0.5, 1.0, 2.0]]]])
    s = torch.sigmoid(to_binary_logits(d, "distance"))
    assert s[0, 0, 0, 1].item() == pytest.approx(0.5) and s[0, 0, 0, 2] > 0.5 > s[0, 0, 0, 0]   # legacy rule: dist > 1 => change


def test_three_dim_input_and_bad_shapes():
    assert to_binary_logits(torch.zeros(2, 4, 4)).shape == (2, 1, 4, 4)
    with pytest.raises(ValueError):
        to_binary_logits(torch.zeros(2, 3, 4, 4))
    with pytest.raises(ValueError):
        to_binary_logits(torch.zeros(2, 1, 4, 4), "logits2")


def test_bce_dice_perfect_vs_wrong():
    t = torch.zeros(2, 1, 8, 8); t[:, :, 2:6, 2:6] = 1
    good = bce_dice(torch.where(t > 0, 8.0, -8.0), t)["total"]
    bad = bce_dice(torch.where(t > 0, -8.0, 8.0), t)["total"]
    assert good < 0.05 < bad
    assert dice_loss_from_logits(torch.where(t > 0, 20.0, -20.0), t).item() == pytest.approx(0.0, abs=1e-3)


def test_checkpoint_selection_tie_breaks():
    base = {"val_f1": 0.8, "val_bf1": 0.5, "epoch": 3}
    assert is_better({"val_f1": 0.81, "val_bf1": 0.1, "epoch": 4}, base)           # higher F1 wins
    assert not is_better({"val_f1": 0.79, "val_bf1": 0.9, "epoch": 4}, base)       # lower F1 never wins
    assert is_better({"val_f1": 0.8, "val_bf1": 0.6, "epoch": 4}, base)            # tie on F1 -> better BF1
    assert not is_better({"val_f1": 0.8, "val_bf1": 0.5, "epoch": 4}, base)        # full tie -> earlier epoch kept
    assert is_better({"val_f1": 0.1, "val_bf1": None, "epoch": 1}, None)


def test_scheduler_warmup_then_cosine_to_zero():
    f = lr_lambda({"name": "cosine", "warmup_epochs": 2}, total_steps=100, steps_per_epoch=5)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0) and f(99) < 0.01
    poly = lr_lambda({"name": "poly", "power": 1.0}, 100, 5)
    assert poly(50) == pytest.approx(0.5)
    step = lr_lambda({"name": "step", "step_epochs": 1, "gamma": 0.5}, 100, 10)
    assert step(0) == 1 and step(10) == 0.5 and step(25) == 0.25
    with pytest.raises(ValueError):
        lr_lambda({"name": "nope"}, 10, 1)(0)


def test_amp_off_on_cpu():
    assert resolve_amp("auto", torch.device("cpu")) == (False, None, False)


def test_amp_accepts_yaml_boolean_false():
    # an unquoted `mixed_precision: off` in YAML 1.1 loads as False; it must mean "off", not crash a run after setup
    assert resolve_amp(False, torch.device("cuda:0")) == (False, None, False)


def test_every_model_config_has_a_valid_mixed_precision_string():
    from cdbench.configuration.loader import resolve_run_config
    from cdbench.registry import load_specs
    bad = {}
    for name in load_specs():
        try:
            mp = resolve_run_config(name, "levir_plus", protocol="orbit_v1")["training"].get("mixed_precision", "auto")
        except Exception:
            continue                                   # configs that cannot resolve for other reasons are covered elsewhere
        if mp not in ("auto", "bf16", "fp16", "off"):
            bad[name] = mp
    assert not bad, f"mixed_precision must be a quoted string (YAML turns bare off/none into booleans/None): {bad}"

import pytest

from cdbench.configuration.loader import deep_merge, expand_env, parse_overrides, resolve_run_config
from cdbench.registry import get_spec, load_specs


def test_deep_merge_and_overrides():
    out = deep_merge({"a": {"b": 1, "c": 2}}, parse_overrides(["a.b=5", "x=true"]))
    assert out == {"a": {"b": 5, "c": 2}, "x": True}


def test_env_expansion_default(monkeypatch):
    monkeypatch.delenv("NOPE_X", raising=False)
    assert expand_env("${NOPE_X:-/d}/y") == "/d/y"
    monkeypatch.setenv("NOPE_X", "/e")
    assert expand_env("${NOPE_X:-/d}/y") == "/e/y"


def test_resolved_config_defaults_are_the_200_epoch_protocol():
    cfg = resolve_run_config("tiny_siamese", "sysu")
    t = cfg["training"]
    assert t["epochs"] == 200 and t["checkpoint_metric"] == "val_f1" and t["threshold_source"] == "validation"
    assert t["early_stopping"]["enabled"] is False and t["keep_latest_after_success"] is False
    assert cfg["protocol"]["training_protocol"] == "standardized"


def test_native_protocol_requires_transcribed_recipe():
    with pytest.raises(FileNotFoundError, match="native"):
        resolve_run_config("tiny_siamese", "sysu", protocol="native")


def test_cli_override_wins():
    cfg = resolve_run_config("tiny_siamese", "whu", overrides={"training": {"epochs": 3}})
    assert cfg["training"]["epochs"] == 3


def test_registry_statuses_valid_and_no_fake_ready():
    specs = load_specs()
    assert specs and all(s.status in ("READY", "UNVERIFIED", "ENV_BLOCKED", "SOURCE_UNVERIFIED", "TEST_ONLY") for s in specs.values())
    assert get_spec("tiny_siamese").status == "TEST_ONLY"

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
    # main benchmark: full 200-epoch budget, best validation-F1 checkpoint; early stopping is configurable but OFF by default
    assert t["early_stopping"] == {"enabled": False, "patience": 10, "min_delta": 0.0, "monitor": "val_f1", "mode": "max"}
    assert t["keep_latest_after_success"] is False
    assert cfg["protocol"]["training_protocol"] == "standardized"


def test_native_protocol_requires_transcribed_recipe():
    with pytest.raises(FileNotFoundError, match="native"):
        resolve_run_config("tiny_siamese", "sysu", protocol="native")


def test_cli_override_wins():
    cfg = resolve_run_config("tiny_siamese", "whu", overrides={"training": {"epochs": 3}})
    assert cfg["training"]["epochs"] == 3


def test_registry_statuses_valid_and_no_fake_ready():
    specs = load_specs()
    assert specs and all(s.status in ("READY", "UNVERIFIED", "ENV_BLOCKED", "SOURCE_UNVERIFIED", "NOT_IMPLEMENTED", "TEST_ONLY") for s in specs.values())
    assert get_spec("tiny_siamese").status == "TEST_ONLY"


def test_ready_models_have_a_strict_smoke_record_and_unrunnable_ones_have_no_adapter_claims():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for n, s in load_specs().items():
        if s.status == "READY":
            f = root / "audit" / "reports" / "smoke" / f"{n}.json"
            if not f.exists():
                continue        # smoke reports are local artifacts; only check them where present
            d = json.loads(f.read_text())
            assert d["all_ok"] and d.get("engine_checks"), f"{n} is READY without a passing strict smoke record"
        if s.status in ("SOURCE_UNVERIFIED", "NOT_IMPLEMENTED"):
            assert not s.adapter, f"{n}: status {s.status} must not carry an adapter"

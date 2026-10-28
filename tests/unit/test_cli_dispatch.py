import os
import sys
from types import SimpleNamespace

import pytest

from cdbench import cli


def _fake_envs(tmp_path):
    a = tmp_path / "envs" / "cdbench"; b = tmp_path / "envs" / "cdbench-mamba"
    for e in (a, b):
        (e / "bin").mkdir(parents=True)
    py = b / "bin" / "python"; py.write_text("#!/bin/sh\n"); py.chmod(0o755)
    return a, b


def test_dispatch_uses_sibling_env_interpreter_without_conda_activation(tmp_path, monkeypatch):
    a, b = _fake_envs(tmp_path)
    calls = []
    monkeypatch.setattr(sys, "prefix", str(a))
    monkeypatch.delenv("CONDA_DEFAULT_ENV", raising=False)
    monkeypatch.delenv("CDBENCH_NO_DISPATCH", raising=False)
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, env=None: calls.append((cmd, env)) or 0)
    with pytest.raises(SystemExit) as ex:
        cli._maybe_dispatch(SimpleNamespace(name="m", environment="cdbench-mamba"), ["train", "--model", "m"])
    assert ex.value.code == 0
    cmd, env = calls[0]
    assert cmd[0] == str(b / "bin" / "python") and cmd[1:3] == ["-m", "cdbench.cli"] and env["CDBENCH_NO_DISPATCH"] == "1"


def test_no_dispatch_when_already_in_right_env_or_disabled(tmp_path, monkeypatch):
    a, b = _fake_envs(tmp_path)
    monkeypatch.setattr(cli.subprocess, "call", lambda *a, **k: pytest.fail("must not dispatch"))
    monkeypatch.delenv("CONDA_DEFAULT_ENV", raising=False)
    monkeypatch.setattr(sys, "prefix", str(b))
    cli._maybe_dispatch(SimpleNamespace(name="m", environment="cdbench-mamba"), [])
    monkeypatch.setattr(sys, "prefix", str(a))
    monkeypatch.setenv("CDBENCH_NO_DISPATCH", "1")
    cli._maybe_dispatch(SimpleNamespace(name="m", environment="cdbench-mamba"), [])


def test_dataset_config_without_mask_encoding_is_accepted(synthetic):
    from cdbench.data.dataset import ChangeDetectionDataset
    from cdbench.engine.trainer import build_loaders
    from tests.conftest import make_cfg
    dcfg, ms, exp = synthetic
    d = {k: v for k, v in dcfg.items() if k != "mask_encoding"}      # dataset YAMLs do not define it; manifest rows carry it
    cfg = make_cfg(dcfg); cfg["dataset"] = d
    tr, va = build_loaders(cfg, ms)
    assert len(tr.dataset) > 0 and len(va.dataset) > 0

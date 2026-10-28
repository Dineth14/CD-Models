"""Adapters for Mamba change-detection models whose upstream code is kept untouched in the legacy checkout.

These need the ``cdbench-mamba`` environment (mamba_ssm / selective_scan CUDA kernels).  Upstream model
classes and upstream losses are imported from source; nothing is re-implemented, so the architecture and
the original objective are the real ones.

  CDMambaAdapter   CDMamba (CDMamba/models/CDMamba.py)    2-channel logits, upstream ``ce_dice`` loss
  RSMCDAdapter     RSM-CD  (RSM-CD/change_detection_mamba) 1-channel logits, upstream dice+BCE loss
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cdbench.utils.paths import legacy_root

from .base import BCDModelAdapter


def _root() -> Path:
    r = legacy_root()
    if r is None:
        raise RuntimeError("legacy CD-Models checkout not found; set CDBENCH_LEGACY_ROOT")
    return r


def _load_file(unique_name: str, path: Path):
    """Import one upstream file under a private module name (avoids clashes with other repos' `utils`/`models`)."""
    spec = importlib.util.spec_from_file_location(unique_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _upstream_packages(repo: Path, prefixes=("models",)):
    """Make `import models.*` resolve to ``repo/models`` for the duration, then restore sys.modules/sys.path."""
    saved_path = list(sys.path)
    saved_mods = {n: sys.modules.pop(n) for n in list(sys.modules) if any(n == p or n.startswith(p + ".") for p in prefixes)}
    sys.path.insert(0, str(repo))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for n in [n for n in sys.modules if any(n == p or n.startswith(p + ".") for p in prefixes)]:
            del sys.modules[n]
        sys.modules.update(saved_mods)
        importlib.invalidate_caches()


class CDMambaAdapter(BCDModelAdapter):
    """CDMamba (Zhang et al.).  Architecture arguments follow the upstream LEVIR/WHU configs
    (CDMamba/config/*/*.json: AGLGF, SRCM up-mode, init_filters 16, stage 2, 2 classes)."""
    output_kind = "logits2"

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self._loss_fn = None

    def build_model(self, config: dict) -> nn.Module:
        repo = _root() / "CDMamba"
        arch = dict(self.model_cfg.get("arch", {}))
        with _upstream_packages(repo):
            mod = importlib.import_module("models.CDMamba")
            self._loss_fn = importlib.import_module("models.loss").ce_dice
            kw = dict(spatial_dims=2, in_channels=3, out_channels=2, init_filters=16, norm=("GROUP", {"num_groups": 8}),
                      mode="AGLGF", conv_mode="orignal_dinner", local_query_model="orignal_dinner", stage=2,
                      mamba_act="relu", up_mode="SRCM", up_conv_mode="deepwise", blocks_down=(1, 2, 2, 4),
                      blocks_up=(1, 1, 1), resdiual=False, diff_abs="later")
            kw.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in arch.items()})
            return mod.CDMamba(**kw)

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs[-1] if isinstance(outputs, (list, tuple)) else outputs

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        if self._loss_fn is None:
            with _upstream_packages(_root() / "CDMamba"):
                self._loss_fn = importlib.import_module("models.loss").ce_dice
        lbl = target.squeeze(1).long()
        outs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
        total = sum(self._loss_fn(o, lbl) for o in outs) / len(outs)
        return {"total": total}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "cdmamba", "source": self.model_cfg.get("source", {}),
                "loss": "upstream CDMamba/models/loss.py:ce_dice (0.5 CE + 0.5 Dice)"}


class RSMCDAdapter(BCDModelAdapter):
    """RSM-CD (RS-Mamba change detection).  Hyper-parameters from RSM-CD/change_detection_mamba/utils/path_hyperparameter.py."""
    output_kind = "logits"

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self._loss_fn = None

    def _loss(self):
        if self._loss_fn is None:
            m = _load_file("cdbench_rsm_cd_losses", _root() / "RSM-CD" / "change_detection_mamba" / "utils" / "losses.py")
            self._loss_fn = m.FCCDN_loss_without_seg
        return self._loss_fn

    def build_model(self, config: dict) -> nn.Module:
        arch = dict(self.model_cfg.get("arch", {}))
        mod = _load_file("cdbench_rs_mamba_cd", _root() / "RSM-CD" / "change_detection_mamba" / "rs_mamba_cd.py")
        kw = dict(dims=96, depths=[2, 2, 9, 2], ssm_d_state=16, ssm_dt_rank="auto", ssm_ratio=2.0, mlp_ratio=4.0,
                  downsample_version="v3", patchembed_version="v2")
        kw.update(arch)
        return mod.RSM_CD(**kw)

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        total, dice, focal = self._loss()(outputs, target)
        return {"total": total, "dice": dice.detach(), "bce": focal.detach()}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "rsm_cd", "source": self.model_cfg.get("source", {}),
                "loss": "upstream utils/losses.py:FCCDN_loss_without_seg (soft-dice + BCE)"}

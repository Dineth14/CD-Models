"""Bridge from the legacy CD-Models adapter layer to the cdbench adapter protocol.

The legacy checkout (read-only, found via ``CDBENCH_LEGACY_ROOT`` or ``../CD-Models``) keeps its
upstream sources and its per-model adapters, which already preserve each architecture's original
loss.  This bridge changes none of that: it wraps ``utils.model_adapters.get_model_adapter(name)``
and re-exposes it through the universal interface:

  forward()                -> legacy forward (upstream model untouched)
  compute_loss()           -> legacy loss, key ``loss`` re-labelled ``total``; extra terms kept
  get_prediction_logits()  -> legacy ``normalize_output(...).metric_tensor`` (the tensor the legacy
                              evaluator used) converted to [B,1,H,W] logits with the model's
                              declared ``output_kind`` (explicit in configs/models/**.yaml).
"""
from __future__ import annotations

import contextlib
import importlib
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cdbench.configuration.loader import load_yaml
from cdbench.utils.paths import legacy_root

from .base import BCDModelAdapter


class LegacyBridge(BCDModelAdapter):
    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self.name = model_cfg["legacy_name"]
        self.output_kind = model_cfg["output_kind"]
        self._legacy = None
        self._hw = (256, 256)
        self._ds_cfg = {"img_size": 256, "eval": {"threshold": 0.5}}

    def _load(self):
        if self._legacy is None:
            root = legacy_root()
            if root is None:
                raise RuntimeError("legacy CD-Models checkout not found; set CDBENCH_LEGACY_ROOT")
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            import importlib
            ma = importlib.import_module("utils.model_adapters")
            self._isolate_upstream_imports(ma, root)
            self._legacy = ma.get_model_adapter(self.name)
            if type(self._legacy).__name__ == "UnsupportedAdapter":
                raise RuntimeError(f"legacy adapter for '{self.name}' unavailable: {self._legacy.notes_or_failure_reason}")
            self._legacy_root = root
        return self._legacy

    @staticmethod
    def _isolate_upstream_imports(ma, root: Path) -> None:
        """The legacy checkout owns a regular `models/` package (edgerefnet, egpnet). A regular package later on
        sys.path beats the namespace-style `models/` dirs of upstream repos, so `import models.HANet` fails.
        Hide the legacy root from sys.path while an upstream repo import context is active."""
        if getattr(ma, "_cdbench_isolated", False):
            return
        orig = ma.repo_import_context

        @contextlib.contextmanager
        def isolated(repo):
            hidden = [p for p in sys.path if p and Path(p).resolve() == root.resolve()]
            for p in hidden:
                sys.path.remove(p)
            importlib.invalidate_caches()
            try:
                with orig(repo):
                    yield
            finally:
                for p in hidden:
                    if p not in sys.path:
                        sys.path.insert(0, p)
                importlib.invalidate_caches()

        ma.repo_import_context = isolated
        ma._cdbench_isolated = True

    def _legacy_model_config(self) -> dict:
        p = self._legacy_root / "configs" / "models" / f"{self.name}.yaml"
        base = load_yaml(p) if p.exists() else {"name": self.name}
        return {**base, **self.model_cfg.get("legacy_overrides", {})}   # e.g. vmamba_variant: tiny

    def build_model(self, config: dict) -> nn.Module:
        leg = self._load()
        size = config.get("training", {}).get("input_size", [256, 256])
        self._hw = tuple(size)
        self._ds_cfg = {"img_size": size[0], "eval": {"threshold": 0.5}}
        model = leg.build_model(self._legacy_model_config(), self._ds_cfg, torch.device("cpu"))
        ep = self.model_cfg.get("encoder_pretrained")
        if ep:   # pretrained encoder weights read in place from the legacy checkout (never moved / modified)
            path = (self._legacy_root / ep) if not Path(ep).is_absolute() else Path(ep)
            if not path.exists():
                raise FileNotFoundError(f"encoder_pretrained weights not found: {path}")
            if not hasattr(model, "encoder") or not hasattr(model.encoder, "load_pretrained"):
                raise RuntimeError("encoder_pretrained set but model.encoder.load_pretrained is unavailable")
            model.encoder.load_pretrained(str(path))
            self.pretrained_loaded = str(path)
        return model

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        self._hw = tuple(image_t1.shape[-2:])
        return self._load().forward(model, (image_t1, image_t2, None, None), image_t1.device)

    def get_prediction_logits(self, outputs: Any) -> torch.Tensor:
        ch = self.model_cfg.get("train_final_channel")
        pred = outputs if isinstance(outputs, torch.Tensor) else None
        if ch is not None and pred is not None and pred.ndim == 4 and pred.shape[1] > 1:
            return pred[:, ch:ch + 1]  # deep-supervision train output: channel `ch` is the final logit
        return super().get_prediction_logits(outputs)

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        fake = torch.zeros(1, 1, *self._hw)
        return self._load().normalize_output(outputs, (None, None, fake, None), self._ds_cfg).metric_tensor

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        res = self._load().compute_loss(outputs, (None, None, target, None), self._legacy_model_config(), self._ds_cfg, target.device)
        out = {"total": res["loss"]}
        out.update({k: v for k, v in res.items() if k != "loss"})
        return out

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": self.name, "wraps": "legacy utils.model_adapters",
                "source": self.model_cfg.get("source", {}), "paper": self.model_cfg.get("paper", {})}

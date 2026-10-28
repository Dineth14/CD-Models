"""CD-Lamba adapter (Wang et al., "CD-Lamba: Boosting Remote Sensing Change Detection via a Cross-Temporal Locally
Adaptive State Space Model", arXiv 2501.15455, JSTARS 2025) -- https://github.com/xwmaxwma/rschange

Upstream architecture and loss are imported from the UNTOUCHED pinned clone ``third_party/src_mamba/rschange``
(commit a3bc6ffc99d74c7a6a92a69f9471af2293dbff2a; override with ``CDBENCH_CDLAMBA_SRC``).  Nothing is re-implemented
except the 8-line container that upstream calls ``myModel`` (``rscd/models/build_model.py``: ``backbone`` + ``decoderhead``,
same attribute names, so upstream state-dict keys match), because that file's imports pull in every other method of the
rschange toolbox.

Upstream config ``configs/cdlamba.py``:
    backbone    cdlamba(channels=[64,128,192,256])      SeaFormer-L encoder (ImageNet cls weights) + 20 cross-temporal SS2D
                                                        (CD-Lamba "CTLA-SSM") blocks; returns the concatenated multi-scale
                                                        feature difference [B, 640, H/4, W/4]
    decoderhead changedetector(in_channel=640)          2 x 1x1-MLP + depthwise-separable conv, x4 bilinear upsample -> [B,2,H,W]
    loss        myLoss(FocalLoss(gamma=0, alpha=None), dice_loss(eps=1e-7); weights 0.5 / 0.5)   (upstream: CE-equivalent + soft dice)
    prediction  argmax over the 2 class logits  ==  (z_change - z_nochange > 0)  == softmax p(change) > 0.5

Deviations from "run upstream as is" (none changes architecture or loss values):
  * ``SeaFormer_L(pretrained=True)`` is hard-wired upstream to a relative path that does not exist in the repo.  The
    imported ``SeaFormer_L`` is wrapped so the SAME ``torch.load(...)['state_dict']`` / ``load_state_dict`` happens from the
    path given by the model-YAML key ``encoder_pretrained`` (error if set but missing; ``null`` -> random init, recorded
    in the run metadata).
  * Upstream sets ``cudnn.benchmark = deterministic = True`` at import; the engine's own cudnn settings are restored.
  * Upstream calls ``.cuda()`` / ``torch.eye(..).cuda()`` inside the model/loss; this works on any visible GPU because the
    calls are wrapped in ``torch.cuda.device(<input device>)``.  The model is GPU-only (Triton / selective-scan kernels).
  * Logits are cast to fp32 before the loss (upstream trains in fp32).
  * Eval-mode forwards run under a fixed RNG seed (``eval_noise_seed``, default 0; null = upstream behaviour) because the
    upstream blocks inject Gumbel noise at inference too, which makes repeated evaluation of one checkpoint differ.
Input normalisation: upstream ``A.Normalize()`` defaults == ImageNet mean/std on 0..255 images == what the engine feeds.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cdbench.utils.paths import repo_root

from .base import BCDModelAdapter

UPSTREAM_COMMIT = "a3bc6ffc99d74c7a6a92a69f9471af2293dbff2a"
_UP: dict[str, Any] = {}
_ENC = {"path": None}   # encoder weight path consumed by the wrapped SeaFormer_L during build_model


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_CDLAMBA_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "rschange"   # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_mamba" / "rschange"


def _stub(name: str, path: Path) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__path__ = [str(path)]          # namespace-like package: skips upstream __init__.py (which imports every method)
    m.__package__ = name
    sys.modules[name] = m
    return m


@contextlib.contextmanager
def _upstream_namespace(src: Path):
    """Make ``rscd.*`` resolve to the clone WITHOUT running its package __init__ files; restore sys.modules afterwards."""
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if n == "rscd" or n.startswith("rscd.")}
    flags = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, sys.dont_write_bytecode)
    sys.dont_write_bytecode = True    # never write .pyc into the (read-only by policy) clone
    try:
        base = src / "rscd"
        _stub("rscd", base)
        _stub("rscd.models", base / "models")
        _stub("rscd.models.backbones", base / "models" / "backbones")
        _stub("rscd.models.decoderheads", base / "models" / "decoderheads")
        _stub("rscd.losses", base / "losses")
        importlib.invalidate_caches()
        yield
    finally:
        for n in [n for n in sys.modules if n == "rscd" or n.startswith("rscd.")]:
            del sys.modules[n]
        sys.modules.update(saved)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, sys.dont_write_bytecode = flags
        importlib.invalidate_caches()


def _import_upstream() -> dict[str, Any]:
    if _UP:
        return _UP
    src = source_dir()
    if not (src / "rscd" / "models" / "backbones" / "cdlamba.py").exists():
        raise FileNotFoundError(f"CD-Lamba source not found at {src} (clone https://github.com/xwmaxwma/rschange at {UPSTREAM_COMMIT})")
    with _upstream_namespace(src):
        sf = importlib.import_module("rscd.models.backbones.seaformer_vmanba")
        orig = sf.SeaFormer_L

        def SeaFormer_L(pretrained=False, weights=None, **kw):
            model = orig(pretrained=False, **kw)
            if pretrained and _ENC["path"]:
                import argparse   # the checkpoint pickles an argparse.Namespace (training args) next to the tensors
                with torch.serialization.safe_globals([argparse.Namespace]):   # weights_only=True stays on (torch>=2.6 default)
                    ck = torch.load(_ENC["path"], map_location="cpu")
                model.load_state_dict(ck["state_dict"])               # strict, as upstream
            return model

        sf.SeaFormer_L = SeaFormer_L          # cdlamba.py does `from ...seaformer_vmanba import SeaFormer_L` after this
        _UP["backbone_cls"] = importlib.import_module("rscd.models.backbones.cdlamba").cdlamba
        _UP["head_cls"] = importlib.import_module("rscd.models.decoderheads.detector").changedetector
        _UP["loss_func"] = importlib.import_module("rscd.losses.loss_func")
    return _UP


class CDLambaNet(nn.Module):
    """Structure-identical to upstream ``rscd.models.build_model.myModel`` (backbone -> decoderhead)."""

    def __init__(self, backbone: nn.Module, decoderhead: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.decoderhead = decoderhead

    def forward(self, x1, x2):
        return self.decoderhead(self.backbone(x1, x2))


class CDLambaAdapter(BCDModelAdapter):
    output_kind = "logits2"
    native_threshold = 0.5   # upstream decision rule: argmax over 2 classes == p(change) > 0.5

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self._loss_mods = None
        self.pretrained_loaded: str | None = None

    # ------------------------------------------------------------------ model
    def _encoder_path(self) -> Path | None:
        ep = self.model_cfg.get("encoder_pretrained")
        if not ep:
            return None
        p = Path(os.path.expandvars(str(ep)))
        return p if p.is_absolute() else repo_root() / p

    def build_model(self, config: dict) -> nn.Module:
        arch = dict(self.model_cfg.get("arch", {}))
        channels = list(arch.get("channels", [64, 128, 192, 256]))
        path = self._encoder_path()
        if path is not None and not path.exists():
            raise FileNotFoundError(f"encoder_pretrained weights not found: {path} (see pretrained/registry.yaml / "
                                    "audit/reports/mamba_integration/cd_lamba.md); set encoder_pretrained: null for random init")
        up = _import_upstream()
        _ENC["path"] = str(path) if path else None
        dev = torch.cuda.current_device() if torch.cuda.is_available() else None
        if dev is None:
            raise RuntimeError("CD-Lamba needs CUDA (upstream builds SS2D blocks with .cuda(); Triton / selective-scan kernels)")
        try:
            with torch.cuda.device(dev):
                backbone = up["backbone_cls"](channels=channels)
        finally:
            _ENC["path"] = None
        head = up["head_cls"](in_channel=int(arch.get("head_in_channel", sum(channels))))
        self.pretrained_loaded = str(path) if path else None
        return CDLambaNet(backbone, head)

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        """Plain ``model(x1, x2)`` in train mode.  In eval mode the forward is wrapped in a fixed RNG seed: the upstream SS2D
        blocks of stages 0/1 draw fresh Gumbel noise (``my_gumbel_softmax``: ``torch.rand_like``) on EVERY forward, also at
        inference, so unseeded evaluation of a fixed checkpoint is not reproducible.  ``eval_noise_seed: null`` in the model
        YAML restores the upstream (unseeded) behaviour.  Training forwards are never touched."""
        seed = self.model_cfg.get("eval_noise_seed", 0)
        if model.training or seed is None:
            return model(image_t1, image_t2)
        devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(int(seed))
            return model(image_t1, image_t2)

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs                    # [B, 2, H, W] class logits; no auxiliary outputs upstream

    # ------------------------------------------------------------------- loss
    def _loss_parts(self):
        if self._loss_mods is None:
            lf = _import_upstream()["loss_func"]
            lc = self.model_cfg.get("loss_config", {})
            fk = dict(gamma=0, alpha=None)
            fk.update(lc.get("FocalLoss", {}))
            dk = dict(eps=1e-7)
            dk.update(lc.get("dice_loss", {}))
            self._loss_mods = (lf.FocalLoss(**fk), lf.dice_loss(**dk), list(lc.get("loss_weight", [0.5, 0.5])))
        return self._loss_mods

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        """Upstream ``myLoss``: 0.5 * FocalLoss(gamma=0, alpha=None) + 0.5 * dice_loss(eps=1e-7), on ``[B,2,H,W]`` logits and
        a ``[B,H,W]`` long mask (target ``[B,1,H,W]`` float from the engine is converted)."""
        focal, dice, w = self._loss_parts()
        logits = outputs.float()
        mask = target.squeeze(1).long()
        with torch.autocast(logits.device.type, enabled=False), torch.cuda.device(logits.device):   # upstream .cuda() -> this device
            lf = focal(logits, mask)
            ld = dice(logits, mask)
        total = 0
        total = total + lf * w[0]         # same accumulation order as upstream myLoss.forward
        total = total + ld * w[1]
        return {"total": total, "focal": lf.detach(), "dice": ld.detach()}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "cd_lamba", "source": self.model_cfg.get("source", {}),
                "upstream_commit": UPSTREAM_COMMIT, "encoder_pretrained": self.pretrained_loaded,
                "loss": "upstream rscd/losses/loss_func.py: 0.5*FocalLoss(gamma=0,alpha=None) + 0.5*dice_loss(eps=1e-7)"}

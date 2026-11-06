"""M-CD adapter (Paranjape, de Melo, Patel: "A Mamba-based Siamese Network for Remote Sensing Change Detection",
arXiv 2407.06839) -- https://github.com/JayParanjape/M-CD, pinned commit 436657b797677e6ae82cd8826bb6463d47dd35a6.

Architecture (upstream ``models/builder.py:EncoderDecoder``): dual (Siamese) VMamba encoder with cross-Mamba fusion blocks
(``models/encoders/dual_vmamba.py``, backbone names ``sigma_tiny|small|base``) and the ``MambaDecoder``; two-class logits.
This adapter changes nothing in the upstream tree; deviations from running upstream's ``train.py`` unmodified:

 1. Only ``models/builder.py:EncoderDecoder`` and the modules it imports are used.  No upstream training/evaluation/data code
    (``train.py``, ``eval.py``, ``engine.Engine``, ``dataloader``) is imported: data, optimiser, schedule, metrics come from cdbench.
 2. Upstream hard-codes the encoder weights as a path relative to the working directory
    (``pretrained/vmamba/vssm<size>_..._ckpt_epoch_N.pth``) and **swallows every loading error with a print**
    (``Backbone_VSSM.load_pretrained``), i.e. a missing or unreadable file silently trains from random weights.  This adapter
    resolves the file from ``encoder_pretrained`` (repo-relative or absolute, ``${VAR:-default}`` allowed), exposes it to upstream under the
    expected relative name through a temporary directory, and then VERIFIES that the checkpoint tensors really are in the model; it
    raises otherwise.  ``encoder_pretrained: null`` requests random initialisation explicitly (recorded in the metadata).
 3. Upstream imports ``deepspeed.profiling.flops_profiler.FlopsProfiler`` at module level (used only in a ``__main__`` block).  If
    deepspeed is not installed an inert stand-in is registered for the duration of the import only.
 4. Upstream's own package names (``models``, ``utils``, ``engine``) are generic: they are imported under a scoped ``sys.path`` /
    ``sys.modules`` swap and restored afterwards, so they cannot shadow or be shadowed by other repositories.
 5. Loss: ``nn.CrossEntropyLoss(reduction="mean")`` on the two-class logits, exactly upstream's criterion; labels are {0,1}
    (upstream binarises with ``gt > 124``).  Prediction: argmax over the two classes (= p(change) > 0.5).
 6. Input normalisation: upstream ``norm_mean/norm_std`` = ImageNet mean/std on 0..1 pixels, the same numbers the engine feeds.
 7. Precision: upstream's ``train.py`` has no autocast (fp32).  The model YAML sets ``mixed_precision: "off"``: bf16 autocast + AdamW broke
    another Mamba model in this repository (CD-Lamba), so the safe default is the upstream one.
 8. Optimiser: upstream uses AdamW with decay/no-decay parameter groups, lr 6e-5 and a warm-up poly schedule; the standardized
    protocol uses the shared AdamW recipe.  The native recipe is NOT transcribed (``native_protocol.available: false``).
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdbench.configuration.loader import expand_env
from cdbench.utils.paths import repo_root

from .base import BCDModelAdapter

UPSTREAM_COMMIT = "436657b797677e6ae82cd8826bb6463d47dd35a6"
#: backbone -> (weight file name expected by upstream, encoder channels)
BACKBONES = {
    "sigma_tiny": ("vssmtiny_dp01_ckpt_epoch_292.pth", [96, 192, 384, 768]),
    "sigma_small": ("vssmsmall_dp03_ckpt_epoch_238.pth", [96, 192, 384, 768]),
    "sigma_base": ("vssmbase_dp06_ckpt_epoch_241.pth", [128, 256, 512, 1024]),
}
#: share of the checkpoint's (non-classifier) tensors that must be present, equal, in the built backbone
MIN_PRETRAINED_COVERAGE = 0.98
_UPSTREAM_PREFIXES = ("models", "utils", "engine")


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_MCD_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "M-CD"          # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_mamba" / "M-CD"


@contextlib.contextmanager
def _upstream_import_scope(src: Path):
    """Make upstream's ``models`` / ``utils`` / ``engine`` resolve to ``src`` (and a deepspeed stand-in if needed) for the duration."""
    saved_mods = {n: sys.modules.pop(n) for n in list(sys.modules) if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)}
    saved_path, saved_flag = list(sys.path), sys.dont_write_bytecode
    added: list[str] = []
    try:
        importlib.import_module("deepspeed.profiling.flops_profiler")
    except Exception:
        class FlopsProfiler:                                                                  # never used outside upstream's __main__ block
            def __init__(self, *a, **k):
                raise RuntimeError("deepspeed is not installed; upstream FlopsProfiler is unavailable")
        for name in ("deepspeed", "deepspeed.profiling", "deepspeed.profiling.flops_profiler"):
            sys.modules.pop(name, None)
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
            added.append(name)
        sys.modules["deepspeed.profiling.flops_profiler"].FlopsProfiler = FlopsProfiler
    sys.path.insert(0, str(src))
    sys.dont_write_bytecode = True                                                           # never write .pyc into the clone
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for n in [n for n in sys.modules if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)]:
            del sys.modules[n]
        sys.modules.update(saved_mods)
        for n in added:
            sys.modules.pop(n, None)
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_flag
        importlib.invalidate_caches()


def verify_pretrained_loaded(backbone_state: dict, checkpoint_state: dict, min_coverage: float = MIN_PRETRAINED_COVERAGE) -> dict:
    """Upstream swallows loading errors.  Count the checkpoint tensors (classifier head excluded) that are present, same shape and
    bit-identical in the built backbone; raise when too few."""
    keys = [k for k in checkpoint_state if not k.startswith("classifier")]
    equal = sum(1 for k in keys if k in backbone_state and tuple(backbone_state[k].shape) == tuple(checkpoint_state[k].shape)
                and torch.equal(backbone_state[k].detach().cpu(), checkpoint_state[k].detach().cpu()))
    coverage = equal / max(1, len(keys))
    if coverage < min_coverage:
        raise RuntimeError(f"M-CD encoder weights are NOT in the model: only {equal}/{len(keys)} checkpoint tensors match "
                           f"({coverage:.1%} < {min_coverage:.0%}); upstream would silently train from random initialisation")
    return {"matched_tensors": equal, "checkpoint_tensors": len(keys), "coverage": coverage}


class MCDAdapter(BCDModelAdapter):
    output_kind = "logits2"
    native_threshold = 0.5      # upstream decision rule: argmax over the 2 classes

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self.pretrained_info: dict | None = None

    # ------------------------------------------------------------------ model
    def _backbone_name(self) -> str:
        name = dict(self.model_cfg.get("arch", {})).get("backbone", "sigma_small")
        if name not in BACKBONES:
            raise ValueError(f"M-CD backbone must be one of {sorted(BACKBONES)}, got {name!r}")
        return name

    def _encoder_path(self) -> Path | None:
        ep = self.model_cfg.get("encoder_pretrained")
        if not ep:
            return None
        p = Path(expand_env(str(ep)))
        return p if p.is_absolute() else repo_root() / p

    def build_model(self, config: dict) -> nn.Module:
        name = self._backbone_name()
        fname, channels = BACKBONES[name]
        src = source_dir()
        if not (src / "models" / "builder.py").exists():
            raise FileNotFoundError(f"M-CD source not found at {src} (clone https://github.com/JayParanjape/M-CD at {UPSTREAM_COMMIT})")
        weights = self._encoder_path()
        if weights is not None and not weights.exists():
            raise FileNotFoundError(f"encoder_pretrained weights not found: {weights}; set encoder_pretrained: null for an explicit random initialisation")
        h, w = (config.get("training", {}).get("input_size") or [256, 256])
        arch = dict(self.model_cfg.get("arch", {}))
        cfg = SimpleNamespace(backbone=name, decoder="MambaDecoder", decoder_embed_dim=int(arch.get("decoder_embed_dim", 512)),
                              num_classes=2, image_height=int(h), image_width=int(w), bn_eps=1e-3, bn_momentum=0.1, pretrained_model=None)
        cwd = os.getcwd()
        with _upstream_import_scope(src), tempfile.TemporaryDirectory(prefix="mcd_pretrained_") as tmp:
            if weights is not None:                                   # upstream opens 'pretrained/vmamba/<file>' relative to the cwd
                (Path(tmp) / "pretrained" / "vmamba").mkdir(parents=True)
                (Path(tmp) / "pretrained" / "vmamba" / fname).symlink_to(weights.resolve())
            builder = importlib.import_module("models.builder")
            os.chdir(tmp)
            try:
                model = builder.EncoderDecoder(cfg=cfg, criterion=nn.CrossEntropyLoss(reduction="mean"), norm_layer=nn.BatchNorm2d)
            finally:
                os.chdir(cwd)
        if weights is not None:
            ck = torch.load(weights, map_location="cpu", weights_only=True)
            state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            self.pretrained_info = {"path": str(weights), "file": fname, **verify_pretrained_loaded(model.backbone.vssm.state_dict(), state)}
        else:
            self.pretrained_info = None
        return model

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs                        # [B, 2, H, W] class logits (deep supervision is off in upstream's M-CD configs)

    # ------------------------------------------------------------------- loss
    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        """Upstream criterion: ``nn.CrossEntropyLoss(reduction='mean')`` on [B,2,H,W] logits and a [B,H,W] long mask."""
        return {"total": F.cross_entropy(outputs.float(), target.squeeze(1).long())}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "m_cd", "source": self.model_cfg.get("source", {}), "upstream_commit": UPSTREAM_COMMIT,
                "backbone": self._backbone_name(), "encoder_pretrained": self.pretrained_info,
                "loss": "upstream train.py: nn.CrossEntropyLoss(reduction='mean')"}

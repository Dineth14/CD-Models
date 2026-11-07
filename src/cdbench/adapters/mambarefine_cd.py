"""MambaRefine-CD adapter (Dineth Perera et al., MERCon 2026) -- https://github.com/Dineth14/MambaRefine-CD, pinned commit
11f58b6822edb3691ea2d4dc51af9873d2cd48fa.

Architecture (upstream ``src/models/mambarefine_cd.py:MambaRefineCD``): one shared MambaVision encoder applied to both dates, a temporal difference
(``abs_signed``: |F_b-F_a| concatenated with F_b-F_a), four D-RBI blocks (region / boundary features), an ARF-FPN region decoder and a bounded boundary
residual refinement.  The forward returns ``logits`` (final), ``main_logits``, ``boundary_logits`` and ``residual``; every logit map is single-channel.
The model, decoder and loss classes are the UPSTREAM classes, imported unmodified from the clone; this adapter changes nothing in the upstream tree.

Deviations from running upstream's ``train.py`` (all deliberate and recorded):

 1. **Encoder wrapper.**  Upstream's ``MambaVisionAdapter`` imports ``mvcd.model.MambaVisionFeatureExtractor`` from a sibling project
    (``MambaVision_experiments`` / ``MambaVisionCD``) that is NOT part of the repository and does not exist on this server.  It is re-implemented here
    (``MambaVisionPyramid``) on NVIDIA's official ``mamba_vision.py`` (``nvidia/MambaVision-S-1K``, pinned revision): the four stage outputs taken BEFORE
    each stage's down-sampling (channels 96/192/384/768 at strides 4/8/16/32), captured with forward hooks so no NVIDIA code is copied or edited.  The
    original wrapper's exact feature selection could not be inspected; if it differed, results are not guaranteed to match the paper.  The classifier
    head, final BatchNorm and pooling are removed (never used by the change detector); ``drop_path_rate`` stays at NVIDIA's S configuration (0.2).
 2. **Pretrained weights** are the official MambaVision-S ImageNet-1K ``model.safetensors`` (path from ``encoder_pretrained``).  Upstream/NVIDIA load them
    with ``strict=False``; here every encoder tensor must be present with the right shape (only the classifier head, final norm and
    ``num_batches_tracked`` counters may be absent) and the loaded tensors are verified bit-identical to the file; otherwise the build raises.
    ``encoder_pretrained: null`` requests an explicit random initialisation (recorded in the metadata).
 3. Only the model / loss modules are used.  Upstream's trainer, dataset, transforms, evaluator, checkpoint code and config loader (``easydict``) are not
    imported: data, optimiser, schedule, thresholds and metrics come from cdbench.  Upstream's DSIFN split (3153/3152) differs from ``orbit_v1``.
 4. Upstream's generic top-level package name ``src`` is imported under a scoped ``sys.path`` / ``sys.modules`` swap and restored afterwards.
 5. Loss: upstream ``ComputeLoss`` (BCE + Dice on the final logits, 0.2 x (BCE + Dice) on ``main_logits``, 0.2 x (BCE + Dice) on ``boundary_logits`` against the
    SAME region mask, 0.02 x mean|residual|) with upstream's default weights (``loss:`` block of the model YAML).
 6. Precision: upstream trains with fp16 autocast + GradScaler and gradient clipping 1.0 (set in the model YAML).  A Mamba model trained with bf16 + AdamW
    collapsed in this repository (CD-Lamba), so watch the first epochs of a run; if the validation F1 freezes, rerun with ``--set training.mixed_precision=off``.
 7. Optimiser / schedule: upstream AdamW lr 1e-4, weight decay 0.01 on all parameters, cosine decay with 1000 warm-up iterations over 50,000 iterations at
    batch 8.  The standardized protocol uses the shared recipe; the iteration schedule translated to epochs is in ``scripts/native_iterations_to_epochs.py``.
 8. Prediction: sigmoid of the final logits against a validation-selected threshold (upstream sweeps 0.05..0.95 on validation) -- the shared cdbench policy.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from cdbench.utils.paths import repo_root
from cdbench.configuration.loader import expand_env

from .base import BCDModelAdapter

UPSTREAM_COMMIT = "11f58b6822edb3691ea2d4dc51af9873d2cd48fa"
MAMBAVISION_REVISION = "e4f9ea93877fba6f1e2d231fd0f0a391368ad895"
_UPSTREAM_PREFIXES = ("src",)
#: NVIDIA's MambaVision-S configuration (``mamba_vision_S`` in mamba_vision.py)
MV_S = dict(depths=[3, 3, 7, 5], num_heads=[2, 4, 8, 16], window_size=[8, 8, 14, 7], dim=96, in_dim=64, mlp_ratio=4, resolution=224, drop_path_rate=0.2)
MV_S_CHANNELS = [96, 192, 384, 768]
#: keys of the ImageNet checkpoint that the change detector does not use
UNUSED_PREFIXES = ("head.", "norm.")
LOSS_DEFAULTS = {"bce_weight": 1.0, "dice_weight": 1.0, "aux_weight": 0.2, "boundary_weight": 0.2, "residual_reg_weight": 0.02}


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_MRCD_SRC")
    return Path(env) if env else repo_root() / "third_party" / "src_mamba" / "MambaRefine-CD"


def mambavision_source() -> Path:
    env = os.environ.get("CDBENCH_MAMBAVISION_SRC")
    return Path(env) if env else repo_root() / "third_party" / "src_mamba" / "MambaVision-S-1K" / "mamba_vision.py"


@contextlib.contextmanager
def _upstream_import_scope(src: Path):
    saved_mods = {n: sys.modules.pop(n) for n in list(sys.modules) if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)}
    saved_path, saved_flag = list(sys.path), sys.dont_write_bytecode
    sys.path.insert(0, str(src))
    sys.dont_write_bytecode = True                                   # never write .pyc into the clone
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for n in [n for n in sys.modules if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)]:
            del sys.modules[n]
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_flag
        importlib.invalidate_caches()


def _load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


class MambaVisionPyramid(nn.Module):
    """Four pre-downsampling stage outputs of NVIDIA's MambaVision (see the module docstring, deviation 1)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.out_channels = list(MV_S_CHANNELS)
        self._feats: list[torch.Tensor] = []
        for i, level in enumerate(net.levels):
            if level.downsample is not None:
                level.downsample.register_forward_pre_hook(lambda m, inp: self._feats.append(inp[0]))
            else:
                level.register_forward_hook(lambda m, inp, out: self._feats.append(out))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        self._feats = []
        x = self.net.patch_embed(x)
        for level in self.net.levels:
            x = level(x)
        feats, self._feats = self._feats, []
        return feats


def verify_encoder_weights(net_state: dict, ckpt_state: dict) -> dict:
    """Every encoder tensor must come from the file, identical.  Only the classifier head / final norm / BN counters may be absent from the model side."""
    miss = [k for k in net_state if k not in ckpt_state and not k.endswith("num_batches_tracked")]
    bad_shape = [k for k in net_state if k in ckpt_state and tuple(net_state[k].shape) != tuple(ckpt_state[k].shape)]
    if miss or bad_shape:
        raise RuntimeError(f"MambaVision weights do not fit the encoder: {len(miss)} missing (e.g. {miss[:3]}), {len(bad_shape)} shape mismatches (e.g. {bad_shape[:3]})")
    equal = sum(1 for k in net_state if k in ckpt_state and torch.equal(net_state[k].detach().cpu(), ckpt_state[k].detach().cpu()))
    n_expected = sum(1 for k in net_state if k in ckpt_state)
    if equal != n_expected:
        raise RuntimeError(f"only {equal}/{n_expected} encoder tensors are identical to the checkpoint after loading")
    unused = [k for k in ckpt_state if k not in net_state]
    return {"loaded_tensors": equal, "model_tensors": len(net_state), "checkpoint_tensors": len(ckpt_state), "unused_checkpoint_tensors": len(unused),
            "unused_examples": unused[:3], "all_unused_are_head_or_norm": all(k.startswith(UNUSED_PREFIXES) for k in unused)}


class MambaRefineCDAdapter(BCDModelAdapter):
    output_kind = "logits"
    native_threshold = 0.5

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self.pretrained_info: dict | None = None
        self._loss = None

    # ------------------------------------------------------------------ model
    def _arch(self) -> dict:
        a = dict(self.model_cfg.get("arch", {}))
        return {"decoder_channels": int(a.get("decoder_channels", 128)), "temporal_input_mode": str(a.get("temporal_input_mode", "abs_signed")),
                "encoder_variant": str(a.get("encoder_variant", "small"))}

    def _weights_path(self) -> Path | None:
        ep = self.model_cfg.get("encoder_pretrained")
        if not ep:
            return None
        p = Path(expand_env(str(ep)))
        return p if p.is_absolute() else repo_root() / p

    def _encoder(self) -> MambaVisionPyramid:
        arch = self._arch()
        if arch["encoder_variant"] != "small":
            raise ValueError("only the MambaVision-S encoder is supported (the upstream default and the only variant with a verified channel layout here)")
        mv = mambavision_source()
        if not mv.exists():
            raise FileNotFoundError(f"NVIDIA mamba_vision.py not found at {mv} (nvidia/MambaVision-S-1K at revision {MAMBAVISION_REVISION})")
        weights = self._weights_path()
        if weights is not None and not weights.exists():
            raise FileNotFoundError(f"encoder_pretrained weights not found: {weights}; set encoder_pretrained: null for an explicit random initialisation")
        mod = sys.modules.get("mamba_vision_nvidia") or _load_file_module("mamba_vision_nvidia", mv)
        net = mod.MambaVision(**MV_S)
        info = None
        if weights is not None:
            from safetensors.torch import load_file
            ck = load_file(str(weights))
            ck = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in ck.items()}          # tolerate a wrapper prefix, nothing else
            sub = {k: v for k, v in ck.items() if k in net.state_dict()}
            net.load_state_dict(sub, strict=False)                    # only after the explicit completeness check below
            info = verify_encoder_weights(net.state_dict(), ck)
            info.update(path=str(weights), file=weights.name)
        for name in ("head", "norm", "avgpool"):                       # not used by the change detector
            setattr(net, name, nn.Identity())
        self.pretrained_info = info
        return MambaVisionPyramid(net)

    def build_model(self, config: dict) -> nn.Module:
        src = source_dir()
        if not (src / "src" / "models" / "mambarefine_cd.py").exists():
            raise FileNotFoundError(f"MambaRefine-CD source not found at {src} (clone https://github.com/Dineth14/MambaRefine-CD at {UPSTREAM_COMMIT})")
        arch = self._arch()
        cfg = SimpleNamespace(model=SimpleNamespace(decoder_channels=arch["decoder_channels"], freeze_encoder=False),
                              ablation=SimpleNamespace(temporal_input_mode=arch["temporal_input_mode"]))
        encoder = self._encoder()
        with _upstream_import_scope(src):
            model = importlib.import_module("src.models.mambarefine_cd").MambaRefineCD(encoder=encoder, cfg=cfg)
            self._loss = self._build_loss(src)
        return model

    def _build_loss(self, src: Path):
        lc = {**LOSS_DEFAULTS, **dict(self.model_cfg.get("loss", {}))}
        mod = _load_file_module("mrcd_upstream_losses", src / "src" / "engine" / "losses.py")      # standalone file: depends on torch only
        return mod.ComputeLoss(SimpleNamespace(loss=SimpleNamespace(**{k: float(v) for k, v in lc.items()})))

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        return model(image_t1, image_t2)

    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs["logits"]                                       # [B,1,H,W] logits of the final (boundary-refined) prediction

    # ------------------------------------------------------------------- loss
    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        if self._loss is None:
            self._loss = self._build_loss(source_dir())
        total, parts = self._loss(outputs, target.float())
        return {"total": total, **{k: torch.tensor(v) for k, v in parts.items() if k != "loss_total"}}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "mambarefine_cd", "source": self.model_cfg.get("source", {}), "upstream_commit": UPSTREAM_COMMIT,
                "mambavision_revision": MAMBAVISION_REVISION, "arch": self._arch(), "encoder_pretrained": self.pretrained_info,
                "loss": "upstream ComputeLoss (BCE+Dice, aux 0.2, boundary 0.2, residual 0.02)"}

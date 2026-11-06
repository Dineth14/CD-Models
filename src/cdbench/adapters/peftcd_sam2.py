"""PeftCD-SAM2 adapters (``peftcd_sam2_adapter`` and ``peftcd_sam2_lora``) -- https://github.com/dyzy41/PeftCD, pinned commit
2c889c6e96d73b64dec8203c88922566c0efe396 (``SAM2CD.py`` + ``ModelFactory.py:SEED_PEFT``).

Architecture (upstream, unmodified): a shared-weights Siamese **SAM2 Hiera-Large** image-encoder trunk, parameter-efficient adaptation of that trunk, a deterministic
layer exchange between the two temporal feature lists, an mmseg ``FPN`` (144/288/576/1152 -> 256 x 4), a residual decoder (``ResDecodeBlock`` x4) on each branch and a
2-class 1x1 head.  ``forward`` returns two ``[B,2,H,W]`` logit maps.  The two PEFT variants are upstream's ``peft_method`` values:

    adapter  every Hiera block is wrapped by ``Adapter`` (Linear dim->32, GELU, Linear 32->dim, GELU, added to the block input); the trunk is frozen
    lora     ``peft.LoraConfig(r=8, lora_alpha=32, target_modules=["qkv"], lora_dropout=0.1)`` on the trunk (peft freezes the base weights)

In both variants the FPN, decoder and head are fully trainable.  Nothing about rank, adaptation sites or the decoder is changed here.

What the adapter does, and what it does not do (deviations from running upstream's ``main.py`` unmodified):

 1. Only ``SAM2CD`` and what it imports are used.  No upstream Lightning module, data loader, augmentation or training loop is imported; data, optimiser, schedule
    and metrics come from cdbench.
 2. Loss/prediction follow upstream ``SEED._loss`` / ``SEED._infer``: training loss ``(w1*CE(outA) + w2*CE(outB)) / 2`` (``loss_weights`` default ``[1, 1]``);
    final prediction = argmax of the AVERAGED logit maps ``(outA + outB) / 2``.  (Upstream computes its validation loss on the averaged logits; cdbench's validation
    loss reuses the training formula.  Validation loss is only logged -- checkpoints are selected by validation F1 -- so this is a logging difference only.)
 3. Checkpoint: upstream ignores its ``checkpoint_path`` argument and always opens ``$PRETRAIN/sam2/sam2_hiera_large.pt``.  The adapter points ``PRETRAIN`` at a temporary
    directory whose ``sam2/sam2_hiera_large.pt`` links to ``encoder_pretrained``, so the file is configured, not implied.  SAM2's own loader is strict (it raises on any
    missing/unexpected key of the full SAM2 model); the adapter additionally verifies that every checkpoint trunk tensor is present, same shape and bit-identical in the
    built encoder (through the PEFT wrappers) and raises otherwise.
 4. ``build_sam2`` defaults to ``device="cuda"``.  The adapter builds on CPU (the engine moves the model), so CPU-only tests are possible.  No numerical change.
 5. Upstream's generic package names (``utils``) and its Hydra initialisation (``sam2/__init__`` calls ``initialize_config_module``) are handled under a scoped
    ``sys.path`` / ``sys.modules`` swap, with Hydra's global state cleared first and last, so they cannot clash with other repositories.
 6. Optimiser: upstream = AdamW over the TRAINABLE parameters only (weight decay 1e-4), lr 3e-4, 3,000-step linear warm-up, polynomial decay (power 3) to 3e-5 over
    ``max_steps`` (step-based, batch 16, 16-bit mixed precision).  The engine optimises trainable parameters only as well.  The standardized benchmark uses the shared recipe;
    the translated upstream schedule is in ``configs/training/original_protocols/peftcd_sam2_*.yaml`` (see docs/PEFTCD_SAM2_INTEGRATION.md for the exact differences).
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdbench.configuration.loader import expand_env
from cdbench.utils.paths import repo_root

from .base import BCDModelAdapter

UPSTREAM_COMMIT = "2c889c6e96d73b64dec8203c88922566c0efe396"
CHECKPOINT_NAME = "sam2_hiera_large.pt"
PEFT_METHODS = ("adapter", "lora")
_UPSTREAM_PREFIXES = ("utils", "sam2", "sam2_configs", "SAM2CD", "VFMDecoder")


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_PEFTCD_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "PeftCD"        # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_foundation" / "PeftCD"


def _clear_hydra() -> None:
    try:
        from hydra.core.global_hydra import GlobalHydra
        GlobalHydra.instance().clear()
    except Exception:
        pass


@contextlib.contextmanager
def _upstream_import_scope(src: Path):
    """Resolve upstream's ``utils`` / ``sam2`` / ``sam2_configs`` / ``SAM2CD`` to ``src`` for the duration; restore everything (incl. Hydra) afterwards."""
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)}
    saved_path, saved_flag = list(sys.path), sys.dont_write_bytecode
    _clear_hydra()
    sys.path.insert(0, str(src))
    sys.dont_write_bytecode = True                                                      # never write .pyc into the clone
    importlib.invalidate_caches()
    try:
        yield
    finally:
        _clear_hydra()
        for n in [n for n in sys.modules if any(n == p or n.startswith(p + ".") for p in _UPSTREAM_PREFIXES)]:
            del sys.modules[n]
        sys.modules.update(saved)
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_flag
        importlib.invalidate_caches()


def canonical_trunk_name(name: str) -> str:
    """Name of a parameter of the (possibly PEFT-wrapped) encoder as it appears in the original Hiera trunk.

    lora:    ``base_model.model.blocks.0.attn.qkv.base_layer.weight`` -> ``blocks.0.attn.qkv.weight``
    adapter: ``blocks.0.block.attn.qkv.weight``                       -> ``blocks.0.attn.qkv.weight``
    """
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    name = name.replace(".base_layer.", ".")
    parts = name.split(".")
    if len(parts) > 3 and parts[0] == "blocks" and parts[2] == "block":
        parts.pop(2)
    return ".".join(parts)


def verify_trunk_loaded(encoder_state: dict, checkpoint_trunk: dict) -> dict:
    """Every checkpoint trunk tensor must be present, same shape and bit-identical in the built encoder.  Raises otherwise."""
    built = {canonical_trunk_name(k): v for k, v in encoder_state.items() if "lora_" not in k and "prompt_learn" not in k}
    missing = [k for k in checkpoint_trunk if k not in built]
    mismatch = [k for k, v in checkpoint_trunk.items() if k in built and (tuple(built[k].shape) != tuple(v.shape) or not torch.equal(built[k].detach().cpu(), v.detach().cpu()))]
    extra = [k for k in built if k not in checkpoint_trunk]
    if missing or mismatch:
        raise RuntimeError(f"SAM2 Hiera-L trunk weights are not in the encoder: {len(missing)} missing, {len(mismatch)} different of {len(checkpoint_trunk)} "
                           f"(first: {(missing + mismatch)[:3]})")
    return {"checkpoint_trunk_tensors": len(checkpoint_trunk), "matched_identical": len(checkpoint_trunk) - len(mismatch) - len(missing),
            "encoder_tensors_not_in_checkpoint": len(extra), "examples_not_in_checkpoint": extra[:3]}


def parameter_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups: dict[str, list[int]] = {}
    for name, p in model.named_parameters():
        g = name.split(".")[0]
        t = groups.setdefault(g, [0, 0])
        t[0] += p.numel()
        t[1] += p.numel() if p.requires_grad else 0
    return {"total": total, "trainable": trainable, "frozen": total - trainable, "by_top_module": {k: {"total": v[0], "trainable": v[1]} for k, v in groups.items()}}


class _PeftCDSAM2Base(BCDModelAdapter):
    output_kind = "logits2"
    native_threshold = 0.5              # argmax over the 2 classes of the averaged logits
    peft_method: str = ""

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        self.pretrained_info: dict | None = None
        self.parameter_info: dict | None = None
        if self.peft_method not in PEFT_METHODS:
            raise ValueError(f"peft_method must be one of {PEFT_METHODS}")

    def _checkpoint_path(self) -> Path:
        ep = self.model_cfg.get("encoder_pretrained")
        if not ep:
            raise ValueError("PeftCD-SAM2 requires encoder_pretrained (the SAM2 Hiera-Large checkpoint); there is no random-initialisation variant of this benchmark entry")
        p = Path(expand_env(str(ep)))
        return p if p.is_absolute() else repo_root() / p

    def build_model(self, config: dict) -> nn.Module:
        src = source_dir()
        if not (src / "SAM2CD.py").exists():
            raise FileNotFoundError(f"PeftCD source not found at {src} (clone https://github.com/dyzy41/PeftCD at {UPSTREAM_COMMIT})")
        ckpt = self._checkpoint_path()
        if not ckpt.exists():
            raise FileNotFoundError(f"SAM2 Hiera-Large checkpoint not found: {ckpt} (official: https://dl.fbaipublicfiles.com/segment_anything_2/072824/{CHECKPOINT_NAME}); "
                                    "the Base+ checkpoint is NOT interchangeable")
        saved_pretrain = os.environ.get("PRETRAIN")
        with tempfile.TemporaryDirectory(prefix="peftcd_pretrain_") as tmp, _upstream_import_scope(src):
            (Path(tmp) / "sam2").mkdir()
            (Path(tmp) / "sam2" / CHECKPOINT_NAME).symlink_to(ckpt.resolve())
            os.environ["PRETRAIN"] = tmp                                              # upstream: $PRETRAIN/sam2/sam2_hiera_large.pt
            try:
                mod = importlib.import_module("SAM2CD")
                mod.build_sam2 = functools.partial(mod.build_sam2, device="cpu")      # upstream defaults to cuda; the engine moves the model
                model = mod.SAM2CD(peft_method=self.peft_method)
            finally:
                if saved_pretrain is None:
                    os.environ.pop("PRETRAIN", None)
                else:
                    os.environ["PRETRAIN"] = saved_pretrain
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        prefix = "image_encoder.trunk."
        trunk = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        self.pretrained_info = {"path": str(ckpt), "size_bytes": ckpt.stat().st_size, **verify_trunk_loaded(model.encoder.state_dict(), trunk),
                                "sam2_strict_load": "upstream build_sam2 raises on any missing/unexpected key of the full SAM2 model; it did not"}
        del sd
        self.parameter_info = parameter_report(model)
        return model

    # ------------------------------------------------------------ prediction / loss
    def final_prediction(self, outputs: Any) -> torch.Tensor:
        """Upstream evaluation: ``logits = (outs[0] + outs[1]) / 2``, then argmax."""
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 2:
            raise ValueError("PeftCD-SAM2 returns two [B,2,H,W] maps")
        return (outputs[0] + outputs[1]) / 2.0

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
        w = list(self.model_cfg.get("loss_weights", [1.0, 1.0]))
        y = target.squeeze(1).long()
        parts = [F.cross_entropy(o.float(), y) for o in outputs]
        total = sum(wi * li for wi, li in zip(w, parts)) / 2.0                       # upstream SEED._loss, state == 'train'
        return {"total": total, "ce_branch_a": parts[0].detach(), "ce_branch_b": parts[1].detach()}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": f"peftcd_sam2_{self.peft_method}", "source": self.model_cfg.get("source", {}), "upstream_commit": UPSTREAM_COMMIT,
                "peft_method": self.peft_method, "backbone": "SAM2 Hiera-Large (sam2_hiera_l)", "encoder_pretrained": self.pretrained_info, "parameters": self.parameter_info,
                "loss": "upstream SEED._loss: (w1*CE(outA)+w2*CE(outB))/2", "prediction": "argmax of (outA+outB)/2"}


class PeftCDSAM2AdapterVariant(_PeftCDSAM2Base):
    peft_method = "adapter"


class PeftCDSAM2LoraVariant(_PeftCDSAM2Base):
    peft_method = "lora"

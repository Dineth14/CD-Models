"""EGENet adapter -- "Edge-Guided Enhancement Network for Building Change Detection of Remote Sensing Images with a
Hybrid CNN-Transformer Architecture" (IGARSS; https://github.com/Jnmz/EGENet-IG24).

The upstream network (``models/networks.py:BASE_Transformer`` + the ``init_net`` weight initialisation) and the upstream
loss pieces (``models/losses.py:cross_entropy`` and ``weight_mse_loss``, the two terms of ``myloss``) are imported from
the UNTOUCHED clone under ``third_party/src_edge/EGENet-IG24`` (override: ``CDBENCH_EGENET_SRC``).  Nothing is
re-implemented.  Only the loaded module objects are touched (never the files on disk): the resnet18 weight loader is
re-pointed when requested (see ``pretrained_backbone``).

Upstream model (net_G == 'EGENet' in models/networks.py:define_G)::

    BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4, with_pos='learned',
                     enc_depth=1, dec_depth=8, decoder_dim_head=8)      # ResNet18 backbone, HFAB blocks, BIT tokens,
                                                                        # edge encoder/decoder, edge-feature fusion
    forward(x1, x2) -> [edge_map, change_logits]     both [B, 2, 256, 256] raw logits

Upstream objective (main_cd.py default ``--loss eas`` -> trainer.py::_backward_G, multi_scale_train False)::

    total = cross_entropy(change_logits, gt)                      # F.cross_entropy, ignore_index=255, weight 1
          + weight_mse_loss()(edge_gt, edge_map)                  # weight 1; sigmoid(edge_map) vs {0,1} edge target,
                                                                  # squared error, weight 0.8 when target > prediction,
                                                                  # 0.3 otherwise; both edge channels vs the same target

Inference (trainer/evaluator): ``argmax(forward(x1, x2)[-1])``.  The edge branch is part of the forward pass (its
features are concatenated into the change features), so it is used at inference; the ``edge_map`` head output itself is
only used for the loss.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cdbench.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from cdbench.utils.paths import repo_root

from ..base import BCDModelAdapter

UPSTREAM_COMMIT = "8164ea4f927260eb6b45bdd0e6fe9f896e7dc2a6"
#: upstream data_preparation/edge.py: cv2.Canny(label_0_255, 100, 200) -> expressed as an EdgeSpec block
NATIVE_EDGE_TARGETS = {"method": "canny", "canny_low": 100, "canny_high": 200, "kernel_size": 3, "iterations": 1, "dilate_edge": 0}
RESNET18_FILE = "resnet18-5c106cde.pth"
RESNET18_SHA256 = "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"

_UPSTREAM_PKGS = ("models",)
_CACHE: dict[str, Any] = {}


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_EGENET_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "EGENet-IG24"   # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_edge" / "EGENet-IG24"


def local_resnet18_path() -> Path:
    return repo_root() / "pretrained" / "cache" / RESNET18_FILE


@contextlib.contextmanager
def _upstream_packages(repo: Path, prefixes=_UPSTREAM_PKGS):
    """Make ``import models.*`` resolve to ``repo/models`` for the duration, then restore sys.modules / sys.path."""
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


def _load_upstream():
    """Import (once) upstream ``models.networks`` (BASE_Transformer, init_weights), ``models.resnet`` and ``models.losses``."""
    if "mods" in _CACHE:
        return _CACHE["mods"]
    repo = source_dir()
    if not (repo / "models" / "networks.py").exists():
        raise RuntimeError(f"EGENet source not found at {repo} (expected third_party/src_edge/EGENet-IG24 @ {UPSTREAM_COMMIT[:7]})")
    with _upstream_packages(repo):
        networks = importlib.import_module("models.networks")
        resnet = importlib.import_module("models.resnet")
        losses = importlib.import_module("models.losses")
        for m in (networks, resnet, losses):
            if not str(Path(m.__file__).resolve()).startswith(str(repo.resolve())):
                raise RuntimeError(f"upstream module {m.__name__} resolved outside the EGENet clone: {m.__file__}")
    _CACHE["mods"] = (networks, resnet, losses)
    return _CACHE["mods"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class EGENetAdapter(BCDModelAdapter):
    output_kind = "logits2"          # change logits are 2-channel class logits; changed - unchanged == softmax prob
    needs_edge_target = True
    native_threshold = 0.5           # upstream decision: argmax over the 2 classes

    def __init__(self, model_cfg: dict | None = None):
        self.model_cfg = model_cfg or {}
        #: ImageNet ResNet18 init for the backbone (upstream: models/resnet.py loads it when ``pretrained=True``).
        self.pretrained_backbone = bool(self.model_cfg.get("pretrained_backbone", True))
        #: apply upstream ``init_net`` -> ``init_weights(net, 'normal', 0.02)`` after construction (done by define_G).
        #: NOTE: that call re-initialises EVERY Conv/Linear/BatchNorm2d including the ResNet18 backbone, so with the
        #: upstream recipe the ImageNet weights are overwritten (see audit/reports/edge_integration/egenet.md).
        self.upstream_init = bool(self.model_cfg.get("upstream_init", True))
        #: the engine normalises with ImageNet mean/std; upstream uses mean=std=0.5.  Undo/redo exactly inside forward().
        self.renormalize_inputs = bool(self.model_cfg.get("renormalize_inputs", True))
        self.init_report: dict = {}
        self._mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    # ------------------------------------------------------------------ model
    def _resnet18_state(self, resnet_mod, random_init: bool):
        """Replacement for the loader ``models.resnet._resnet`` calls when ``pretrained=True``."""
        if random_init:
            return resnet_mod.ResNet(resnet_mod.BasicBlock, [2, 2, 2, 2]).state_dict()
        p = local_resnet18_path()
        if p.exists():
            got = _sha256(p)
            if got != RESNET18_SHA256:
                raise RuntimeError(f"{p} sha256 {got} != expected {RESNET18_SHA256}")
            self.init_report["resnet18_source"] = f"{p} (sha256 verified)"
            # legacy .tar checkpoint format (torchvision 2018 file): not loadable with weights_only=True; the sha256 was verified above
            return torch.load(p, map_location="cpu", weights_only=False)
        self.init_report["resnet18_source"] = "torch hub cache / download (upstream default path)"
        return None

    def build_model(self, config: dict) -> nn.Module:
        networks, resnet, _ = _load_upstream()
        self.init_report = {"pretrained_backbone_requested": self.pretrained_backbone, "upstream_init": self.upstream_init}
        orig = resnet.load_state_dict_from_url
        state = self._resnet18_state(resnet, random_init=not self.pretrained_backbone)

        def loader(url, progress=True, **kw):          # only the loaded module object is changed, never the file
            return state if state is not None else orig(url, progress=progress, **kw)

        resnet.load_state_dict_from_url = loader
        try:
            # upstream first tries the cwd-relative file 'pretrain/resnet18-5c106cde.pth'; if absent it calls the
            # (re-pointed) ``load_state_dict_from_url``.
            net = networks.BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
                                            with_pos="learned", enc_depth=1, dec_depth=8, decoder_dim_head=8)
        finally:
            resnet.load_state_dict_from_url = orig
        if self.upstream_init:
            with contextlib.redirect_stdout(io.StringIO()):          # upstream prints 'initialize network with normal'
                networks.init_weights(net, "normal", 0.02)
        return net

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        if self.renormalize_inputs:
            mean, std = self._mean.to(image_t1), self._std.to(image_t1)
            image_t1 = ((image_t1 * std + mean) - 0.5) / 0.5
            image_t2 = ((image_t2 * std + mean) - 0.5) / 0.5
        return model(image_t1, image_t2)               # [edge_map, change_logits]

    # --------------------------------------------------------------- outputs
    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs[-1]                              # upstream: G_pred[-1]

    def get_edge_logits(self, outputs: Any) -> torch.Tensor | None:
        """Auxiliary edge head (diagnostics only).  Upstream trains BOTH channels of ``edge_map`` towards the same {0,1}
        target through ``sigmoid`` (there is no 'unchanged' channel), so the single-channel logit is their mean."""
        return outputs[0].float().mean(dim=1, keepdim=True)

    # ------------------------------------------------------------------ loss
    def _edge_from_target(self, target: torch.Tensor, config: dict) -> torch.Tensor:
        """Fallback used only if the caller did not pass ``edge=`` (the engine always does)."""
        import numpy as np
        from cdbench.data.edge import EdgeSpec, make_edge_target
        spec = EdgeSpec.from_cfg(((config or {}).get("model") or {}).get("edge_targets") or self.model_cfg.get("edge_targets") or NATIVE_EDGE_TARGETS)
        m = (target.detach().float().cpu().numpy() > 0.5).astype(np.uint8)[:, 0]
        e = np.stack([make_edge_target(x, spec) for x in m])[:, None].astype(np.float32)
        return torch.from_numpy(e).to(target.device)

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict, edge: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        _, _, losses = _load_upstream()
        edge_map, change = outputs[0].float(), outputs[-1].float()
        if edge is None:
            edge = self._edge_from_target(target, config)
        gt = (target > 0.5).float()                                     # upstream: batch['L'].float() in {0,1}
        edge = (edge > 0.5).float()                                     # upstream: label_edge // 255 in {0,1}
        ce = losses.cross_entropy(change, gt)                           # == myloss: loss_c
        edge_l = losses.weight_mse_loss()(edge, edge_map)               # == myloss: loss_edge (target_edge, input_edge)
        return {"total": ce + edge_l, "ce": ce.detach(), "edge_wmse": edge_l.detach()}

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "egenet", "source": self.model_cfg.get("source", {}),
                "loss": "upstream losses.py:myloss = cross_entropy(change) + weight_mse_loss(edge_gt, edge_map) (weights 1 + 1)",
                "edge_targets": NATIVE_EDGE_TARGETS, "implementation_commit": UPSTREAM_COMMIT,
                "pretrained_backbone": self.pretrained_backbone, "upstream_init": self.upstream_init,
                "renormalize_inputs": self.renormalize_inputs, "input_size_required": [256, 256]}

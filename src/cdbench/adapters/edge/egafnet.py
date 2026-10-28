"""EGAFNet adapter (edge-guided adaptive fusion network with spatial-frequency interaction, TGRS 2026).

Upstream: https://github.com/wpeng0166/EGAFNet @ 40fdbd5b3ebebf48898450d42b5ad21251f5afe3, kept UNTOUCHED under
``third_party/src_edge/EGAFNet`` and imported from source (``model.network_edge.Detectorv3``, ``model.loss.focal.FocalLoss``,
``model.loss.dice.DICELoss``).  Nothing is re-implemented; only the glue that upstream keeps inside its training
wrapper (``model/create_model_edge.py:Model.forward`` + ``trainval_edge.py``) is reproduced here:

    focal  = Focal(pred,    y)                         # alpha=0.25, gamma=4 (upstream option defaults)
    dice   = Dice(pred,     y)                         # kornia.losses.dice_loss
    p_k    = Focal(pred_pk, y) * 0.5 + Dice(pred_pk, y)          k in {2,3,4,5}
    edge   = Focal(edge_pred, e) + Dice(edge_pred, e)
    total  = focal * 0.5 + dice + p3 + p4 + p5 + 1.0 * edge       # trainval_edge.py: p2 is computed but NOT in the sum

The network is returned unwrapped (state-dict keys identical to upstream checkpoints, whose ``['network']`` entry is
``Detectorv3.state_dict()``).  Raw output is the upstream 6-tuple ``(pred, p2, p3, p4, p5, edge_pred)``, every element a
2-channel class-logit map at input resolution.  Official prediction = ``pred`` (``logits2`` -> z1 - z0 -> [B,1,H,W]);
``edge_pred`` is exposed only through ``get_edge_logits``.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from cdbench.adapters.base import BCDModelAdapter
from cdbench.utils.paths import repo_root

UPSTREAM_COMMIT = "40fdbd5b3ebebf48898450d42b5ad21251f5afe3"

# Edge-target recipe of upstream edge_make.py (see _EDGE_RECIPE_NOTE): Sobel(ksize=3) on the 0/255 mask,
# 0.5|gx| + 0.5|gy|, uint8-saturate, threshold > 20.  For a 0/255 mask every non-zero Sobel response is >= 255, hence
# the weighted magnitude is >= 127.5 > 20, so the upstream rule is EXACTLY "gx != 0 or gy != 0", which is EdgeSpec
# method=sobel, ksize=3, threshold 0.0 (hypot(gx,gy) > 0).  No thickening is applied.  Both use cv2.Sobel with the
# default BORDER_REFLECT_101.
EDGE_TARGETS = {"method": "sobel", "sobel_ksize": 3, "sobel_threshold": 0.0, "dilate_edge": 0}

_EDGE_RECIPE_NOTE = (
    "upstream edge_make.py: cv2.Sobel(label_0_255, CV_64F, ksize=3) x/y, |gx|*0.5+|gy|*0.5, convertScaleAbs, "
    "threshold >20 -> 255; computed offline from the ORIGINAL-resolution label, then resized (NEAREST) and augmented "
    "together with the label.  cdbench computes it on the fly from the already resized+augmented mask (EdgeSpec sobel "
    "ksize 3, threshold 0).  Identical when the native resolution equals the model input size and for flips/rot90; "
    "differs slightly after resize / RandomResizedCrop (edge band is recomputed after interpolation instead of "
    "interpolated).")

_UPSTREAM_PKGS = ("model",)
_CACHE: dict[str, Any] = {}


def upstream_root() -> Path:
    env = os.environ.get("CDBENCH_EGAFNET_ROOT")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "EGAFNet"   # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_edge" / "EGAFNet"


@contextlib.contextmanager
def _upstream_packages(repo: Path, prefixes=_UPSTREAM_PKGS):
    """Make ``import model.*`` resolve to ``repo/model`` for the duration, then restore sys.modules / sys.path."""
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
    """Import (once) the untouched upstream network + loss modules.  Returns (network_edge, FocalLoss, DICELoss)."""
    if "mods" in _CACHE:
        return _CACHE["mods"]
    repo = upstream_root()
    if not (repo / "model" / "network_edge.py").exists():
        raise RuntimeError(f"EGAFNet source not found at {repo} (expected third_party/src_edge/EGAFNet @ {UPSTREAM_COMMIT[:7]})")
    with _upstream_packages(repo):
        net = importlib.import_module("model.network_edge")
        focal = importlib.import_module("model.loss.focal")
        dice = importlib.import_module("model.loss.dice")
        zj = importlib.import_module("model.block.zjtd")
        for m in (net, focal, dice, zj):
            if not str(Path(m.__file__).resolve()).startswith(str(repo.resolve())):
                raise RuntimeError(f"upstream module {m.__name__} resolved outside the EGAFNet clone: {m.__file__}")
    _CACHE["zjtd"] = zj
    _CACHE["mods"] = (net, focal.FocalLoss, dice.DICELoss)
    return _CACHE["mods"]


class EGAFNetAdapter(BCDModelAdapter):
    output_kind = "logits2"
    needs_edge_target = True

    def __init__(self, model_cfg: dict | None = None):
        self.model_cfg = model_cfg or {}
        lc = self.model_cfg.get("loss", {})
        self.focal_alpha = float(lc.get("focal_alpha", 0.25))      # option.py --alpha
        self.focal_gamma = float(lc.get("focal_gamma", 4))         # option.py --gamma
        self.w_focal = float(lc.get("w_focal", 0.5))               # trainval_edge.py: focal * 0.5
        self.w_dice = float(lc.get("w_dice", 1.0))
        self.w_deep = float(lc.get("w_deep", 1.0))                 # p3/p4/p5 weight (each p_k = 0.5*focal + dice)
        self.w_deep_focal = float(lc.get("w_deep_focal", 0.5))
        self.w_edge = float(lc.get("w_edge", 1.0))                 # 1.0 * edge_loss
        self._focal = None
        self._dice = None

    # ------------------------------------------------------------------ model
    def build_model(self, config: dict) -> nn.Module:
        arch = dict(self.model_cfg.get("arch", {}))
        net, _, _ = _load_upstream()
        pretrained = bool(arch.pop("imagenet_pretrained", True))   # upstream get_backbone hard-codes pretrained=True
        kw = dict(backbone_name="mobilenetv2", fpn_name="fpn", fpn_channels=128, deform_groups=4, gamma_mode="SE",
                  beta_mode="contextgatedconv", num_heads=1, num_points=8, kernel_layers=1, dropout_rate=0.1,
                  init_type="kaiming_normal")                       # option.py defaults, passed as create_model_edge.get_model does
        kw.update(arch)
        orig = _CACHE.setdefault("mnv2", net.mobilenet_v2)
        # in-memory switch on the loaded module object (the upstream file is not edited); lets tests run offline
        # (upstream calls mobilenet_v2(pretrained=True, ...): a wrapper is needed, functools.partial would be overridden)
        net.mobilenet_v2 = orig if pretrained else (lambda *a, **k: orig(*a, **{**k, "pretrained": False}))
        # Upstream quirk (model/block/zjtd.py): Orthogonal_Channel_Attention lazily creates its random Gram-Schmidt filter
        # bank on the FIRST forward (spatial size of that input fixes it; later inputs are adaptively pooled to it) and keeps
        # it in a process-wide class-level cache.  The bank is a state_dict buffer, so a fresh model cannot load a checkpoint
        # until it exists.  We (a) clear the class-level cache so every model gets its own bank (as upstream, which builds one
        # model per process) and (b) materialise the bank with one no-grad eval warm-up forward at the configured input size.
        _CACHE["zjtd"].GramSchmidtTransform.instance.clear()
        model = net.Detectorv3(**kw)
        size = (config.get("training") or {}).get("input_size", [256, 256]) if isinstance(config, dict) else [256, 256]
        h, w = (size, size) if isinstance(size, int) else (size[0], size[1])
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, h, w), torch.zeros(1, 3, h, w))
        model.train(was_training)
        return model

    def _losses(self):
        if self._focal is None:
            _, Focal, Dice = _load_upstream()
            self._focal = Focal(alpha=self.focal_alpha, gamma=self.focal_gamma)
            self._dice = Dice()
        return self._focal, self._dice

    # ------------------------------------------------------------------ outputs
    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs[0]

    def get_edge_logits(self, outputs: Any):
        e = outputs[5]
        return (e[:, 1:2] - e[:, 0:1]).float()   # 2-class edge logits -> [B,1,H,W] (softmax prob of 'edge' == sigmoid of this)

    # ------------------------------------------------------------------ loss
    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict, edge: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if edge is None:
            # The engine always passes edge= (built from edge_targets:).  scripts/smoke_model.py calls compute_loss without it;
            # derive it from the sample's own mask with the same EdgeSpec instead of failing.
            edge = self._edge_from_mask(target)
        focal_fn, dice_fn = self._losses()
        pred, p2, p3, p4, p5, edge_pred = outputs
        with torch.autocast(device_type=pred.device.type, enabled=False):       # focal**4 / softmax in fp32 (upstream trains fp32)
            y = target.squeeze(1).long().contiguous()                            # upstream: label [B,H,W] long
            ye = edge.squeeze(1).long().contiguous()
            pred, p2, p3, p4, p5, edge_pred = (t.float() for t in (pred, p2, p3, p4, p5, edge_pred))
            focal = focal_fn(pred, y)
            dice = dice_fn(pred, y)
            deep = {k: focal_fn(p, y) * self.w_deep_focal + dice_fn(p, y) for k, p in (("p2", p2), ("p3", p3), ("p4", p4), ("p5", p5))}
            edge_loss = focal_fn(edge_pred, ye) + dice_fn(edge_pred, ye)
            total = (focal * self.w_focal + dice * self.w_dice
                     + self.w_deep * (deep["p3"] + deep["p4"] + deep["p5"]) + self.w_edge * edge_loss)
        return {"total": total, "semantic_focal": focal.detach(), "semantic_dice": dice.detach(),
                "deep_p3": deep["p3"].detach(), "deep_p4": deep["p4"].detach(), "deep_p5": deep["p5"].detach(),
                "deep_p2_not_in_total": deep["p2"].detach(), "edge": edge_loss.detach()}

    @staticmethod
    def _edge_from_mask(target: torch.Tensor) -> torch.Tensor:
        from cdbench.data.edge import EdgeSpec, make_edge_target
        spec = EdgeSpec.from_cfg(EDGE_TARGETS)
        m = (target.detach().cpu().numpy() > 0.5).astype("uint8")[:, 0]
        e = np.stack([make_edge_target(x, spec) for x in m])[:, None]
        return torch.from_numpy(e).to(device=target.device, dtype=torch.float32)

    # ------------------------------------------------------------------ weights
    def load_pretrained(self, model: nn.Module, path: str) -> None:
        """Upstream checkpoints are ``{'network': Detectorv3.state_dict(), 'optimizer': ...}`` loaded with strict=False."""
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict):
            state = state.get("network", state.get("model", state))
        model.load_state_dict(state, strict=False)

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "egafnet", "upstream_commit": UPSTREAM_COMMIT,
                "source": self.model_cfg.get("source", {}),
                "loss": ("upstream trainval_edge.py: focal*0.5 + dice + p3 + p4 + p5 + 1.0*edge; p_k = 0.5*focal + dice; "
                         "edge = focal + dice (2-class focal alpha=0.25 gamma=4, kornia dice); p2 term computed upstream but excluded"),
                "edge_targets": dict(EDGE_TARGETS), "edge_generation_upstream": _EDGE_RECIPE_NOTE,
                "edge_features_used_at_inference": True}


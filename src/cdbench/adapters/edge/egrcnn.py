"""EGRCNN adapter (Bai et al., "Edge-Guided Recurrent Convolutional Neural Network for Multitemporal Remote Sensing
Image Building Change Detection", IEEE TGRS 2022) -- https://github.com/luting-hnu/EGRCNN

The upstream model (``model/UNet_mtask.py:U_Net`` + ``model/mlstm.py``) and loss (``losses.py:FocalLoss``) are imported
from the untouched clone under ``third_party/src_edge/EGRCNN`` (override: ``CDBENCH_EGRCNN_SRC``).  Nothing is
re-implemented except one device-handling shim (see ``_patch_device_handling``).

Upstream forward: input ``[2, B, 3, H, W]`` (T1/T2 stacked on dim 0) -> 7 maps
    (d6_out, d5_out, d4_out, d3_out, d2_out, d3_edge, d2_edge)   each ``[B, 2, H, W]`` class logits.
``d2_out`` is the final change prediction (upstream train.py validation metrics and test.py both use argmax(d2_out)); ``d2_edge``
(and ``d3_edge``) are 2-class edge maps, the edge probability of which is re-injected into the semantic branch
(BN+ReLU+concat -> 1x1 conv), i.e. the edge head is part of the inference path.

Upstream objective (UNet_mloss_train.py), reproduced exactly:
    loss_seg  = sum_{o in d2..d6} FocalLoss(gamma=2, alpha=0.25)(o, label)          # alpha -> [0.25, 0.75] for [bg, change]
    loss_edge = 10 * (MSE(softmax(d2_edge), onehot(edge)) + MSE(softmax(d3_edge), onehot(edge)))
    loss      = loss_seg + loss_edge
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from cdbench.utils.paths import repo_root

from ..base import BCDModelAdapter

UPSTREAM_COMMIT = "b5eac99167423e04c12d479c01fc89f6a546f5ce"
#: upstream generate-edges.py: cv2.Canny(label, 50, 150) on the 0/255 label -> expressed as an EdgeSpec block
NATIVE_EDGE_TARGETS = {"method": "canny", "canny_low": 50, "canny_high": 150, "kernel_size": 3, "iterations": 1, "dilate_edge": 0}

_CACHE: dict[str, Any] = {}


def source_dir() -> Path:
    env = os.environ.get("CDBENCH_EGRCNN_SRC")
    if env:
        return Path(env)
    pinned = repo_root() / "third_party" / "sources" / "EGRCNN"   # scripts/setup_models.py location
    return pinned if pinned.exists() else repo_root() / "third_party" / "src_edge" / "EGRCNN"


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _patch_device_handling(mlstm) -> None:
    """Upstream hard-codes ``.cuda()`` in ConvLSTM (init_hidden / forward), so it cannot run on CPU or on a non-default GPU.
    The two functions are re-bound on the privately imported module with the SAME computation, creating tensors on the
    input's device instead.  Only the loaded module object is changed; the clone on disk is untouched.  Numerical
    equivalence with the unpatched upstream is checked in audit/reports/edge_integration/egrcnn.md."""

    def init_hidden(self, batch_size, hidden, shape, device=None):
        device = device if device is not None else self.Wxi.weight.device
        return (torch.zeros(batch_size, hidden, shape[0], shape[1], device=device),
                torch.zeros(batch_size, hidden, shape[0], shape[1], device=device))

    def forward(self, seq, input):  # identical to upstream ConvLSTM.forward except for tensor device
        internal_state = []
        outputs = []
        xout = Variable(torch.zeros(int(input.size()[0]), int(input.size()[1]), int(self.hidden_channels[0]),
                                    int(self.height), int(self.width), device=input.device))
        for step in range(self.step):
            if step < 2:
                x = seq(input[step])
                xout[step] = x
            else:
                x = xout[0]
            for i in range(self.num_layers):
                name = 'cell{}'.format(i)
                if step == 0:
                    bsize, _, height, width = x.size()
                    (h, c) = getattr(self, name).init_hidden(batch_size=bsize, hidden=self.hidden_channels[i],
                                                             shape=(height, width), device=input.device)
                    internal_state.append((h, c))
                (h, c) = internal_state[i]
                x, new_c = getattr(self, name)(x, h, c)
                internal_state[i] = (x, new_c)
                x = self.dropout(x)
            if step in self.effective_step:
                outputs.append(x)
        return outputs, xout

    mlstm.ConvLSTMCell.init_hidden = init_hidden
    mlstm.ConvLSTM.forward = forward


def _upstream():
    """Return (U_Net module, FocalLoss class), imported once under private module names."""
    if "mods" in _CACHE:
        return _CACHE["mods"]
    src = source_dir()
    if not (src / "model" / "UNet_mtask.py").exists():
        raise FileNotFoundError(f"EGRCNN clone not found at {src} (expected pinned commit {UPSTREAM_COMMIT})")
    _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # do not drop __pycache__ into the pinned clone
    try:
        return _load_upstream(src)
    finally:
        sys.dont_write_bytecode = _dwb


def _load_upstream(src: Path):
    mlstm = _load_file("cdbench_egrcnn_mlstm", src / "model" / "mlstm.py")
    _patch_device_handling(mlstm)
    # UNet_mtask.py does ``from model import mlstm``; expose our private copy under that name only while it executes.
    fake = types.ModuleType("model"); fake.mlstm = mlstm
    saved = {k: sys.modules.get(k) for k in ("model",)}
    sys.modules["model"] = fake
    try:
        unet = _load_file("cdbench_egrcnn_unet_mtask", src / "model" / "UNet_mtask.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    losses = _load_file("cdbench_egrcnn_losses", src / "losses.py")
    _CACHE["mods"] = (unet, losses)
    return _CACHE["mods"]


class EGRCNNAdapter(BCDModelAdapter):
    output_kind = "logits2"          # upstream outputs 2-channel class logits; changed - unchanged == softmax prob
    needs_edge_target = True
    native_threshold = 0.5           # upstream decision: argmax over 2 classes

    # upstream hyper-parameters (train.py / UNet_mloss_train.py)
    FOCAL_GAMMA = 2.0
    FOCAL_ALPHA = 0.25
    EDGE_WEIGHT = 10.0

    def __init__(self, model_cfg: dict | None = None):
        self.model_cfg = model_cfg or {}
        self._focal = None

    # ------------------------------------------------------------------ model
    def build_model(self, config: dict) -> nn.Module:
        unet, _ = _upstream()
        size = ((config.get("training") or {}).get("input_size") or [256, 256]) if isinstance(config, dict) else [256, 256]
        if size[0] != size[1] or size[0] % 16:
            raise ValueError(f"EGRCNN's ConvLSTM peephole weights are tied to a square patch size divisible by 16; got {size}")
        return unet.U_Net(3, 2, int(size[0]))     # U_Net(img_ch=3, output_ch=2, patch_size) exactly as train.py

    def forward(self, model: nn.Module, image_t1: torch.Tensor, image_t2: torch.Tensor) -> Any:
        # upstream: torch.cat([reference.unsqueeze(0), test.unsqueeze(0)], 0) -> [2, B, 3, H, W]
        return model(torch.stack([image_t1, image_t2], dim=0))

    # --------------------------------------------------------------- outputs
    def final_prediction(self, outputs: Any) -> torch.Tensor:
        return outputs[4]                             # d2_out

    def get_edge_logits(self, outputs: Any) -> torch.Tensor | None:
        e = outputs[6]                                # d2_edge, full resolution (test.py exports this one)
        return (e[:, 1:2] - e[:, 0:1]).float()        # 2-class logits -> one logit; sigmoid == softmax edge prob

    # ------------------------------------------------------------------ loss
    def _focal_loss(self):
        if self._focal is None:
            _, losses = _upstream()
            self._focal = losses.FocalLoss(gamma=self.FOCAL_GAMMA, alpha=self.FOCAL_ALPHA)
        return self._focal

    def _edge_from_target(self, target: torch.Tensor, config: dict) -> torch.Tensor:
        """Fallback used only if the caller did not pass ``edge=`` (engine always does): build the identical native
        Canny target from the mask on CPU."""
        import numpy as np
        from cdbench.data.edge import EdgeSpec, make_edge_target
        spec = EdgeSpec.from_cfg(((config or {}).get("model") or {}).get("edge_targets") or self.model_cfg.get("edge_targets") or NATIVE_EDGE_TARGETS)
        m = (target.detach().float().cpu().numpy() > 0.5).astype(np.uint8)[:, 0]
        e = np.stack([make_edge_target(x, spec) for x in m])[:, None].astype(np.float32)
        return torch.from_numpy(e).to(target.device)

    def compute_loss(self, outputs: Any, target: torch.Tensor, config: dict, edge: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        d6, d5, d4, d3, d2, d3_edge, d2_edge = [o.float() for o in outputs]
        if edge is None:
            edge = self._edge_from_target(target, config)
        focal = self._focal_loss()
        label = (target > 0.5).squeeze(1).long().contiguous()                 # upstream: (label > 0).squeeze(1).long()
        e2 = (edge > 0.5).long()
        edge_oh = torch.cat((1 - e2, e2), dim=1).float()                      # upstream labels_edge = cat(1-edge, edge)
        seg = {f"seg_d{k}": focal(o, label) for k, o in ((2, d2), (3, d3), (4, d4), (5, d5), (6, d6))}
        mse_d2 = F.mse_loss(F.softmax(d2_edge, dim=1), edge_oh)
        mse_d3 = F.mse_loss(F.softmax(d3_edge, dim=1), edge_oh)
        loss_seg = seg["seg_d2"] + seg["seg_d3"] + seg["seg_d4"] + seg["seg_d5"] + seg["seg_d6"]
        loss_edge = self.EDGE_WEIGHT * (mse_d2 + mse_d3)
        out = {"total": loss_edge + loss_seg, "seg": loss_seg.detach(), "edge": loss_edge.detach(),
               "edge_mse_d2": mse_d2.detach(), "edge_mse_d3": mse_d3.detach()}
        out.update({k: v.detach() for k, v in seg.items()})
        return out

    def get_model_metadata(self) -> dict:
        return {**super().get_model_metadata(), "name": "egrcnn", "source": self.model_cfg.get("source", {}),
                "loss": "upstream UNet_mloss_train.py: sum(FocalLoss(2,0.25) d2..d6) + 10*(MSE(softmax d2_edge)+MSE(softmax d3_edge))",
                "edge_targets": NATIVE_EDGE_TARGETS, "implementation_commit": UPSTREAM_COMMIT}

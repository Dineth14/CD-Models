from __future__ import annotations

import importlib
import sys
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.metrics import normalize_binary_prediction


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class NormalizedOutput:
    binary: torch.Tensor
    score: torch.Tensor | None
    metric_tensor: torch.Tensor


class AdapterUnavailable(RuntimeError):
    pass


@contextmanager
def repo_import_context(repo: Path):
    repo_str = str(repo)
    old_path = list(sys.path)
    for name in list(sys.modules):
        if name == "models" or name.startswith("models."):
            del sys.modules[name]
    sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        sys.path = old_path


class BaseModelAdapter(ABC):
    model_name = "base"
    supports_inprocess_eval = False
    supports_flops = False
    notes_or_failure_reason = "Adapter is not implemented."
    model_class_path = ""
    input_format = ""
    output_format = ""
    checkpoint_format = ""
    final_output_for_metrics = ""

    def __init__(self, model_name: str | None = None) -> None:
        if model_name:
            self.model_name = model_name

    def _missing(self, method: str) -> NotImplementedError:
        return NotImplementedError(f"{self.model_name} adapter does not implement {method}: {self.notes_or_failure_reason}")

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        raise self._missing("build_model")

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        raise self._missing("load_checkpoint")

    def forward(self, model: nn.Module, batch: tuple, device: torch.device) -> Any:
        raise self._missing("forward")

    def normalize_output(self, raw_output: Any, batch: tuple, dataset_config: dict) -> NormalizedOutput:
        raise self._missing("normalize_output")

    def get_dummy_inputs(self, dataset_config: dict, device: torch.device) -> tuple:
        raise self._missing("get_dummy_inputs")


class UnsupportedAdapter(BaseModelAdapter):
    def __init__(self, model_name: str, reason: str) -> None:
        super().__init__(model_name)
        self.notes_or_failure_reason = reason


class TwoTensorLogitAdapter(BaseModelAdapter):
    supports_inprocess_eval = True
    supports_flops = True
    input_format = "two tensors (A, B), each [B, 3, H, W]"
    output_format = "two-channel logits [B, 2, H, W]"
    final_output_for_metrics = "raw two-channel logits"

    def forward(self, model: nn.Module, batch: tuple, device: torch.device) -> torch.Tensor:
        a, b, _mask, _names = batch
        return model(a.to(device, non_blocking=True), b.to(device, non_blocking=True))

    def normalize_output(self, raw_output: Any, batch: tuple, dataset_config: dict) -> NormalizedOutput:
        if isinstance(raw_output, (list, tuple)):
            raw_output = raw_output[-1]
        threshold = float(dataset_config.get("eval", {}).get("threshold", 0.5))
        binary, score = normalize_binary_prediction(raw_output.detach().cpu(), threshold=threshold)
        return NormalizedOutput(binary=binary, score=score, metric_tensor=raw_output.detach().cpu())

    def get_dummy_inputs(self, dataset_config: dict, device: torch.device) -> tuple:
        size = int(dataset_config.get("img_size", dataset_config.get("image_size", 256)))
        return (
            torch.zeros(1, 3, size, size, device=device),
            torch.zeros(1, 3, size, size, device=device),
        )


class FCAdapter(TwoTensorLogitAdapter):
    notes_or_failure_reason = "Direct FC model from fully_convolutional_change_detection."
    checkpoint_format = "CD-Models checkpoint dict with model_state_dict, or raw state dict"

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        self.model_class_path = {
            "fc_ef": "model_repos/fully_convolutional_change_detection/unet.py:Unet",
            "fc_siam_conc": "model_repos/fully_convolutional_change_detection/siamunet_conc.py:SiamUnet_conc",
            "fc_siam_diff": "model_repos/fully_convolutional_change_detection/siamunet_diff.py:SiamUnet_diff",
        }[model_name]

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "fully_convolutional_change_detection"
        with repo_import_context(repo):
            if self.model_name == "fc_ef":
                module = importlib.import_module("unet")
                model = module.Unet(input_nbr=6, label_nbr=2)
            elif self.model_name == "fc_siam_conc":
                module = importlib.import_module("siamunet_conc")
                model = module.SiamUnet_conc(input_nbr=3, label_nbr=2)
            else:
                module = importlib.import_module("siamunet_diff")
                model = module.SiamUnet_diff(input_nbr=3, label_nbr=2)
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"{self.model_name} checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


class BITAdapter(TwoTensorLogitAdapter):
    model_name = "bit_cd"
    notes_or_failure_reason = "BIT_CD models.networks.define_G with base_transformer_pos_s4_dd8."
    model_class_path = "BIT_CD/models/networks.py:define_G"
    checkpoint_format = "raw state dict, CD-Models model_state_dict, or upstream model_G_state_dict"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "BIT_CD"
        with repo_import_context(repo):
            networks = importlib.import_module("models.networks")
            args = SimpleNamespace(net_G="base_transformer_pos_s4_dd8", lr_policy="linear", max_epochs=1)
            model = networks.define_G(args, gpu_ids=[])
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_G_state_dict" in checkpoint:
            state = checkpoint["model_G_state_dict"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"BIT_CD checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


class ChangeFormerAdapter(BITAdapter):
    model_name = "changeformer"
    notes_or_failure_reason = "ChangeFormer models.networks.define_G with ChangeFormerV6 embed_dim=64."
    model_class_path = "ChangeFormer/models/networks.py:define_G"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "ChangeFormer"
        with repo_import_context(repo):
            networks = importlib.import_module("models.networks")
            args = SimpleNamespace(net_G="ChangeFormerV6", embed_dim=64, lr_policy="linear", max_epochs=1)
            model = networks.define_G(args, gpu_ids=[])
        return model.to(device)


class SiamNestedUNetAdapter(TwoTensorLogitAdapter):
    model_name = "siam_nestedunet"
    notes_or_failure_reason = "Siam-NestedUNet SNUNet_ECAM returns a tuple; final output is tuple[-1]."
    model_class_path = "Siam-NestedUNet/models/Models.py:SNUNet_ECAM"
    output_format = "tuple containing two-channel logits [B, 2, H, W]"
    checkpoint_format = "raw state dict or CD-Models model_state_dict"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "Siam-NestedUNet"
        with repo_import_context(repo):
            module = importlib.import_module("models.Models")
            model = module.SNUNet_ECAM(3, 2)
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"Siam-NestedUNet checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


class STANetModule(nn.Module):
    def __init__(self, net_f: nn.Module, net_a: nn.Module) -> None:
        super().__init__()
        self.netF = net_f
        self.netA = net_a

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        feat_a = self.netF(a)
        feat_b = self.netF(b)
        feat_a, feat_b = self.netA(feat_a, feat_b)
        dist = torch.norm(feat_a - feat_b, p=2, dim=1, keepdim=True)
        return F.interpolate(dist, size=a.shape[-2:], mode="bilinear", align_corners=True)


class STANetAdapter(BaseModelAdapter):
    model_name = "stanet"
    supports_inprocess_eval = True
    supports_flops = True
    notes_or_failure_reason = "STANet netF + CDSA(PAM), distance map thresholded at 1.0 as in train_wildfire.py."
    model_class_path = "STANet/models/backbone.py:define_F + CDSA"
    input_format = "two tensors (A, B), each [B, 3, H, W]"
    output_format = "one-channel L2 distance map [B, 1, H, W]"
    checkpoint_format = "dict with netF and netA state dicts"
    final_output_for_metrics = "binary distance > 1.0"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "STANet"
        with repo_import_context(repo):
            backbone = importlib.import_module("models.backbone")
            net_f = backbone.define_F(in_c=3, f_c=64, type="mynet3")
            net_a = backbone.CDSA(in_c=64, ds=1, mode="PAM")
        return STANetModule(net_f, net_a).to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if not isinstance(checkpoint, dict) or "netF" not in checkpoint or "netA" not in checkpoint:
            raise RuntimeError(f"STANet checkpoint {checkpoint_path} must contain netF and netA keys.")
        model.netF.load_state_dict(checkpoint["netF"], strict=True)
        model.netA.load_state_dict(checkpoint["netA"], strict=True)

    def forward(self, model: nn.Module, batch: tuple, device: torch.device) -> torch.Tensor:
        a, b, _mask, _names = batch
        return model(a.to(device, non_blocking=True), b.to(device, non_blocking=True))

    def normalize_output(self, raw_output: Any, batch: tuple, dataset_config: dict) -> NormalizedOutput:
        dist = raw_output.detach().cpu()
        binary = (dist > 1.0).float()
        return NormalizedOutput(binary=binary, score=None, metric_tensor=binary)

    def get_dummy_inputs(self, dataset_config: dict, device: torch.device) -> tuple:
        size = int(dataset_config.get("img_size", dataset_config.get("image_size", 256)))
        return (
            torch.zeros(1, 3, size, size, device=device),
            torch.zeros(1, 3, size, size, device=device),
        )


class TinyCDAdapter(TwoTensorLogitAdapter):
    model_name = "tinycd"
    supports_inprocess_eval = True
    supports_flops = True
    notes_or_failure_reason = "TinyCD ChangeClassifier, sigmoid one-channel probability output."
    model_class_path = "model_repos/Tiny_model_4_CD/models/change_classifier.py:ChangeClassifier"
    output_format = "one-channel sigmoid probability map [B, 1, H, W]"
    checkpoint_format = "raw state dict or CD-Models model_state_dict"
    final_output_for_metrics = "sigmoid probability thresholded with dataset eval threshold"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "Tiny_model_4_CD"
        with repo_import_context(repo):
            module = importlib.import_module("models.change_classifier")
            model = module.ChangeClassifier()
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"TinyCD checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


class DSAMNetAdapter(BaseModelAdapter):
    model_name = "dsamnet"
    supports_inprocess_eval = True
    supports_flops = True
    notes_or_failure_reason = "DSAMNet returns distance map plus deep supervision outputs; distance > 1 is change."
    model_class_path = "model_repos/DSAMNet/model/dsamnet.py:DSAMNet"
    input_format = "two tensors (A, B), each [B, 3, H, W]"
    output_format = "tuple(dist [B,1,H,W], ds2, ds3)"
    checkpoint_format = "raw state dict or CD-Models model_state_dict"
    final_output_for_metrics = "dist > 1.0"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "DSAMNet"
        with repo_import_context(repo):
            module = importlib.import_module("model.dsamnet")
            model = module.DSAMNet(2)
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"DSAMNet checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)

    def forward(self, model: nn.Module, batch: tuple, device: torch.device) -> Any:
        a, b, _mask, _names = batch
        return model(a.to(device, non_blocking=True), b.to(device, non_blocking=True))

    def normalize_output(self, raw_output: Any, batch: tuple, dataset_config: dict) -> NormalizedOutput:
        dist = raw_output[0].detach().cpu() if isinstance(raw_output, (list, tuple)) else raw_output.detach().cpu()
        binary = (dist > 1.0).float()
        return NormalizedOutput(binary=binary, score=None, metric_tensor=binary)

    def get_dummy_inputs(self, dataset_config: dict, device: torch.device) -> tuple:
        size = int(dataset_config.get("img_size", dataset_config.get("image_size", 256)))
        return (
            torch.zeros(1, 3, size, size, device=device),
            torch.zeros(1, 3, size, size, device=device),
        )


class CGNetAdapter(TwoTensorLogitAdapter):
    model_name = "cgnet"
    notes_or_failure_reason = "CGNet returns (change_map, final_map); final_map is used for metrics."
    model_class_path = "model_repos/CGNet-CD/network/CGNet.py:CGNet"
    output_format = "tuple(one-channel coarse logits, one-channel final logits)"
    checkpoint_format = "raw state dict or CD-Models model_state_dict"
    final_output_for_metrics = "tuple[-1] final_map"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "CGNet-CD"
        with repo_import_context(repo):
            module = importlib.import_module("network.CGNet")
            model = module.CGNet()
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"CGNet checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


class HANetAdapter(TwoTensorLogitAdapter):
    model_name = "hanet"
    notes_or_failure_reason = "HANet HAN returns a tuple; tuple[-1] is used for metrics."
    model_class_path = "model_repos/HANet-CD/models/HANet.py:HAN"
    output_format = "tuple containing two-channel logits [B, 2, H, W]"
    checkpoint_format = "full torch-saved model, raw state dict, or CD-Models model_state_dict"
    final_output_for_metrics = "tuple[-1]"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "HANet-CD"
        with repo_import_context(repo):
            module = importlib.import_module("models.HANet")
            model = module.HAN(3, 2)
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, nn.Module):
            model.load_state_dict(checkpoint.state_dict(), strict=True)
            return
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"HANet checkpoint {checkpoint_path} has no recognized model/state dict.")
        model.load_state_dict(state, strict=True)


class ELGCNetAdapter(TwoTensorLogitAdapter):
    model_name = "elgcnet"
    notes_or_failure_reason = "ELGCNet models.networks.define_G with net_G=ELGCNet and dec_embed_dim=256."
    model_class_path = "model_repos/elgcnet/models/networks.py:define_G"
    output_format = "two-channel logits [B, 2, H, W]"
    checkpoint_format = "upstream model_G_state_dict, raw state dict, or CD-Models model_state_dict"
    final_output_for_metrics = "raw two-channel logits"

    def build_model(self, model_config: dict, dataset_config: dict, device: torch.device) -> nn.Module:
        repo = ROOT / "model_repos" / "elgcnet"
        with repo_import_context(repo):
            networks = importlib.import_module("models.networks")
            args = SimpleNamespace(net_G="ELGCNet", dec_embed_dim=256)
            model = networks.define_G(args, gpu_ids=[])
        return model.to(device)

    def load_checkpoint(self, model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_G_state_dict" in checkpoint:
            state = checkpoint["model_G_state_dict"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
            state = checkpoint
        else:
            raise RuntimeError(f"ELGCNet checkpoint {checkpoint_path} has no recognized state dict.")
        model.load_state_dict(state, strict=True)


_SUPPORTED = {
    "fc_ef": FCAdapter,
    "fc_siam_conc": FCAdapter,
    "fc_siam_diff": FCAdapter,
    "bit_cd": BITAdapter,
    "changeformer": ChangeFormerAdapter,
    "siam_nestedunet": SiamNestedUNetAdapter,
    "stanet": STANetAdapter,
    "tinycd": TinyCDAdapter,
    "dsamnet": DSAMNetAdapter,
    "cgnet": CGNetAdapter,
    "hanet": HANetAdapter,
    "elgcnet": ELGCNetAdapter,
}


_UNSUPPORTED_REASONS = {
    "bifa": "BiFA architecture/checkpoint adapter has not been verified yet.",
    "cdmamba": "CDMamba architecture/checkpoint adapter has not been verified yet.",
    "change3d": "Change3D architecture/checkpoint adapter has not been verified yet.",
    "changemamba": "ChangeMamba requires MMEngine/VMamba evaluation adapter; not verified yet.",
    "changer": "Changer requires Open-CD/MMEngine evaluation adapter; not verified yet.",
    "dsifn": "DSIFN/IFNet VGG model adapter has not been verified yet.",
    "ifnet": "IFNet VGG model adapter has not been verified yet.",
    "rsm_cd": "RSM-CD upstream initialization/runtime path is unresolved.",
    "schanger": "SChanger architecture/checkpoint adapter has not been verified yet.",
}


def get_model_adapter(model_name: str) -> BaseModelAdapter:
    if model_name in _SUPPORTED:
        cls = _SUPPORTED[model_name]
        return cls(model_name) if cls is FCAdapter else cls()
    return UnsupportedAdapter(model_name, _UNSUPPORTED_REASONS.get(model_name, "No adapter registered."))

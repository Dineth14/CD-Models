#!/usr/bin/env python
"""Record the verification facts of the PeftCD-SAM2 integration (CPU only).  Run inside the cdbench-peftcd environment.

Writes results/reports/peftcd_sam2/verification.json and pretrained/cache/peftcd/sam2/sam2_hiera_large.pt.metadata.json:
checkpoint source/size/sha256, backbone configuration, the loading result of the FULL SAM2 Hiera-L model with its missing/unexpected keys, how many trunk tensors
are bit-identical in each built variant, parameter counts (total/trainable/frozen, per top-level module), and package versions.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as md
import json
import re
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cdbench.adapters import peftcd_sam2 as P  # noqa: E402
from cdbench.configuration.loader import resolve_run_config  # noqa: E402
from cdbench.registry import build_adapter  # noqa: E402

URL = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def full_sam2_load(ckpt: Path) -> dict:
    """Load the checkpoint into an UNMODIFIED full SAM2 Hiera-L model with strict=False to list missing/unexpected keys (upstream's strict load raises if any)."""
    src = P.source_dir()
    with P._upstream_import_scope(src):
        sam = importlib.import_module("sam2.build_sam")
        model = sam.build_sam2("sam2_hiera_l", None, device="cpu")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    res = model.load_state_dict(sd, strict=False)
    trunk_n = sum(1 for k in sd if k.startswith("image_encoder.trunk."))
    return {"checkpoint_tensors": len(sd), "trunk_tensors": trunk_n, "model_tensors": len(model.state_dict()), "missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
            "model_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3)}


def main() -> int:
    out = REPO / "results" / "reports" / "peftcd_sam2"; out.mkdir(parents=True, exist_ok=True)
    cfg = resolve_run_config("peftcd_sam2_lora", "dsifn", protocol="orbit_v1")
    ckpt = P.repo_root() / cfg["model"]["encoder_pretrained"]
    side = Path(str(ckpt) + ".sha256")
    digest = sha256(ckpt)
    bb = re.search(r"trunk:\n(.*?)\n    neck:", (P.source_dir() / "sam2_configs" / "sam2_hiera_l.yaml").read_text(), re.S).group(1)
    meta = {"checkpoint": {"file": ckpt.name, "path": str(ckpt.relative_to(P.repo_root())), "source_url": URL, "release": "Meta SAM2 original release 2024-07-28 (072824), public",
                           "size_bytes": ckpt.stat().st_size, "sha256": digest, "sha256_file_matches": (side.read_text().split()[0] == digest) if side.exists() else None,
                           "is_hiera_large_not_base_plus": True, "advertised_content_length": 897952466},
            "backbone_config": {"file": "sam2_configs/sam2_hiera_l.yaml (trunk)", "text": [l.strip() for l in bb.splitlines()]},
            "full_sam2_load_strict_false": full_sam2_load(ckpt), "variants": {}, "packages": {}}
    for v in ("adapter", "lora"):
        c = resolve_run_config(f"peftcd_sam2_{v}", "dsifn", protocol="orbit_v1")
        ad = build_adapter(c); t = time.time(); m = ad.build_model(c)
        meta["variants"][v] = {"build_seconds": round(time.time() - t, 1), "pretrained": ad.pretrained_info, "parameters": ad.parameter_info,
                               "trainable_M": round(ad.parameter_info["trainable"] / 1e6, 4), "total_M": round(ad.parameter_info["total"] / 1e6, 3), "frozen_M": round(ad.parameter_info["frozen"] / 1e6, 3)}
        del m
    for pkg in ("torch", "torchvision", "torchaudio", "mmcv-lite", "mmcv", "mmengine", "mmsegmentation", "lightning", "torchmetrics", "peft", "hydra-core", "timm", "einops", "albumentations", "numpy", "scipy", "iopath", "pytest"):
        try:
            meta["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            meta["packages"][pkg] = None
    json.dump(meta, open(out / "verification.json", "w"), indent=1)
    json.dump({k: meta[k] for k in ("checkpoint", "backbone_config", "full_sam2_load_strict_false")}, open(Path(str(ckpt) + ".metadata.json"), "w"), indent=1)
    f = meta["full_sam2_load_strict_false"]
    print(f"sha256 {digest}\nfull SAM2 load: missing {len(f['missing_keys'])}, unexpected {len(f['unexpected_keys'])} ({f['checkpoint_tensors']} tensors)")
    for v, d in meta["variants"].items():
        print(f"{v}: total {d['total_M']} M, trainable {d['trainable_M']} M, frozen {d['frozen_M']} M, trunk identical {d['pretrained']['matched_identical']}/{d['pretrained']['checkpoint_trunk_tensors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

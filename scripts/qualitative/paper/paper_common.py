"""Shared definitions for the paper-figure pipeline (display names, type tags, image loading, mask stores)."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qcommon import REPO, load_masks, per_image_metrics  # noqa: E402,F401

STAGED = Path("/var/tmp/hsi/datasets")
SPLIT = {"whu": "test", "dsifn": "test", "sysu": "test", "levir_plus": "val"}
DS_LABEL = {"dsifn": "DSIFN-CD", "sysu": "SYSU-CD", "whu": "WHU-CD", "levir_plus": "LEVIR-CD+"}
SWAP_T1T2 = {"whu": True}                       # WHU-CD folder 'A' is the post-change image
TYPE_ORDER = ["CNN", "Transformer", "Edge-aware", "Mamba", "Foundation"]
EDGE = {"egafnet", "egrcnn", "egpnet", "edgerefnet", "egenet", "eg_sfenet", "egctnet", "elgcnet"}
NAMES = {"schanger": "SChanger", "cgnet": "CGNet", "bit_cd": "BIT", "changeformer": "ChangeFormer", "changemamba": "ChangeMamba", "changemamba_tiny": "ChangeMamba",
         "changemamba_small": "ChangeMamba", "changemamba_base": "ChangeMamba", "egafnet": "AEGFNet", "fc_siam_conc": "FC-Siam-Conc", "fc_siam_diff": "FC-Siam-Diff", "fc_ef": "FC-EF",
         "dsamnet": "DSAMNet", "egrcnn": "EGRCNN", "bifa": "BiFA", "mambarefine_cd": "MambaRefine-CD", "sam_mamba_hiera_base": "SAM-Mamba",
         "peftcd_sam2_lora": "PeftCD-SAM2-LoRA", "peftcd_sam2_adapter": "PeftCD-SAM2-Adapter", "cd_lamba": "CD-Lamba", "rsm_cd": "RSM-CD", "change3d": "Change3D",
         "egpnet": "EGPNet", "edgerefnet": "EdgeRefNet", "ifnet": "IFNet", "hanet": "HANet", "stanet": "STANet", "tinycd": "TinyCD", "cdmamba": "CDMamba",
         "siam_nestedunet": "SNUNet", "elgcnet": "ELGCNet", "egenet": "EGENet", "dsifn": "DSIFN"}


def type_tag(model: str, family: str) -> str:
    if model in EDGE:
        return "Edge-aware"
    return {"cnn": "CNN", "transformer": "Transformer", "edge_aware": "Edge-aware", "mamba": "Mamba", "foundation": "Foundation"}.get(family, "CNN")


def display(model: str) -> str:
    return NAMES.get(model, model)


def load_pair(ds: str, stem: str):
    """(T1, T2) uint8 256x256x3 from the staged copy of the evaluated split (DSIFN-CD: direct bilinear 512->256, as in the evaluation protocol)."""
    d = STAGED / ds / SPLIT[ds]; out = []
    for f in ("A", "B"):
        p = next(iter((d / f).glob(stem + ".*")), None)
        if p is None:
            raise FileNotFoundError(f"{ds}/{stem}")
        im = Image.open(p).convert("RGB")
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.BILINEAR)
        out.append(np.asarray(im))
    return (out[1], out[0]) if SWAP_T1T2.get(ds) else (out[0], out[1])


def mask_at(npz: Path, stem: str) -> np.ndarray:
    st, M = load_masks(npz)
    return M[st.index(stem)]

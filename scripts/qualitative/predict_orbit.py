#!/usr/bin/env python
"""Generate saved binary ORBIT-Mamba predictions from the frozen final checkpoints.

    PYTHONPATH=/var/tmp/hsi/pylibs python predict_orbit.py --dataset whu --out /var/tmp/hsi/qual/whu

For every seed under <orbit>/outputs/final/<dataset>/op02/seed_*: build the model from its resolved_config.yaml (pretrained-encoder download
disabled - every weight is overwritten by the strict checkpoint load), load checkpoints/best.pt STRICTLY, use the validation-selected threshold
in threshold.json, run the DEPLOYED path (compute_auxiliary_branches=False: no boundary head; the prediction is the sigmoid of the final
semantic logits), and write <out>/orbit_mamba__seed_<s>.npz.  The pooled F1 recomputed here is compared with the run's stored metrics.
Images come from the staged copies of the same split (direct resize to 256, bilinear / nearest mask - the frozen protocol)."""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ORBIT = Path("/marc-projects/hsi/Dineth/ORBIT-Mamba")
sys.path.insert(0, str(ORBIT))
if not hasattr(torch.library, "register_fake"):
    torch.library.register_fake = lambda *_a, **_k: (lambda f: f)

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["whu", "dsifn", "sysu", "levir_plus"])
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--staged", default="/var/tmp/hsi/datasets"); ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--seeds", nargs="*", default=None, help="optional frozen run seeds to evaluate")
a = ap.parse_args()
RUN = {"whu": "whu", "dsifn": "dsifn", "sysu": "sysu", "levir_plus": "levir"}[a.dataset]
SPLIT = {"whu": "test", "dsifn": "test", "sysu": "test", "levir_plus": "val"}[a.dataset]    # LEVIR-CD+: test aliases val

from torch.utils.data import DataLoader, Dataset                                                   # noqa: E402
from orbit_mamba.models import build_model                                                         # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_checkpoint(model, path: Path, device: torch.device) -> dict:
    """Strictly load the frozen model state without importing engine/__init__.py."""
    state = torch.load(str(path), map_location=device, weights_only=False)
    model_state = state.get("model_state", state.get("state_dict", state))
    for prefix in ("module.", "model."):
        if model_state and all(k.startswith(prefix) for k in list(model_state)[:5]):
            model_state = {k[len(prefix):]: v for k, v in model_state.items()}
    model.load_state_dict(model_state, strict=True)
    return state


def evaluation_amp_enabled(cfg: dict, device: torch.device) -> bool:
    training = cfg.get("training", {})
    return bool(training.get("amp_runtime_enabled", training.get("amp", True))) and device.type == "cuda"


def evaluation_amp_dtype(cfg: dict) -> torch.dtype:
    name = str(cfg.get("training", {}).get("amp_dtype", "float16")).strip().lower()
    if name in {"float16", "fp16", "half"}:
        return torch.float16
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported training.amp_dtype={name!r}")


def first_nonfinite_tensor(value):
    if isinstance(value, torch.Tensor):
        return not torch.isfinite(value.detach()).all()
    if isinstance(value, dict):
        return any(first_nonfinite_tensor(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(first_nonfinite_tensor(v) for v in value)
    return False


def forward_with_amp_fallback(model, a, b, *, amp_enabled: bool, amp_dtype: torch.dtype, **kwargs):
    with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
        outputs = model(a, b, **kwargs)
    if not first_nonfinite_tensor(outputs):
        return outputs, amp_enabled, False
    if not amp_enabled:
        raise FloatingPointError("Non-finite full-precision evaluation output")
    torch.cuda.empty_cache()
    with torch.amp.autocast("cuda", enabled=False):
        outputs = model(a, b, **kwargs)
    if first_nonfinite_tensor(outputs):
        raise FloatingPointError("Non-finite full-precision evaluation retry output")
    return outputs, False, True


class FrozenEvalDataset(Dataset):
    """Dependency-light equivalent of get_val_transforms + ChangeDetectionDataset.

    It preserves the frozen protocol exactly: sorted matched stems, RGB loading,
    OpenCV bilinear image resize, nearest-neighbour mask resize, ImageNet
    normalization, and mask binarization at 127.
    """

    def __init__(self, root: Path, split: str, image_size: int):
        split_dir = root / split
        mask_dir = next((split_dir / n for n in ("Mask", "mask", "label", "labels", "OUT", "gt") if (split_dir / n).is_dir()), None)
        if mask_dir is None:
            raise FileNotFoundError(f"No mask directory under {split_dir}")

        def scan(folder: Path) -> dict[str, Path]:
            return {p.stem: p for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS}

        a_files, b_files, m_files = scan(split_dir / "A"), scan(split_dir / "B"), scan(mask_dir)
        if not (set(a_files) == set(b_files) == set(m_files)):
            raise ValueError(f"T1/T2/mask pairing mismatch under {split_dir}")
        self.samples = [(a_files[s], b_files[s], m_files[s], s) for s in sorted(a_files)]
        self.image_size = image_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pa, pb, pm, stem = self.samples[idx]
        a_img = np.asarray(Image.open(pa).convert("RGB"))
        b_img = np.asarray(Image.open(pb).convert("RGB"))
        mask = np.asarray(Image.open(pm).convert("L"))
        size = (self.image_size, self.image_size)
        if a_img.shape[:2] != size:
            a_img = cv2.resize(a_img, size, interpolation=cv2.INTER_LINEAR)
        if b_img.shape[:2] != size:
            b_img = cv2.resize(b_img, size, interpolation=cv2.INTER_LINEAR)
        if mask.shape != size:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        a_tensor = torch.from_numpy(((a_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())
        b_tensor = torch.from_numpy(((b_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(((mask > 0) if mask.max() <= 1 else (mask > 127)).astype(np.float32)[None])
        return {"a": a_tensor, "b": b_tensor, "mask": mask_tensor, "name": stem}

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = torch.device(a.device)
root = Path(a.staged) / a.dataset
report = {}
for rd in sorted((ORBIT / "outputs/final" / RUN / "op02").glob("seed_*")):
    seed = rd.name.split("_")[1]
    if a.seeds and seed not in a.seeds:
        continue
    cfg = yaml.safe_load(open(rd / "resolved_config.yaml"))
    cfg["model"]["pretrained"] = False
    thr = float(json.load(open(rd / "threshold.json"))["threshold"])
    model = build_model(cfg).to(dev).eval()
    load_checkpoint(model, rd / "checkpoints" / "best.pt", device=dev)
    img = int(cfg["dataset"].get("image_size", 256))
    ds = FrozenEvalDataset(root, SPLIT, img)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)
    amp, dt = evaluation_amp_enabled(cfg, dev), evaluation_amp_dtype(cfg)
    stems, P, G = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if a.max_batches and bi >= a.max_batches:
                break
            x1, x2 = batch["a"].to(dev), batch["b"].to(dev)
            o, amp, _ = forward_with_amp_fallback(model, x1, x2, amp_enabled=amp, amp_dtype=dt, compute_auxiliary_branches=False)
            prob = torch.sigmoid(o["logits"].float())[:, 0].cpu().numpy()
            P.append(prob >= thr); G.append(batch["mask"][:, 0].numpy() > 0.5)
            stems += [str(n) for n in batch["name"]]
    P, G = np.concatenate(P), np.concatenate(G)
    np.savez_compressed(out / f"orbit_mamba__seed_{seed}.npz", stems=np.array(stems), packed=np.packbits(P.reshape(len(P), -1), axis=1),
                        shape=np.array(P.shape), threshold=thr, source="orbit_final", checkpoint=str(rd / "checkpoints/best.pt"))
    if not (out / "gt_orbit.npz").exists():
        np.savez_compressed(out / "gt_orbit.npz", stems=np.array(stems), packed=np.packbits(G.reshape(len(G), -1), axis=1), shape=np.array(G.shape))
    tp, fp, fn = int((P & G).sum()), int((P & ~G).sum()), int((~P & G).sum())
    f1 = 2 * tp / (2 * tp + fp + fn)
    stored = None
    for n in ("test_metrics.json", "val_metrics.json"):
        if (rd / n).exists():
            m = json.load(open(rd / n)); m = m.get("metrics", m); stored = m.get("f1"); break
    report[seed] = {"threshold": thr, "n": len(stems), "pooled_f1_recomputed": f1, "stored_f1": stored, "seconds": round(time.time() - t0, 1)}
    print("seed", seed, json.dumps(report[seed]), flush=True)
    del model; torch.cuda.empty_cache()
json.dump(report, open(out / "orbit_prediction_report.json", "w"), indent=1)
print("ORBIT_DONE", a.dataset, flush=True)

"""Shared dataset: every dataset returns the same sample dictionary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import ManifestSet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MASK_ENCODINGS = {"0_255": (0, 255), "0_1": (0, 1)}


# Documented preprocessing of the shared loader (recorded in run configs / docs/ORBIT_DATASET_PROTOCOL.md).
PREPROCESSING = {
    "resize": "direct resize of the whole image to input_size (no tiling, no cropping, no reconstruction)",
    "image_interpolation": "PIL BILINEAR",
    "mask_interpolation": "PIL NEAREST",
    "normalization": "ImageNet mean/std on [0,1] pixels (standardized choice; not specified by any protocol)",
    "train_augmentation": "synchronized horizontal flip p=0.5, vertical flip p=0.5, rot90 k~U{0..3} on T1/T2/mask "
                          "(standardized choice; probabilities are NOT taken from any published recipe)",
    "val_test_augmentation": "none (deterministic)",
}


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def read_mask(path: Path, encoding: str) -> np.ndarray:
    """Read a mask and convert to {0,1} uint8.  Values outside the declared encoding raise."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        if not all(np.array_equal(a[..., 0], a[..., c]) for c in range(1, a.shape[2])):
            raise ValueError(f"{path}: multi-channel mask with differing channels")
        a = a[..., 0]
    allowed = _MASK_ENCODINGS[encoding]
    vals = np.unique(a)
    bad = [int(v) for v in vals if int(v) not in allowed]
    if bad:
        raise ValueError(f"{path}: mask values {bad} not in declared encoding {encoding} {allowed}")
    return (a == allowed[1]).astype(np.uint8)


def resize_pair(img: np.ndarray, size: tuple[int, int], is_mask: bool) -> np.ndarray:
    h, w = size
    if img.shape[:2] == (h, w):
        return img
    mode = Image.NEAREST if is_mask else Image.BILINEAR
    return np.asarray(Image.fromarray(img).resize((w, h), mode))


def augment(t1: np.ndarray, t2: np.ndarray, m: np.ndarray, rng: np.random.Generator):
    """Synchronised flips / 90-degree rotations on both dates and the mask."""
    if rng.random() < 0.5:
        t1, t2, m = t1[:, ::-1], t2[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        t1, t2, m = t1[::-1], t2[::-1], m[::-1]
    k = int(rng.integers(0, 4))
    if k:
        t1, t2, m = (np.rot90(x, k) for x in (t1, t2, m))
    return np.ascontiguousarray(t1), np.ascontiguousarray(t2), np.ascontiguousarray(m)


class ChangeDetectionDataset(Dataset):
    def __init__(self, manifest: ManifestSet, split: str, *, input_size=(256, 256),
                 mask_encoding: str = "0_255", train: bool | None = None,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD, seed: int = 0, edge_spec=None):
        if split == "test" and not manifest.has_test:
            raise ValueError(f"protocol '{manifest.protocol_id}' has no independent test partition; its selected "
                             "validation result is the reported result (never relabel validation data as test)")
        self.manifest = manifest
        self.split = split
        self.rows = manifest.rows(split)
        self.root = manifest.root
        self.input_size = tuple(input_size)
        self.mask_encoding = mask_encoding
        self.train = (split == "train") if train is None else train
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)
        self.seed = seed
        self.epoch = 0
        self.edge_spec = edge_spec
        if edge_spec is not None and split == "test":
            raise ValueError("edge targets are never generated for the test split (test boundaries must not guide training or prediction)")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def _norm(self, img: np.ndarray) -> torch.Tensor:
        x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy((x - self.mean) / self.std)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        t1 = read_rgb(self.root / r["t1"])
        t2 = read_rgb(self.root / r["t2"])
        m = read_mask(self.root / r["mask"], r.get("mask_encoding") or self.mask_encoding)
        if not (t1.shape[:2] == t2.shape[:2] == m.shape[:2]):
            raise ValueError(f"{r['sample_id']}: T1/T2/mask size mismatch {t1.shape} {t2.shape} {m.shape}")
        native = t1.shape[:2]
        t1, t2, m = (resize_pair(x, self.input_size, k) for x, k in ((t1, False), (t2, False), (m, True)))
        if self.train:
            # per-(seed, epoch, index) generator: reproducible regardless of worker count
            rng = np.random.default_rng([self.seed, self.epoch, i])
            t1, t2, m = augment(t1, t2, m, rng)
        item_edge = None
        if self.edge_spec is not None:   # derived from this sample's own (already augmented) mask -> pixel-aligned
            from .edge import make_edge_target
            item_edge = torch.from_numpy(make_edge_target(m, self.edge_spec).astype(np.float32))[None]
        out = {
            "image_t1": self._norm(t1),
            "image_t2": self._norm(t2),
            "mask": torch.from_numpy(m.astype(np.float32))[None],
            "sample_id": r["sample_id"],
            "metadata": {"split": self.split, "source_id": r.get("source_id", ""),
                         "native_size": list(native), "index": i},
        }
        if item_edge is not None:
            out["edge"] = item_edge
        return out

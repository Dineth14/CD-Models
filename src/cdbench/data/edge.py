"""Optional edge-target generation for edge-aware change-detection models.

Rules (docs/EDGE_TARGET_GENERATION.md):
  * a target is derived ONLY from that sample's own binary mask, after the same geometric augmentation as the
    images, so T1 / T2 / mask / edge stay pixel-aligned;
  * targets exist for the train and val splits only.  The test split never gets edge targets (the dataset
    refuses), so test ground-truth boundaries cannot feed training, inputs or adaptation;
  * the annotation files are never modified; targets are computed on the fly (deterministic, no cache needed:
    one small morphology op per sample).

Every method is parameterised and the parameters are recorded in the run config / checkpoint via
``EdgeSpec.describe()``.  Native reproduction uses each model's own spec (``edge_targets:`` in its model
YAML); there is no single shared formulation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

METHODS = ("morph_gradient", "erosion", "dilation", "canny", "sobel", "model_specific")


@dataclass(frozen=True)
class EdgeSpec:
    method: str = "morph_gradient"
    kernel: str = "ellipse"          # ellipse | rect | cross  (structuring element)
    kernel_size: int = 3             # odd; structuring element is kernel_size x kernel_size
    iterations: int = 1              # radius in px == iterations * (kernel_size // 2)
    canny_low: int = 50              # canny only (mask scaled to 0/255 first)
    canny_high: int = 150
    sobel_ksize: int = 3             # sobel only
    sobel_threshold: float = 0.0     # sobel: magnitude > threshold -> edge
    dilate_edge: int = 0             # extra thickening iterations applied to the final edge (edge thickness)
    normalization: str = "binary01"  # binary01 (targets in {0,1})
    interpolation: str = "nearest"   # targets are built from the already-resized mask; no interpolation is applied
    note: str = ""

    def describe(self) -> dict:
        d = asdict(self)
        d["radius_px"] = self.iterations * (self.kernel_size // 2)
        return d

    @staticmethod
    def from_cfg(d: dict | None) -> "EdgeSpec | None":
        if not d:
            return None
        known = {k: v for k, v in d.items() if k in EdgeSpec.__dataclass_fields__}
        spec = EdgeSpec(**known)
        if spec.method not in METHODS:
            raise ValueError(f"unknown edge method {spec.method!r}; one of {METHODS}")
        if spec.method == "model_specific":
            raise ValueError("method 'model_specific' must be implemented inside the model adapter, not in the dataset")
        if spec.kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        return spec


def _element(spec: EdgeSpec) -> np.ndarray:
    shape = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}[spec.kernel]
    return cv2.getStructuringElement(shape, (spec.kernel_size, spec.kernel_size))


def make_edge_target(mask01: np.ndarray, spec: EdgeSpec) -> np.ndarray:
    """mask01: HxW uint8 in {0,1} -> HxW uint8 in {0,1} edge target."""
    if mask01.ndim != 2:
        raise ValueError("expected an HxW mask")
    m = (mask01 > 0).astype(np.uint8)
    k = _element(spec)
    if spec.method == "morph_gradient":
        e = cv2.dilate(m, k, iterations=spec.iterations) - cv2.erode(m, k, iterations=spec.iterations)
    elif spec.method == "erosion":      # inner boundary: mask minus eroded mask
        e = m - cv2.erode(m, k, iterations=spec.iterations)
    elif spec.method == "dilation":     # outer boundary: dilated mask minus mask
        e = cv2.dilate(m, k, iterations=spec.iterations) - m
    elif spec.method == "canny":
        e = (cv2.Canny(m * 255, spec.canny_low, spec.canny_high) > 0).astype(np.uint8)
    elif spec.method == "sobel":
        f = m.astype(np.float32)
        g = np.hypot(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=spec.sobel_ksize), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=spec.sobel_ksize))
        e = (g > spec.sobel_threshold).astype(np.uint8)
    else:
        raise ValueError(spec.method)
    if spec.dilate_edge:
        e = cv2.dilate(e.astype(np.uint8), k, iterations=spec.dilate_edge)
    return (e > 0).astype(np.uint8)

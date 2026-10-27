"""The re-implemented legacy BF1 must reproduce the legacy CD-Models implementation exactly,
so legacy numbers can be correctly labelled (and are demonstrably different from the new BF1)."""
import importlib.util
import sys

import numpy as np
import pytest
import torch

from cdbench.metrics import BoundaryAccumulator, LegacyBoundaryAccumulator
from cdbench.utils.paths import legacy_root


def _legacy_metrics():
    root = legacy_root()
    if root is None or not (root / "utils" / "metrics.py").exists():
        pytest.skip("legacy checkout not available")
    spec = importlib.util.spec_from_file_location("legacy_metrics", root / "utils" / "metrics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["legacy_metrics"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_legacy_reimplementation_matches_original():
    lm = _legacy_metrics()
    rng = np.random.default_rng(0)
    old, new = lm.BoundaryMetrics(tolerance=2), LegacyBoundaryAccumulator(tolerance=2)
    for _ in range(6):
        gt = np.zeros((2, 1, 48, 48), bool)
        pr = np.zeros_like(gt)
        for b in range(2):
            y, x = rng.integers(2, 30, 2); gt[b, 0, y:y + 12, x:x + 9] = True
            y, x = rng.integers(2, 30, 2); pr[b, 0, y:y + 11, x:x + 12] = True
        old.update(torch.from_numpy(pr.astype(np.float32)), torch.from_numpy(gt.astype(np.float32)))
        new.update(pr, gt)
    assert new.compute()["bf1"] == pytest.approx(old.compute()["bf1"], abs=1e-6)
    assert new.compute()["boundary_precision"] == pytest.approx(old.compute()["boundary_precision"], abs=1e-6)


def test_new_and_legacy_bf1_are_not_interchangeable():
    rng = np.random.default_rng(1)
    gt = np.zeros((4, 64, 64), bool); pr = np.zeros_like(gt)
    for i in range(4):
        gt[i, 10:40, 10:40] = True
        pr[i, 12:43, 13:42] = rng.random() > 0.2      # offset / jaggedness
        pr[i, 20:30, 22:60] |= True
    new, old = BoundaryAccumulator(tolerance=2), LegacyBoundaryAccumulator(tolerance=2)
    new.update(pr, gt); old.update(pr, gt)
    assert abs(new.compute()["bf1"] - old.compute()["bf1"]) > 1e-3

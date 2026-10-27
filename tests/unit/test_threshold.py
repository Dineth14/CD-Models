import numpy as np
import pytest

from cdbench.metrics import ThresholdSweep, ValidationAccumulator
from cdbench.metrics.semantic import metrics_from_counts


def test_sweep_matches_bruteforce():
    rng = np.random.default_rng(3)
    gt = rng.random((4, 32, 32)) < 0.2
    prob = np.clip(gt * 0.35 + rng.random(gt.shape) * 0.6, 0, 0.999).astype(np.float32)
    sw = ThresholdSweep(n_bins=100)
    sw.update(prob, gt)
    best = sw.best()
    brute = []
    for k in range(100):
        pred = prob >= k / 100
        # bin edge semantics: bin index = floor(p*100) >= k  <=> p >= k/100
        tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
        brute.append(2 * tp / max(2 * tp + fp + fn, 1))
    assert best["f1"] == pytest.approx(max(brute), abs=1e-6)


def test_tie_prefers_threshold_near_half():
    sw = ThresholdSweep(n_bins=10)
    # perfectly separable: every threshold in (0.2, 0.8] gives F1 = 1
    sw.update(np.array([0.1, 0.9, 0.1, 0.9], np.float32), np.array([0, 1, 0, 1]))
    assert sw.best()["threshold"] == 0.5 and sw.best()["f1"] == 1.0


def test_fixed_threshold_mode_does_not_sweep():
    va = ValidationAccumulator(fixed_threshold=0.5, compute_boundary=False)
    va.update(np.array([[0.6, 0.4]], np.float32), np.array([[1, 1]]))
    out = va.compute()
    assert out["threshold"] == 0.5 and out["threshold_source"] == "fixed"
    assert out["tp"] == 1 and out["fn"] == 1


def test_validation_accumulator_reports_bf1_at_selected_threshold():
    gt = np.zeros((1, 1, 32, 32), bool); gt[..., 8:20, 8:20] = True
    prob = np.where(gt, 0.9, 0.1).astype(np.float32)
    va = ValidationAccumulator()
    va.update(prob, gt)
    out = va.compute()
    assert out["f1"] == 1.0 and out["bf1"] == 1.0 and out["threshold_source"] == "validation_sweep"

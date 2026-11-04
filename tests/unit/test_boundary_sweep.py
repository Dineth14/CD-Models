"""Spatial meaning of tau, equality with the reference accumulator, monotonicity and tau-independence of the semantic counts."""
import numpy as np
import pytest

from cdbench.metrics.boundary import BoundaryAccumulator, match_counts
from cdbench.metrics.boundary_sweep import ToleranceSweep


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool); m[y0:y1, x0:x1] = True
    return m


def test_a_boundary_displaced_by_exactly_three_pixels_matches_at_tau3_not_tau2():
    ref_b = np.zeros((40, 40), bool); ref_b[:, 10] = True            # reference boundary: a vertical line
    pred_b = np.zeros((40, 40), bool); pred_b[:, 13] = True          # prediction: the same line displaced by exactly 3 px
    assert match_counts(pred_b, ref_b, 2.0)[0] == 0                  # distance 3 > 2
    assert match_counts(pred_b, ref_b, 3.0) == (40, 40, 40, 40)      # distance 3 <= 3: every pixel matches, in both directions
    assert match_counts(pred_b, ref_b, 2.99)[0] == 0                 # the radius is a Euclidean distance, not a window size


def test_diagonal_offset_uses_euclidean_distance():
    ref_b = np.zeros((20, 20), bool); ref_b[10, 10] = True
    pred_b = np.zeros((20, 20), bool); pred_b[12, 12] = True         # distance sqrt(8) = 2.83
    assert match_counts(pred_b, ref_b, 2.0)[0] == 0 and match_counts(pred_b, ref_b, 3.0)[0] == 1


def test_sweep_equals_the_reference_accumulator_for_every_tau():
    rng = np.random.default_rng(0)
    ref = [rng.random((48, 48)) > 0.7 for _ in range(4)]
    pred = [np.roll(r, shift=(int(rng.integers(-4, 5)), int(rng.integers(-4, 5))), axis=(0, 1)) | (rng.random((48, 48)) > 0.97) for r in ref]
    sw = ToleranceSweep(); [sw.update(p, r) for p, r in zip(pred, ref)]
    res = sw.compute()
    for row in res["rows"]:
        acc = BoundaryAccumulator(tolerance=row["tau_px"])
        for p, r in zip(pred, ref):
            acc.update(p, r)
        a = acc.compute()
        assert row["bf1"] == pytest.approx(a["bf1"]) and row["boundary_precision"] == pytest.approx(a["boundary_precision"])
        assert row["boundary_recall"] == pytest.approx(a["boundary_recall"])


def test_monotone_nondecreasing_and_semantic_counts_do_not_depend_on_tau():
    ref = _rect(64, 64, 10, 40, 10, 40)
    pred = _rect(64, 64, 12, 43, 14, 44)
    sw = ToleranceSweep(taus=(2, 3, 4, 5)); sw.update(pred, ref)
    r = sw.compute()
    f1s = [x["bf1"] for x in r["rows"]]
    assert r["monotone_nondecreasing_in_tau"] and f1s == sorted(f1s) and f1s[-1] > f1s[0]
    assert next(x for x in r["rows"] if x["tau_px"] == 2)["delta_bf1_pp_vs_ref"] == 0
    sem = r["semantic"]
    sw2 = ToleranceSweep(taus=(2, 7)); sw2.update(pred, ref)
    assert sw2.compute()["semantic"] == sem                                   # identical for a different set of radii
    assert sem["tp"] + sem["fn"] == int(ref.sum()) and sem["tp"] + sem["fp"] == int(pred.sum())


def test_identical_masks_give_perfect_bf1_at_every_tau_and_empty_masks_give_zero():
    m = _rect(32, 32, 5, 20, 5, 20)
    sw = ToleranceSweep(); sw.update(m, m)
    assert all(x["bf1"] == 1.0 for x in sw.compute()["rows"])
    e = ToleranceSweep(); e.update(np.zeros((32, 32), bool), np.zeros((32, 32), bool))
    assert all(x["bf1"] == 0.0 for x in e.compute()["rows"])


def test_accepts_batched_and_channel_shapes_and_rejects_mismatches():
    m = _rect(16, 16, 3, 9, 3, 9)
    a = ToleranceSweep(); a.update(m[None, None], m[None, None]); a.update(np.stack([m, m]), np.stack([m, m]))
    assert a.n_images == 3
    with pytest.raises(ValueError):
        ToleranceSweep().update(m, m[:8])
    with pytest.raises(ValueError):
        ToleranceSweep(taus=(3, 4), reference_tau=2)

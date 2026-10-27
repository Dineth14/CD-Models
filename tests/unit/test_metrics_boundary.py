"""BF1 tests against an independent brute-force reference (no scipy)."""
import numpy as np
import pytest

from cdbench.metrics import (BoundaryAccumulator, LegacyBoundaryAccumulator,
                             boundary_f1_single, extract_boundary)

TOL = 2.0


# ----- independent reference -------------------------------------------------
def ref_boundary(mask):
    """Pixel is boundary iff foreground and some in-image 4-neighbour is background."""
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and not mask[yy, xx]:
                    out[y, x] = True
    return out


def ref_bf1(pred, gt, tol=TOL):
    pb, gb = np.argwhere(ref_boundary(pred)), np.argwhere(ref_boundary(gt))
    if len(pb) == 0 or len(gb) == 0:
        return 0.0, 0.0, 0.0
    d = np.sqrt(((pb[:, None, :] - gb[None, :, :]) ** 2).sum(-1))
    p = (d.min(1) <= tol).mean()
    r = (d.min(0) <= tol).mean()
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def square(size=32, y0=8, x0=8, n=12):
    m = np.zeros((size, size), bool)
    m[y0:y0 + n, x0:x0 + n] = True
    return m


def shifted(dx, dy=0):
    return square(y0=8 + dy, x0=8 + dx)


# ----- boundary extraction ---------------------------------------------------
def test_extract_boundary_matches_reference_random():
    rng = np.random.default_rng(1)
    for _ in range(5):
        m = rng.random((24, 24)) < 0.5
        assert (extract_boundary(m) == ref_boundary(m)).all()


def test_image_edge_touching_object_has_no_artificial_edge_contour():
    m = np.zeros((16, 16), bool)
    m[0:6, 0:6] = True  # touches top and left image borders
    b = extract_boundary(m)
    assert not b[0, 2] and not b[2, 0]  # border row/col not contours
    assert b[5, 2] and b[2, 5]


def test_thin_one_pixel_line_is_all_boundary():
    m = np.zeros((16, 16), bool)
    m[8, 2:14] = True
    assert (extract_boundary(m) == m).all()


# ----- BF1 -------------------------------------------------------------------
def test_perfect_contour():
    r = boundary_f1_single(square(), square(), TOL)
    assert r["bf1"] == 1.0


@pytest.mark.parametrize("dx", [1, 2, 3, 5])
def test_displacement_matches_reference(dx):
    pred, gt = shifted(dx), square()
    got = boundary_f1_single(pred, gt, TOL)
    p, r, f = ref_bf1(pred, gt)
    assert got["boundary_precision"] == pytest.approx(p)
    assert got["boundary_recall"] == pytest.approx(r)
    assert got["bf1"] == pytest.approx(f)


def test_displacement_monotone_tolerance_behaviour():
    gt = square()
    f = {dx: boundary_f1_single(shifted(dx), gt, TOL)["bf1"] for dx in (1, 2, 3)}
    assert f[1] == 1.0 and f[2] == 1.0  # within 2 px tolerance
    assert f[3] < 1.0  # vertical edges now 3 px away


def test_euclidean_not_square_window():
    # diagonal offset (2,2): Euclid distance 2.83 > 2 but Chebyshev 2 <= 2.
    gt = np.zeros((16, 16), bool); gt[8, 8] = True
    pred = np.zeros((16, 16), bool); pred[10, 10] = True
    assert boundary_f1_single(pred, gt, TOL)["bf1"] == 0.0
    legacy = LegacyBoundaryAccumulator(tolerance=2)
    legacy.update(pred, gt)
    assert legacy.compute()["bf1"] > 0.99  # legacy square window accepts it


def test_missing_object():
    gt = square()
    r = boundary_f1_single(np.zeros_like(gt), gt, TOL)
    assert r["bf1"] == 0.0 and r["boundary_recall"] == 0.0


def test_extra_object():
    gt = square(n=8, y0=2, x0=2)
    pred = gt.copy(); pred[20:28, 20:28] = True
    r = boundary_f1_single(pred, gt, TOL)
    assert r["boundary_recall"] == 1.0 and r["boundary_precision"] == pytest.approx(0.5)


def test_multiple_small_objects_match_reference():
    gt = np.zeros((32, 32), bool)
    gt[2:4, 2:4] = True; gt[10, 10] = True; gt[20:25, 5:8] = True
    pred = np.zeros_like(gt)
    pred[2:4, 3:5] = True; gt_shift = np.roll(gt, 1, axis=0); pred |= gt_shift
    p, r, f = ref_bf1(pred, gt)
    assert boundary_f1_single(pred, gt, TOL)["bf1"] == pytest.approx(f)


def test_edge_touching_matches_reference():
    gt = np.zeros((16, 16), bool); gt[0:6, 0:6] = True
    pred = np.zeros_like(gt); pred[0:6, 1:7] = True
    assert boundary_f1_single(pred, gt, TOL)["bf1"] == pytest.approx(ref_bf1(pred, gt)[2])


# ----- empty-mask handling & aggregation --------------------------------------
def test_empty_mask_statistics_and_no_inflation():
    acc = BoundaryAccumulator(tolerance=TOL)
    gt = [square(), np.zeros((32, 32), bool), np.zeros((32, 32), bool), square()]
    pred = [np.zeros((32, 32), bool), np.zeros((32, 32), bool), square(), square()]
    acc.update(np.stack(pred), np.stack(gt))
    out = acc.compute()
    assert (out["n_images"], out["n_gt_empty"], out["n_pred_empty"], out["n_both_empty"], out["n_gt_nonempty"]) == (4, 2, 2, 1, 2)
    # 1 of 2 nonempty-GT images has an empty prediction: pooled recall 0.5, not inflated to 1.0
    assert out["boundary_recall"] == pytest.approx(0.5)
    # jointly-empty image is excluded from, not scored 1.0 in, the per-image mean
    assert out["bf1_image_mean_nonempty_gt"] == pytest.approx(0.5)  # (0 + 1) / 2
    assert out["bf1"] < 1.0


def test_all_empty_dataset_bf1_is_zero_with_counts_reported():
    acc = BoundaryAccumulator()
    z = np.zeros((2, 16, 16), bool)
    acc.update(z, z)
    out = acc.compute()
    assert out["bf1"] == 0.0 and out["n_both_empty"] == 2 and out["bf1_image_mean_nonempty_gt"] is None


def test_global_pooling_differs_from_image_mean():
    big = square(size=64, n=40, y0=10, x0=10)
    small = square(size=64, n=4, y0=30, x0=30)
    acc = BoundaryAccumulator(tolerance=TOL)
    acc.update(np.stack([big, small]), np.stack([big, np.zeros_like(small)]))  # small = pure FP image
    out = acc.compute()
    assert out["boundary_recall"] == 1.0
    assert out["boundary_precision"] > 0.9  # pooled: dominated by large object's boundary
    assert out["bf1_image_mean_nonempty_gt"] == 1.0


def test_batch_shapes_accepted():
    acc = BoundaryAccumulator()
    m = square()[None, None]
    acc.update(m, m)
    assert acc.compute()["bf1"] == 1.0
    with pytest.raises(ValueError):
        acc.update(np.zeros((1, 2, 8, 8)), np.zeros((1, 2, 8, 8)))

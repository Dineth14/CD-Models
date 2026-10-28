import math

import numpy as np

from cdbench.metrics.diagnostics import (boundary_by_object_size, boundary_iou, contour_fragmentation, hausdorff95,
                                         pool_size_stats)


def sq(n=32, a=8, b=24):
    m = np.zeros((n, n), np.uint8); m[a:b, a:b] = 1
    return m


def test_perfect_prediction():
    m = sq()
    assert boundary_iou(m, m) == 1.0 and hausdorff95(m, m) == 0.0 and contour_fragmentation(m, m) == 1.0
    s = pool_size_stats([boundary_by_object_size(m, m)])
    assert s["medium"]["boundary_recall"] == 1.0 and s["small"]["objects"] == 0


def test_undefined_cases_are_nan_not_perfect():
    z = np.zeros((16, 16), np.uint8)
    assert math.isnan(boundary_iou(z, z)) and math.isnan(hausdorff95(z, sq(16, 4, 12))) and math.isnan(contour_fragmentation(z, z))


def test_hd95_one_pixel_shift():
    a, b = sq(), np.roll(sq(), 1, axis=1)
    assert 0 < hausdorff95(a, b) <= 1.5


def test_fragmentation_counts_pieces():
    ref = sq()
    pred = ref.copy(); pred[:, 15:17] = 0     # split the square into two components
    assert contour_fragmentation(pred, ref) == 2.0


def test_size_bins_and_empty_prediction_gives_zero_recall():
    ref = np.zeros((64, 64), np.uint8); ref[2:6, 2:6] = 1; ref[20:60, 20:60] = 1   # small (16 px) and large (1600 px)
    st = pool_size_stats([boundary_by_object_size(np.zeros_like(ref), ref)])
    assert st["small"]["objects"] == 1 and st["large"]["objects"] == 1
    assert st["small"]["boundary_recall"] == 0.0 and st["large"]["boundary_recall"] == 0.0
    full = pool_size_stats([boundary_by_object_size(ref, ref)])
    assert full["small"]["boundary_recall"] == 1.0 and full["large"]["boundary_recall"] == 1.0

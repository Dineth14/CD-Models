import csv
import json

import numpy as np
import pytest
import torch

from cdbench.adapters.reference import TinyEdgeSiameseAdapter
from cdbench.data.dataset import ChangeDetectionDataset
from cdbench.data.edge import EdgeSpec, make_edge_target
from cdbench.engine.pipeline import execute_run
from tests.conftest import make_cfg


def square(n=16, a=4, b=12):
    m = np.zeros((n, n), np.uint8); m[a:b, a:b] = 1
    return m


def test_erosion_is_inner_boundary_and_subset_of_mask():
    m = square()
    e = make_edge_target(m, EdgeSpec(method="erosion", kernel="rect", kernel_size=3))
    assert e.sum() == 8 * 8 - 6 * 6 and (e <= m).all() and e[5:11, 5:11].sum() == 0


def test_dilation_is_outer_boundary_disjoint_from_mask():
    m = square()
    e = make_edge_target(m, EdgeSpec(method="dilation", kernel="rect", kernel_size=3))
    assert e.sum() == 10 * 10 - 8 * 8 and (e * m).sum() == 0


def test_morph_gradient_is_two_pixel_band_around_contour():
    m = square()
    e = make_edge_target(m, EdgeSpec(method="morph_gradient", kernel="rect", kernel_size=3))
    assert e.sum() == 10 * 10 - 6 * 6


def test_canny_and_sobel_mark_the_contour_not_the_interior():
    m = square()
    for spec in (EdgeSpec(method="canny"), EdgeSpec(method="sobel", sobel_threshold=0.5)):
        e = make_edge_target(m, spec)
        assert e.sum() > 0 and e[6:10, 6:10].sum() == 0


def test_empty_and_full_masks_have_no_edge_inside_image():
    assert make_edge_target(np.zeros((8, 8), np.uint8), EdgeSpec()).sum() == 0
    # image border is treated as foreground for erosion (cv2 default), matching the BF1 boundary extraction: a fully
    # changed tile has no contour inside it
    assert make_edge_target(np.ones((8, 8), np.uint8), EdgeSpec(method="erosion", kernel="rect")).sum() == 0


def test_spec_records_parameters_and_rejects_bad_input():
    d = EdgeSpec(method="erosion", kernel_size=5, iterations=2).describe()
    assert d["radius_px"] == 4 and d["normalization"] == "binary01"
    with pytest.raises(ValueError):
        EdgeSpec.from_cfg({"method": "bogus"})
    with pytest.raises(ValueError):
        EdgeSpec.from_cfg({"method": "model_specific"})
    assert EdgeSpec.from_cfg(None) is None


def test_dataset_edges_are_aligned_with_augmented_mask_and_never_for_test(synthetic):
    dcfg, ms, exp = synthetic
    spec = EdgeSpec(method="erosion", kernel="rect", kernel_size=3)
    ds = ChangeDetectionDataset(ms, "train", input_size=(32, 32), mask_encoding=dcfg["mask_encoding"], seed=3, edge_spec=spec)
    for epoch in (0, 1):
        ds.set_epoch(epoch)
        for i in range(len(ds)):
            it = ds[i]
            assert np.array_equal(it["edge"][0].numpy().astype(np.uint8), make_edge_target(it["mask"][0].numpy().astype(np.uint8), spec))
    with pytest.raises(ValueError, match="test split"):
        ChangeDetectionDataset(ms, "test", input_size=(32, 32), mask_encoding=dcfg["mask_encoding"], edge_spec=spec)
    assert "edge" not in ChangeDetectionDataset(ms, "val", input_size=(32, 32), mask_encoding=dcfg["mask_encoding"])[0]


def test_engine_logs_named_edge_components_and_aux_edge_f1_without_touching_official_prediction(synthetic):
    dcfg, ms, exp = synthetic
    cfg = make_cfg(dcfg, epochs=2)
    cfg["model"] = {"name": "tiny_edge_siamese", "width": 4, "edge_targets": {"method": "morph_gradient", "kernel": "ellipse", "kernel_size": 3}}
    execute_run(cfg, TinyEdgeSiameseAdapter({"width": 4}), family="test", device="cpu", experiments=exp)
    (rd,) = sorted(exp.glob("*/*/*/run_*"))
    rows = list(csv.DictReader(open(rd / "metrics" / "history.csv")))
    for col in ("train_semantic", "train_edge", "val_edge_head_f1", "val_f1", "val_bf1"):
        assert col in rows[0], col
    ft = json.loads((rd / "metrics" / "final_test.json").read_text())
    assert "edge_head_f1" not in ft and "bf1" in ft   # test result is semantic-mask metrics only

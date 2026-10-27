import numpy as np
import pytest

from cdbench.metrics import ConfusionAccumulator, metrics_from_counts


def run(pred, gt):
    acc = ConfusionAccumulator()
    acc.update(np.array(pred), np.array(gt))
    return acc.compute()


def test_perfect():
    m = run([[1, 0], [0, 1]], [[1, 0], [0, 1]])
    assert (m["precision"], m["recall"], m["f1"], m["iou"], m["oa"]) == (1, 1, 1, 1, 1)
    assert m["undefined"] == []


def test_all_background_both_empty_is_flagged_not_perfect():
    m = run(np.zeros((4, 4)), np.zeros((4, 4)))
    assert m["oa"] == 1.0
    assert m["f1"] == 0.0 and m["iou"] == 0.0  # explicit 0/0 convention
    assert {"precision", "recall", "f1", "iou"} <= set(m["undefined"])


def test_all_foreground():
    m = run(np.ones((4, 4)), np.ones((4, 4)))
    assert m["f1"] == 1.0 and m["tn"] == 0


def test_predict_all_foreground_on_empty_gt():
    m = run(np.ones((2, 2)), np.zeros((2, 2)))
    assert m["precision"] == 0.0 and m["fp"] == 4 and m["oa"] == 0.0
    assert "recall" in m["undefined"]


def test_one_positive_pixel_hit():
    gt = np.zeros((4, 4)); gt[1, 1] = 1
    m = run(gt, gt)
    assert m["tp"] == 1 and m["f1"] == 1.0 and m["oa"] == 1.0


def test_one_positive_pixel_missed_is_no_predicted_change():
    gt = np.zeros((4, 4)); gt[1, 1] = 1
    m = run(np.zeros((4, 4)), gt)
    assert m["tp"] == 0 and m["fn"] == 1 and m["recall"] == 0.0
    assert "precision" in m["undefined"]
    assert m["oa"] == pytest.approx(15 / 16)


def test_one_negative_pixel_false_positive():
    pred = np.zeros((4, 4)); pred[0, 0] = 1
    m = run(pred, np.zeros((4, 4)))
    assert m["fp"] == 1 and m["oa"] == pytest.approx(15 / 16)


def test_hand_computed_counts():
    # TP=2 FP=1 FN=3 TN=10
    m = metrics_from_counts(2, 1, 3, 10)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 5)
    assert m["f1"] == pytest.approx(0.5)  # 2TP/(2TP+FP+FN) = 4/8
    assert m["iou"] == pytest.approx(2 / 6)
    assert m["oa"] == pytest.approx(12 / 16)


def test_f1_is_changed_class_not_macro():
    # unchanged class dominates; macro-F1 would be ~0.95, changed-class F1 is 0.5
    m = metrics_from_counts(1, 1, 1, 997)
    assert m["f1"] == pytest.approx(0.5)


def test_f1_iou_identity_and_accumulation_not_batch_average():
    rng = np.random.default_rng(0)
    acc = ConfusionAccumulator()
    batch_f1 = []
    for scale in (0.02, 0.5):  # very different batches
        gt = rng.random((8, 32, 32)) < scale
        pred = rng.random((8, 32, 32)) < 0.3
        acc.update(pred, gt)
        batch_f1.append(metrics_from_counts(*ConfusionAccumulator_counts(pred, gt))["f1"])
    m = acc.compute()
    assert m["f1"] == pytest.approx(2 * m["iou"] / (1 + m["iou"]))
    assert m["f1"] != pytest.approx(np.mean(batch_f1))


def ConfusionAccumulator_counts(pred, gt):
    a = ConfusionAccumulator(); a.update(pred, gt)
    return a.tp, a.fp, a.fn, a.tn


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        ConfusionAccumulator().update(np.zeros((2, 2)), np.zeros((3, 3)))

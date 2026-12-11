import numpy as np
import pytest

from docbin.metrics import (
    PSNR_PERFECT,
    average,
    drd,
    evaluate_image,
    precision_recall_fmeasure,
    pseudo_fmeasure,
    psnr,
    read_dibco_weights,
)


def test_perfect_prediction():
    gt = np.zeros((16, 16), bool)
    gt[4:8, 2:14] = True
    m = evaluate_image(gt, gt)
    assert m.fmeasure == pytest.approx(100) and m.drd == 0 and m.psnr == PSNR_PERFECT


def test_precision_recall_fmeasure():
    gt = np.array([[1, 1, 0, 0]], bool)
    pred = np.array([[1, 0, 1, 0]], bool)
    p, r, f = precision_recall_fmeasure(pred, gt)
    assert (p, r, f) == pytest.approx((0.5, 0.5, 0.5))


def test_psnr_value():
    gt = np.zeros((10, 10), bool)
    pred = gt.copy()
    pred[0, :1] = True  # 1 wrong pixel out of 100 -> MSE 0.01 -> 20 dB
    assert psnr(pred, gt) == pytest.approx(20.0)


def test_drd_single_flipped_pixel():
    gt = np.zeros((16, 16), bool)
    gt[0:8, 0:4] = True  # only the top-left 8x8 block is non-uniform
    pred = gt.copy()
    pred[12, 12] = True  # isolated false positive surrounded by background
    # All 24 neighbours differ from the flipped value, so the distortion is the sum of the weights = 1.
    assert drd(pred, gt) == pytest.approx(1.0)


def test_pseudo_fmeasure_uses_weights():
    gt = np.array([[1, 1, 0, 0]], bool)
    pred = np.array([[1, 0, 1, 0]], bool)
    recall_w = np.array([[3.0, 1.0, 0, 0]])
    precision_w = np.array([[0, 0, 1.0, 0]])
    pp, pr, pf = pseudo_fmeasure(pred, gt, recall_w, precision_w)
    assert pr == pytest.approx(3 / 4)  # missed pixel has weight 1 out of 4
    assert pp == pytest.approx(1 / 3)  # false positive counts 1 + 1
    assert pf == pytest.approx(2 * pp * pr / (pp + pr))


def test_read_dibco_weights(tmp_path):
    path = tmp_path / "w.dat"
    path.write_text("0.000000  0.500000  \n1.000000  2.000000  ")
    assert read_dibco_weights(path, (2, 2)).tolist() == [[0, 0.5], [1, 2]]
    with pytest.raises(ValueError):
        read_dibco_weights(path, (3, 3))


def test_average_skips_missing_pseudo_metrics():
    gt = np.eye(4, dtype=bool)
    a = evaluate_image(gt, gt)
    b = evaluate_image(gt, gt, np.ones((4, 4)), np.zeros((4, 4)))
    mean = average([a, b])
    assert mean["fmeasure"] == pytest.approx(100) and mean["pseudo_fmeasure"] == pytest.approx(100)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2), bool), np.zeros((3, 3), bool))

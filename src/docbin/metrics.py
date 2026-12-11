"""DIBCO evaluation metrics.

All functions take boolean arrays where ``True`` marks **ink** (foreground) pixels.

* F-measure, precision and recall: ink is the positive class.
* PSNR: computed on the binary images, with peak value 1.
* DRD (Distance Reciprocal Distortion, Lu et al., 2004): 5x5 reciprocal-distance weights,
  normalized by the number of non-uniform 8x8 blocks of the ground truth.
* Pseudo F-measure (Ntirogiannis et al., 2013): needs the per-pixel recall/precision weights that the
  DIBCO organizers distribute with the ground truth (``*_RWeights.dat`` / ``*_PWeights.dat``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#: PSNR reported for a perfect prediction (the true value is infinite).
PSNR_PERFECT = 100.0


def _check(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground truth {gt.shape}")
    return pred, gt


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _f1(a: float, b: float) -> float:
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = _check(pred, gt)
    mse = np.mean(pred != gt)
    return PSNR_PERFECT if mse == 0 else float(10 * np.log10(1.0 / mse))


def precision_recall_fmeasure(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Precision, recall and F-measure in ``[0, 1]``, ink being the positive class."""
    pred, gt = _check(pred, gt)
    tp = np.sum(pred & gt)
    precision = _ratio(tp, pred.sum())
    recall = _ratio(tp, gt.sum())
    return precision, recall, _f1(precision, recall)


def _drd_weights() -> np.ndarray:
    i, j = np.mgrid[-2:3, -2:3]
    distance = np.hypot(i, j)
    weights = np.divide(1.0, distance, out=np.zeros_like(distance), where=distance > 0)
    return weights / weights.sum()


def drd(pred: np.ndarray, gt: np.ndarray, block_size: int = 8) -> float:
    """Distance Reciprocal Distortion (lower is better)."""
    pred, gt = _check(pred, gt)
    weights = torch.from_numpy(_drd_weights())[None, None]
    g = torch.from_numpy(gt.astype(np.float64))[None, None]

    # For every pixel: weighted sum of the 5x5 ground-truth neighbourhood (pixels outside the image
    # do not contribute) and the total weight inside the image.
    weighted_gt = F.conv2d(F.pad(g, (2, 2, 2, 2)), weights)[0, 0].numpy()
    weight_inside = F.conv2d(F.pad(torch.ones_like(g), (2, 2, 2, 2)), weights)[0, 0].numpy()

    # A flipped pixel with value v is penalized by sum_w |GT - v|.
    distortion = np.where(pred, weight_inside - weighted_gt, weighted_gt)
    total = distortion[pred != gt].sum()

    h, w = gt.shape
    hb, wb = h // block_size, w // block_size
    blocks = gt[: hb * block_size, : wb * block_size].reshape(hb, block_size, wb, block_size).sum(axis=(1, 3))
    non_uniform = np.sum((blocks > 0) & (blocks < block_size * block_size))
    return float(total / non_uniform) if non_uniform > 0 else 0.0


def pseudo_fmeasure(
    pred: np.ndarray, gt: np.ndarray, recall_weights: np.ndarray, precision_weights: np.ndarray
) -> tuple[float, float, float]:
    """Pseudo precision, pseudo recall and pseudo F-measure in ``[0, 1]``.

    Each pixel contributes ``1 + precision_weight`` to the pseudo precision and ``recall_weight``
    to the pseudo recall, as in the DIBCO evaluation tool.
    """
    pred, gt = _check(pred, gt)
    if recall_weights.shape != gt.shape or precision_weights.shape != gt.shape:
        raise ValueError("Weight maps must have the same shape as the ground truth")
    tp = pred & gt
    pw = 1.0 + precision_weights
    pseudo_precision = _ratio(np.sum(pw[tp]), np.sum(pw[pred]))
    pseudo_recall = _ratio(np.sum(recall_weights[tp]), np.sum(recall_weights[gt]))
    return pseudo_precision, pseudo_recall, _f1(pseudo_precision, pseudo_recall)


def read_dibco_weights(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """Read a DIBCO ``*_RWeights.dat`` / ``*_PWeights.dat`` file (whitespace-separated, row-major)."""
    values = np.array(Path(path).read_text().split(), dtype=np.float64)
    if values.size != shape[0] * shape[1]:
        raise ValueError(f"{path} has {values.size} values, expected {shape[0] * shape[1]}")
    return values.reshape(shape)


@dataclass
class ImageMetrics:
    """Metrics of one image. Percentages are in ``[0, 100]``, PSNR in dB."""

    fmeasure: float
    precision: float
    recall: float
    psnr: float
    drd: float
    pseudo_fmeasure: float | None = None
    pseudo_precision: float | None = None
    pseudo_recall: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return asdict(self)


def evaluate_image(
    pred: np.ndarray,
    gt: np.ndarray,
    recall_weights: np.ndarray | None = None,
    precision_weights: np.ndarray | None = None,
) -> ImageMetrics:
    """All metrics for one image; the pseudo metrics are computed only when both weight maps are given."""
    precision, recall, fm = precision_recall_fmeasure(pred, gt)
    metrics = ImageMetrics(
        fmeasure=100 * fm,
        precision=100 * precision,
        recall=100 * recall,
        psnr=psnr(pred, gt),
        drd=drd(pred, gt),
    )
    if recall_weights is not None and precision_weights is not None:
        pp, pr, pfm = pseudo_fmeasure(pred, gt, recall_weights, precision_weights)
        metrics.pseudo_fmeasure, metrics.pseudo_precision, metrics.pseudo_recall = 100 * pfm, 100 * pp, 100 * pr
    return metrics


def average(metrics: list[ImageMetrics]) -> dict[str, float]:
    """Mean of each metric over images (DIBCO convention); metrics missing for some image are skipped."""
    if not metrics:
        return {}
    keys = metrics[0].as_dict().keys()
    result = {}
    for key in keys:
        values = [m.as_dict()[key] for m in metrics if m.as_dict()[key] is not None]
        if values:
            result[key] = float(np.mean(values))
    return result

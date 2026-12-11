"""Evaluate a binarizer on a folder of images with ground truth."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from docbin.data.datasets import EvaluationDataset
from docbin.inference import Binarizer
from docbin.metrics import ImageMetrics, average, evaluate_image, read_dibco_weights

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    per_image: dict[str, ImageMetrics] = field(default_factory=dict)

    @property
    def mean(self) -> dict[str, float]:
        return average(list(self.per_image.values()))


def find_pseudo_weights(weights_dir: Path, image_name: str) -> tuple[Path, Path] | None:
    """Locate the DIBCO weight files of an image (``<stem>_gt_RWeights.dat`` or ``<stem>_RWeights.dat``)."""
    stem = Path(image_name).stem
    for prefix in (f"{stem}_gt", stem):
        recall, precision = weights_dir / f"{prefix}_RWeights.dat", weights_dir / f"{prefix}_PWeights.dat"
        if recall.is_file() and precision.is_file():
            return recall, precision
    return None


def evaluate(
    binarizer: Binarizer,
    dataset: EvaluationDataset,
    pseudo_weights_dir: str | Path | None = None,
    save_dir: str | Path | None = None,
) -> EvaluationResult:
    """Binarize every image of ``dataset`` and compute the DIBCO metrics.

    Args:
        pseudo_weights_dir: folder with the DIBCO ``*_RWeights.dat`` / ``*_PWeights.dat`` files; when given,
            the pseudo F-measure is computed too.
        save_dir: if given, the binarized images are saved there as PNG.
    """
    result = EvaluationResult()
    weights_dir = Path(pseudo_weights_dir) if pseudo_weights_dir else None
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for index in range(len(dataset)):
        image, gt, name = dataset[index]
        background = binarizer.predict(image)[0] > binarizer.threshold
        pred_ink = background.numpy() == 0
        gt_ink = gt[0].numpy() <= 0.5

        recall_w = precision_w = None
        if weights_dir is not None:
            files = find_pseudo_weights(weights_dir, name)
            if files is None:
                logger.warning("No pseudo F-measure weights for %s in %s", name, weights_dir)
            else:
                recall_w = read_dibco_weights(files[0], gt_ink.shape)
                precision_w = read_dibco_weights(files[1], gt_ink.shape)

        result.per_image[name] = evaluate_image(pred_ink, gt_ink, recall_w, precision_w)
        logger.info("%s: %s", name, _format(result.per_image[name].as_dict()))

        if save_dir:
            from PIL import Image

            Image.fromarray((~pred_ink).astype(np.uint8) * 255, mode="L").save(
                Path(save_dir) / f"{Path(name).stem}.png"
            )

    return result


def _format(metrics: dict[str, float | None]) -> str:
    return ", ".join(f"{k}={v:.3f}" for k, v in metrics.items() if v is not None)

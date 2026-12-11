"""Cut the DIBCO training images into overlapping patches.

Expected input layout (one sub-folder per DIBCO edition, ground truth with the same file names)::

    <images>/2009/1.png   <ground_truth>/2009/1.png
    <images>/2010/...     <ground_truth>/2010/...

The held-out year is skipped, so that it can be used for testing (leave-one-year-out protocol).
Patches that cross the right or bottom border are padded with white.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from docbin.data.datasets import find_ground_truth, list_images

logger = logging.getLogger(__name__)


def iter_patches(image: np.ndarray, patch_size: int, stride: int, fill: int = 255):
    """Yield ``patch_size`` x ``patch_size`` patches every ``stride`` pixels, padding the borders with ``fill``."""
    height, width = image.shape[:2]
    for top in range(0, height, stride):
        for left in range(0, width, stride):
            patch = np.full((patch_size, patch_size) + image.shape[2:], fill, dtype=image.dtype)
            crop = image[top : top + patch_size, left : left + patch_size]
            patch[: crop.shape[0], : crop.shape[1]] = crop
            yield patch


def create_training_patches(
    images_root: str | Path,
    gt_root: str | Path,
    output: str | Path,
    held_out: str | None,
    patch_size: int = 384,
    stride: int = 192,
    overwrite: bool = False,
) -> int:
    """Write patches to ``<output>/train`` and ``<output>/train_gt``; returns the number of patches."""
    images_root, gt_root, output = Path(images_root), Path(gt_root), Path(output)
    train_dir, gt_dir = output / "train", output / "train_gt"
    for folder in (train_dir, gt_dir):
        if folder.exists() and any(folder.iterdir()) and not overwrite:
            raise FileExistsError(f"{folder} is not empty (use overwrite=True to add patches anyway)")
        folder.mkdir(parents=True, exist_ok=True)

    years = sorted(p.name for p in images_root.iterdir() if p.is_dir())
    if held_out is not None and held_out not in years:
        raise ValueError(f"Held-out year {held_out} not found in {images_root} (found: {', '.join(years)})")

    count = 0
    for year in years:
        if year == held_out:
            logger.info("Skipping held-out year %s", year)
            continue
        for image_path in list_images(images_root / year):
            gt_path = find_ground_truth(image_path, gt_root / year)
            image = np.asarray(Image.open(image_path).convert("RGB"))
            gt = np.asarray(Image.open(gt_path).convert("L"))
            if image.shape[:2] != gt.shape:
                raise ValueError(f"Size mismatch between {image_path} and {gt_path}")
            for img_patch, gt_patch in zip(
                iter_patches(image, patch_size, stride), iter_patches(gt, patch_size, stride), strict=True
            ):
                Image.fromarray(img_patch).save(train_dir / f"{count}.png")
                Image.fromarray(gt_patch).save(gt_dir / f"{count}.png")
                count += 1
        logger.info("Processed %s (%d patches so far)", year, count)
    return count

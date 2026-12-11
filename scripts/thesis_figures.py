"""Generate the illustrative figures of the thesis (classic thresholds, patch merging, augmentation, ...).

Requires the optional dependencies: ``pip install -e ".[figures]"``.

Example:
    python scripts/thesis_figures.py --image dataset/training/original/2014/1.png \
        --ground-truth dataset/training/ground_truth/2014/1.png --output results/figures
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.filters import threshold_niblack, threshold_otsu, threshold_sauvola
from torchvision.transforms import Compose

from docbin.data.transforms import ColorJitter, RandomCrop, RandomHorizontalFlip, RandomRotation, RandomVerticalFlip

logger = logging.getLogger("thesis_figures")


def save(image: np.ndarray | Image.Image, folder: Path, name: str) -> None:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    path = folder / f"{name}.png"
    image.save(path)
    logger.info("Saved %s", path)


def classic_thresholds(gray: np.ndarray, folder: Path, window_size: int = 15, k: float = 0.8) -> None:
    """Global (Otsu) and local (Niblack, Sauvola, adaptive Gaussian) thresholding baselines."""
    save((gray > threshold_otsu(gray)) * 255, folder, "otsu_binarization")
    save((gray > threshold_niblack(gray, window_size=window_size, k=k)) * 255, folder, "niblack_binarization")
    save((gray > threshold_sauvola(gray, window_size=window_size)) * 255, folder, "sauvola_binarization")
    for block in (31, 63):
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)
        save(adaptive, folder, f"adaptive_gaussian_binarization_{block}")


def enhancement(rgb: np.ndarray, gray: np.ndarray, folder: Path, alpha: float = 1.5, beta: int = 0) -> None:
    """Histogram equalization and linear contrast stretching."""
    save(cv2.equalizeHist(gray), folder, "equalized_image")
    save(alpha * rgb.astype(np.float64) + beta, folder, "enhanced_image")


def fourier_spectrum(gray: np.ndarray, folder: Path, angle: float = 45) -> None:
    """Log-magnitude spectrum of the image and of a rotated copy: rotating text rotates its spectrum."""
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D(center=(width / 2, height / 2), angle=angle, scale=1)
    rotated = cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    for name, image in (("original", gray), ("rotated", rotated)):
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))
        save(image, folder, name)
        save(255 * spectrum / spectrum.max(), folder, f"spectrum_{name}")


def patch_merge(image_a: Path, image_b: Path, gt_a: Path, gt_b: Path, folder: Path) -> None:
    """The patch-merging augmentation: pixel-wise minimum of two patches and of their ground truths."""
    images = [np.asarray(Image.open(p).convert("RGB")) for p in (image_a, image_b)]
    gts = [np.asarray(Image.open(p).convert("L")) for p in (gt_a, gt_b)]
    # Training patches all have the same size; arbitrary images are cropped to the common area.
    h = min(i.shape[0] for i in images)
    w = min(i.shape[1] for i in images)
    images, gts = [i[:h, :w] for i in images], [g[:h, :w] for g in gts]
    save(np.minimum(*images), folder, "merge_image")
    save(np.minimum(*gts), folder, "merge_gt")


def augmentation(image: Path, gt: Path, folder: Path, patch_size: int = 512) -> None:
    transform = Compose(
        [
            RandomCrop(patch_size),
            ColorJitter(brightness=0.5, contrast=0.5, hue=0.5, saturation=0.5),
            RandomHorizontalFlip(),
            RandomVerticalFlip(),
            RandomRotation((0, 360)),
        ]
    )
    out = transform({"image": Image.open(image).convert("RGB"), "gt": Image.open(gt).convert("L")})
    save(out["image"], folder, "augmented_image")
    save(out["gt"], folder, "augmented_gt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="degraded document image")
    parser.add_argument("--ground-truth", type=Path, required=True, help="its ground truth")
    parser.add_argument("--merge-with", type=Path, nargs=2, metavar=("IMAGE", "GT"), help="second patch to merge")
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    args.output.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    gray = np.asarray(Image.open(args.image).convert("L"))

    classic_thresholds(gray, args.output)
    enhancement(rgb, gray, args.output)
    fourier_spectrum(gray, args.output)
    augmentation(args.image, args.ground_truth, args.output, patch_size=min(512, *gray.shape))
    if args.merge_with:
        patch_merge(args.image, args.merge_with[0], args.ground_truth, args.merge_with[1], args.output)


if __name__ == "__main__":
    main()

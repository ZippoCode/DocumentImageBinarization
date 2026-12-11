"""Datasets of (degraded image, ground truth) pairs."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    """Image files of a folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder {folder} not found")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def find_ground_truth(image: Path, gt_folder: Path) -> Path:
    """Ground truth of ``image``: same file name, or the same stem with a ``_gt`` suffix (DIBCO naming)."""
    candidate = gt_folder / image.name
    if candidate.is_file():
        return candidate
    for stem in (image.stem, f"{image.stem}_gt"):
        for ext in IMAGE_EXTENSIONS:
            for suffix in (ext, ext.upper()):
                candidate = gt_folder / f"{stem}{suffix}"
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(f"No ground truth for {image.name} in {gt_folder}")


def pair_images(image_folder: str | Path, gt_folder: str | Path) -> list[tuple[Path, Path]]:
    gt_folder = Path(gt_folder)
    return [(image, find_ground_truth(image, gt_folder)) for image in list_images(image_folder)]


class TrainingDataset(Dataset):
    """Training patches with paired augmentation.

    With ``merge=True`` every sample is overlaid (pixel-wise minimum) with another random patch, for
    both image and ground truth: the "patch merging" augmentation of the thesis, which creates new
    combinations of text and degradation.
    """

    def __init__(
        self,
        image_folder: str | Path,
        gt_folder: str | Path,
        transform: Callable[[dict], dict] | None = None,
        merge: bool = True,
    ):
        self.pairs = pair_images(image_folder, gt_folder)
        if not self.pairs:
            raise ValueError(f"No images found in {image_folder}")
        self.transform = transform
        self.merge = merge

    def __len__(self) -> int:
        return len(self.pairs)

    def _load(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, gt_path = self.pairs[index]
        sample = {"image": Image.open(image_path).convert("RGB"), "gt": Image.open(gt_path).convert("L")}
        if self.transform:
            sample = self.transform(sample)
        image, gt = sample["image"], sample["gt"]
        if not torch.is_tensor(image):
            image, gt = TF.to_tensor(image), TF.to_tensor(gt)
        return image, gt

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, gt = self._load(index)
        if self.merge:
            other_image, other_gt = self._load(random.randrange(len(self.pairs)))
            image, gt = torch.minimum(image, other_image), torch.minimum(gt, other_gt)
        return image, gt


class EvaluationDataset(Dataset):
    """Full-size images with their ground truth, for validation and evaluation.

    Items are ``(image, gt, name)``: a ``(3, H, W)`` tensor, a ``(1, H, W)`` tensor and the file name.
    """

    def __init__(self, image_folder: str | Path, gt_folder: str | Path):
        self.pairs = pair_images(image_folder, gt_folder)
        if not self.pairs:
            raise ValueError(f"No images found in {image_folder}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path, gt_path = self.pairs[index]
        with Image.open(image_path) as image, Image.open(gt_path) as gt:
            return TF.to_tensor(image.convert("RGB")), TF.to_tensor(gt.convert("L")), image_path.name

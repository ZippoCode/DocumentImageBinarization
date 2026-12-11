"""Paired data augmentation: geometric transforms are applied identically to image and ground truth.

Every transform takes and returns a ``{"image": ..., "gt": ...}`` dictionary.
"""

from __future__ import annotations

import random
from typing import Any

from torchvision import transforms
from torchvision.transforms import functional as TF

Sample = dict[str, Any]

AUGMENTATIONS = ("default", "gaussian", "equalize_contrast")


class ToTensor:
    def __call__(self, sample: Sample) -> Sample:
        return {"image": TF.to_tensor(sample["image"]), "gt": TF.to_tensor(sample["gt"])}


class ColorJitter(transforms.ColorJitter):
    """Photometric jitter, applied to the image only."""

    def __call__(self, sample: Sample) -> Sample:
        return {"image": super().__call__(sample["image"]), "gt": sample["gt"]}


class GaussianBlur(transforms.GaussianBlur):
    """Gaussian blur, applied to the image only."""

    def __call__(self, sample: Sample) -> Sample:
        sigma = self.get_params(self.sigma[0], self.sigma[1])
        image = TF.gaussian_blur(sample["image"], kernel_size=list(self.kernel_size), sigma=[sigma, sigma])
        return {"image": image, "gt": sample["gt"]}


class RandomEqualize(transforms.RandomEqualize):
    """Histogram equalization of the image with probability ``p``."""

    def __call__(self, sample: Sample) -> Sample:
        image = TF.equalize(sample["image"]) if random.random() < self.p else sample["image"]
        return {"image": image, "gt": sample["gt"]}


class RandomCrop(transforms.RandomCrop):
    def __init__(self, size: int):
        super().__init__(size=size)

    def __call__(self, sample: Sample) -> Sample:
        i, j, h, w = self.get_params(sample["image"], output_size=self.size)
        return {"image": TF.crop(sample["image"], i, j, h, w), "gt": TF.crop(sample["gt"], i, j, h, w)}


class RandomHorizontalFlip(transforms.RandomHorizontalFlip):
    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            return {"image": TF.hflip(sample["image"]), "gt": TF.hflip(sample["gt"])}
        return sample


class RandomVerticalFlip(transforms.RandomVerticalFlip):
    def __call__(self, sample: Sample) -> Sample:
        if random.random() < self.p:
            return {"image": TF.vflip(sample["image"]), "gt": TF.vflip(sample["gt"])}
        return sample


class RandomRotation(transforms.RandomRotation):
    """Rotation by the same random angle; the uncovered corners are filled with white background."""

    def __call__(self, sample: Sample) -> Sample:
        angle = self.get_params(self.degrees)
        image = TF.rotate(sample["image"], angle, fill=[255, 255, 255])
        gt = TF.invert(TF.rotate(TF.invert(sample["gt"]), angle))
        return {"image": image, "gt": gt}


def build_train_transform(augmentation: str, patch_size: int) -> transforms.Compose:
    """Training augmentation pipeline used in the thesis.

    ``augmentation`` selects an extra first step: ``"default"`` (none), ``"gaussian"`` (blur) or
    ``"equalize_contrast"`` (histogram equalization).
    """
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation {augmentation!r}. Available: {', '.join(AUGMENTATIONS)}")

    steps: list[Any] = []
    if augmentation == "gaussian":
        steps.append(GaussianBlur(kernel_size=(3, 5), sigma=(0.3, 1.5)))
    elif augmentation == "equalize_contrast":
        steps.append(RandomEqualize())
    steps += [
        ColorJitter(brightness=0.5, contrast=0.5, hue=0.5, saturation=0.5),
        RandomRotation((0, 360)),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        RandomCrop(patch_size),
        ToTensor(),
    ]
    return transforms.Compose(steps)

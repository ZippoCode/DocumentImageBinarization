"""High-level inference API."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

from docbin.checkpoints import DEFAULT_PRETRAINED, PRETRAINED, download_pretrained, load_checkpoint
from docbin.models import build_model
from docbin.tiling import merge_tiles, split_into_tiles

ImageInput = str | Path | Image.Image | np.ndarray

#: Decision threshold on the network output. The network ends with ``tanh`` and was trained with
#: ``BCEWithLogitsLoss``; all results in the thesis were computed with this threshold.
DEFAULT_THRESHOLD = 0.5


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """``"auto"`` (or ``None``) selects CUDA when available, otherwise the CPU."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _to_tensor(image: ImageInput) -> torch.Tensor:
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            image = img.convert("RGB")
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise TypeError(f"Unsupported image type {type(image)}")
    return TF.to_tensor(image.convert("RGB"))


class Binarizer:
    """Binarize document images with a trained network.

    Example:
        >>> binarizer = Binarizer.from_pretrained()
        >>> binarizer.binarize("page.png").save("page_bin.png")

    Args:
        model: the network; it is moved to ``device`` and switched to evaluation mode.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"`` or a :class:`torch.device`.
        patch_size: side of the square tiles the image is cut into (a multiple of 16).
        threshold: decision threshold on the network output (pixels above it are background).
        batch_size: number of tiles processed at once.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device | None = "auto",
        patch_size: int = 512,
        threshold: float = DEFAULT_THRESHOLD,
        batch_size: int = 4,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if patch_size <= 0 or patch_size % 16:
            raise ValueError(f"patch_size must be a positive multiple of 16, got {patch_size}")
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.patch_size = patch_size
        self.threshold = threshold
        self.batch_size = batch_size

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        network_config: Mapping[str, Any] | None = None,
        device: str | torch.device | None = "auto",
        **kwargs: Any,
    ) -> Binarizer:
        """Build the network from ``network_config`` and load the weights stored in ``path``."""
        model = build_model(network_config)
        load_checkpoint(model, path)
        return cls(model, device=device, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        name: str = DEFAULT_PRETRAINED,
        cache_dir: str | Path | None = None,
        device: str | torch.device | None = "auto",
        **kwargs: Any,
    ) -> Binarizer:
        """Download (once) one of the released models and build a binarizer.

        The tile size defaults to the patch size the model was trained with.
        """
        path = download_pretrained(name, cache_dir)
        kwargs.setdefault("patch_size", PRETRAINED[name].patch_size)
        return cls.from_checkpoint(path, device=device, **kwargs)

    @torch.no_grad()
    def predict(self, image: ImageInput | torch.Tensor) -> torch.Tensor:
        """Raw network output for a whole image, as a ``(1, H, W)`` tensor on the CPU.

        ``image`` can be a path, a PIL image, a ``uint8`` array or a ``(3, H, W)`` tensor in ``[0, 1]``.
        """
        tensor = image if isinstance(image, torch.Tensor) else _to_tensor(image)
        _, height, width = tensor.shape
        tiles, grid = split_into_tiles(tensor, self.patch_size, fill=1.0)

        outputs = [self.model(batch.to(self.device)).cpu() for batch in torch.split(tiles, self.batch_size)]
        return merge_tiles(torch.cat(outputs), grid, (height, width))

    def binarize(self, image: ImageInput | torch.Tensor) -> Image.Image:
        """Binarize an image: returns a grayscale PIL image with ink at 0 and background at 255."""
        background = self.predict(image)[0] > self.threshold
        return Image.fromarray(background.numpy().astype(np.uint8) * 255, mode="L")

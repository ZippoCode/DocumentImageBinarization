"""Loading and saving model checkpoints, and downloading the pre-trained weights."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PretrainedWeights:
    """A released checkpoint hosted on the Hugging Face Hub."""

    filename: str
    sha256: str
    patch_size: int
    description: str

    @property
    def url(self) -> str:
        return f"{HF_REPO_URL}/resolve/main/{self.filename}"


HF_REPO_URL = "https://huggingface.co/zetahug/document_image_binarization"

PRETRAINED: dict[str, PretrainedWeights] = {
    "ffc9-hdibco2018-patch512": PretrainedWeights(
        filename="ffc9_hdibco2018_patch512.pth",
        sha256="d56742b8c213d9f07cd0725121a7fa7cde313c392c0c8034107c00e5c23f4c6b",
        patch_size=512,
        description="9 FFC blocks, trained on 512x512 patches with H-DIBCO 2018 held out",
    ),
    "ffc9-hdibco2018-patch256": PretrainedWeights(
        filename="ffc9_hdibco2018_patch256.pth",
        sha256="df2ac1836699b12ba5b72655e54a9f8c4ce072cd9a8b65a8cfdde6b3259787d0",
        patch_size=256,
        description="9 FFC blocks, trained on 256x256 patches with H-DIBCO 2018 held out",
    ),
}

DEFAULT_PRETRAINED = "ffc9-hdibco2018-patch512"


def default_cache_dir() -> Path:
    """Directory where downloaded weights are stored (``$DOCBIN_CACHE`` or the torch hub directory)."""
    env = os.environ.get("DOCBIN_CACHE")
    return Path(env) if env else Path(torch.hub.get_dir()) / "docbin"


def download_pretrained(name: str = DEFAULT_PRETRAINED, cache_dir: str | Path | None = None) -> Path:
    """Download a released checkpoint (once) and return its local path.

    The SHA-256 of the downloaded file is checked against the expected value.
    """
    if name not in PRETRAINED:
        raise KeyError(f"Unknown pre-trained model {name!r}. Available: {', '.join(PRETRAINED)}")
    weights = PRETRAINED[name]
    directory = Path(cache_dir) if cache_dir else default_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / weights.filename
    if not destination.exists():
        logger.info("Downloading %s to %s", weights.url, destination)
        torch.hub.download_url_to_file(weights.url, str(destination), hash_prefix=weights.sha256, progress=True)
    return destination


def load_checkpoint(model: nn.Module, path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load the weights stored under the ``model`` key of a checkpoint into ``model``.

    Returns the whole checkpoint dictionary, so callers can read the training metadata
    (``epoch``, ``best_psnr``, ...).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint {path} not found")
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    logger.info("Loaded checkpoint %s", path)
    return checkpoint


def save_checkpoint(path: str | Path, model: nn.Module, **metadata: Any) -> None:
    """Save ``model`` weights plus any extra metadata (epoch, best PSNR, optimizer state, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), **metadata}, path)
    logger.info("Saved checkpoint %s", path)

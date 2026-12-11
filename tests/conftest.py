from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from docbin.checkpoints import save_checkpoint
from docbin.models import build_model

REPO_ROOT = Path(__file__).resolve().parents[1]

#: One FFC block keeps the tests fast; the layer types are the same as in the released 9-block model.
SMALL_NETWORK = {"block_number": 1}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def small_model():
    return build_model(SMALL_NETWORK)


@pytest.fixture
def small_checkpoint(tmp_path, small_model):
    path = tmp_path / "small.pth"
    save_checkpoint(path, small_model, epoch=1, best_psnr=0.0)
    return path


def make_document(height: int, width: int, seed: int = 0) -> tuple[Image.Image, Image.Image]:
    """A synthetic 'document': light noisy background with dark horizontal strokes, plus its ground truth."""
    rng = np.random.default_rng(seed)
    gt = np.full((height, width), 255, dtype=np.uint8)
    for row in range(4, height - 4, 12):
        gt[row : row + 3, 4 : width - 4] = 0
    image = np.where(gt[..., None] == 0, 40, 210).astype(np.int16) + rng.integers(-20, 20, (height, width, 3))
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)), Image.fromarray(gt)


@pytest.fixture
def document_folders(tmp_path):
    """Folders with a few synthetic images and ground truths (DIBCO naming for the ground truth)."""
    images, gts = tmp_path / "images", tmp_path / "gt"
    images.mkdir()
    gts.mkdir()
    for i, (h, w) in enumerate([(70, 90), (64, 64), (50, 130)]):
        image, gt = make_document(h, w, seed=i)
        image.save(images / f"{i}.png")
        gt.save(gts / f"{i}_gt.png")
    return images, gts

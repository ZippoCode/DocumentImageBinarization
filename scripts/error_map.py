"""Average error map inside a patch: where, within a tile, does the model make its mistakes?

The model is run on random crops of the given images; the absolute errors are accumulated per pixel
position and normalized. Errors concentrated on the borders show the edge effect of tiling.

Requires the optional dependencies: ``pip install -e ".[figures]"``.

Example:
    python scripts/error_map.py --images dataset/training/original/2018 \
        --ground-truth dataset/training/ground_truth/2018 --weights ffc9-hdibco2018-patch256 --patch-size 256
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from docbin.checkpoints import PRETRAINED, download_pretrained
from docbin.data.datasets import TrainingDataset
from docbin.data.transforms import RandomCrop, ToTensor
from docbin.inference import DEFAULT_THRESHOLD, resolve_device
from docbin.models import build_model

logger = logging.getLogger("error_map")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--weights", default="ffc9-hdibco2018-patch256", help="checkpoint file or released model")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=1000, help="number of random crops")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/error_map.png"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    device = resolve_device(args.device)
    weights = download_pretrained(args.weights) if args.weights in PRETRAINED else Path(args.weights)
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True)["model"])
    model.to(device).eval()

    transform = Compose([RandomCrop(args.patch_size), ToTensor()])
    dataset = TrainingDataset(args.images, args.ground_truth, transform=transform, merge=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    error = torch.zeros(args.patch_size, args.patch_size)
    seen = 0
    with torch.no_grad():
        while seen < args.samples:
            for images, gts in loader:
                outputs = model(images.to(device)).cpu()
                pred_ink = outputs <= DEFAULT_THRESHOLD
                gt_ink = gts <= 0.5
                error += (pred_ink != gt_ink).float().sum(dim=(0, 1))
                seen += len(images)
                if seen >= args.samples:
                    break
            logger.info("%d/%d crops", min(seen, args.samples), args.samples)

    error /= seen
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.imshow(error.numpy(), cmap="inferno")
    plt.colorbar(label="error rate")
    plt.xlabel("column within the patch")
    plt.ylabel("row within the patch")
    plt.title("Error distribution inside a patch")
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    logger.info("Saved %s", args.output)


if __name__ == "__main__":
    main()

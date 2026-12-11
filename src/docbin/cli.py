"""Command line interface: ``docbin binarize | evaluate | train | make-patches``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from docbin import __version__

logger = logging.getLogger("docbin")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _load_binarizer(args: argparse.Namespace):
    from docbin.checkpoints import PRETRAINED
    from docbin.inference import Binarizer
    from docbin.models import load_network_config

    kwargs = {"device": args.device, "threshold": args.threshold, "batch_size": args.batch_size}
    if args.patch_size:
        kwargs["patch_size"] = args.patch_size

    if args.weights in PRETRAINED:
        if args.network_config:
            raise SystemExit("--network-config can only be used with a local checkpoint file")
        binarizer = Binarizer.from_pretrained(args.weights, **kwargs)
    else:
        path = Path(args.weights)
        if not path.is_file():
            raise SystemExit(f"{args.weights} is neither a checkpoint file nor one of: {', '.join(PRETRAINED)}")
        network_config = load_network_config(args.network_config) if args.network_config else None
        binarizer = Binarizer.from_checkpoint(path, network_config, **kwargs)

    logger.info("Using %s device, %dx%d tiles", binarizer.device, binarizer.patch_size, binarizer.patch_size)
    return binarizer


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    from docbin.checkpoints import DEFAULT_PRETRAINED, PRETRAINED

    parser.add_argument(
        "-w",
        "--weights",
        default=DEFAULT_PRETRAINED,
        help=f"checkpoint file, or a released model downloaded on first use: {', '.join(PRETRAINED)} "
        f"(default: {DEFAULT_PRETRAINED})",
    )
    parser.add_argument("--network-config", help="network YAML for a checkpoint with a non-default architecture")
    parser.add_argument("--patch-size", type=int, help="tile size (default: the training patch size, else 512)")
    parser.add_argument("--threshold", type=float, default=0.5, help="decision threshold (default: 0.5)")
    parser.add_argument("--batch-size", type=int, default=4, help="tiles per forward pass (default: 4)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: auto)")


def cmd_binarize(args: argparse.Namespace) -> int:
    binarizer = _load_binarizer(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for image in args.images:
        image = Path(image)
        if not image.is_file():
            logger.error("Image %s not found", image)
            return 1
        destination = output / f"{image.stem}_bin.png"
        binarizer.binarize(image).save(destination)
        logger.info("Saved %s", destination)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from docbin.data.datasets import EvaluationDataset
    from docbin.evaluation import evaluate

    binarizer = _load_binarizer(args)
    dataset = EvaluationDataset(args.images, args.ground_truth)
    result = evaluate(binarizer, dataset, pseudo_weights_dir=args.pseudo_weights, save_dir=args.save_dir)

    labels = {
        "fmeasure": "F-measure",
        "pseudo_fmeasure": "pseudo F-measure",
        "psnr": "PSNR (dB)",
        "drd": "DRD",
        "precision": "Precision",
        "recall": "Recall",
        "pseudo_precision": "pseudo Precision",
        "pseudo_recall": "pseudo Recall",
    }
    mean = result.mean
    print(f"\nMean over {len(result.per_image)} images:")
    for key, label in labels.items():
        if key in mean:
            print(f"  {label:<18} {mean[key]:8.3f}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from docbin.models import build_model, load_network_config
    from docbin.training import Trainer, TrainingConfig

    config = TrainingConfig.from_yaml(args.config)
    network_config = load_network_config(args.network_config) if args.network_config else None
    experiment = args.experiment or Path(args.config).stem

    callbacks = []
    if args.wandb:
        from docbin.training.wandb_logger import WandbLogger

        callbacks.append(WandbLogger(experiment, config, project=args.wandb_project, entity=args.wandb_entity))

    trainer = Trainer(build_model(network_config), config, experiment, device=args.device, callbacks=callbacks)
    if args.resume:
        trainer.resume()
    best = trainer.fit()
    logger.info("Best validation PSNR: %.3f - checkpoint: %s", best, trainer.best_path)
    return 0


def cmd_make_patches(args: argparse.Namespace) -> int:
    from docbin.data.patches import create_training_patches

    count = create_training_patches(
        args.images,
        args.ground_truth,
        args.output,
        held_out=args.held_out,
        patch_size=args.patch_size,
        stride=args.stride,
        overwrite=args.overwrite,
    )
    logger.info("Wrote %d patches to %s", count, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docbin", description="Document image binarization with Fast Fourier Convolution"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("binarize", help="binarize one or more images")
    p.add_argument("images", nargs="+", help="input images")
    p.add_argument("-o", "--output", default="results", help="output folder (default: results)")
    _add_model_arguments(p)
    p.set_defaults(func=cmd_binarize)

    p = sub.add_parser("evaluate", help="compute the DIBCO metrics on a folder with ground truth")
    p.add_argument("--images", required=True, help="folder with the degraded images")
    p.add_argument("--ground-truth", required=True, help="folder with the ground truth (same names or <name>_gt)")
    p.add_argument("--pseudo-weights", help="folder with the DIBCO *_RWeights.dat / *_PWeights.dat files")
    p.add_argument("--save-dir", help="save the binarized images to this folder")
    _add_model_arguments(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("train", help="train a model from a YAML configuration")
    p.add_argument("config", help="training configuration (see configs/training)")
    p.add_argument("--network-config", help="network YAML (default: 9 FFC blocks)")
    p.add_argument("--experiment", help="experiment name, used for checkpoint files (default: config file name)")
    p.add_argument("--resume", action="store_true", help="resume from <checkpoint_dir>/<experiment>_last.pth")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: auto)")
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    p.add_argument("--wandb-project", default="document-image-binarization")
    p.add_argument("--wandb-entity", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("make-patches", help="cut the training images into patches, leaving one year out")
    p.add_argument("--images", required=True, help="root with one sub-folder of degraded images per year")
    p.add_argument("--ground-truth", required=True, help="root with one sub-folder of ground truth per year")
    p.add_argument("--output", required=True, help="output folder (train/ and train_gt/ are created inside)")
    p.add_argument("--held-out", help="year excluded from training, e.g. 2018")
    p.add_argument("--patch-size", type=int, default=384, help="patch size (default: 384)")
    p.add_argument("--stride", type=int, default=192, help="stride between patches (default: 192)")
    p.add_argument("--overwrite", action="store_true", help="write into non-empty output folders")
    p.set_defaults(func=cmd_make_patches)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""Training loop with validation, best/last checkpoints and early stopping on validation PSNR."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from docbin.checkpoints import save_checkpoint
from docbin.data.datasets import EvaluationDataset, TrainingDataset
from docbin.data.transforms import build_train_transform
from docbin.inference import Binarizer, resolve_device
from docbin.metrics import psnr
from docbin.training.config import TrainingConfig
from docbin.training.losses import make_criterion, make_optimizer

logger = logging.getLogger(__name__)

EpochCallback = Callable[[int, dict[str, Any]], None]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainingState:
    epoch: int = 0
    best_psnr: float = 0.0
    epochs_without_improvement: int = 0


class Trainer:
    """Train a binarization network.

    After every epoch the model is evaluated on the full validation images (tiled as at inference
    time). The checkpoint with the best validation PSNR is kept as ``<experiment>_best.pth``; the
    latest state, including the optimizer, as ``<experiment>_last.pth`` (used to resume). Training
    stops early after ``patience`` epochs without improvement.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        experiment: str,
        device: str | torch.device | None = "auto",
        callbacks: list[EpochCallback] | None = None,
    ):
        self.config = config
        self.experiment = experiment
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.callbacks = callbacks or []

        opt = config.training
        if opt.seed is not None:
            seed_everything(opt.seed)

        transform = build_train_transform(config.data.augmentation, config.data.patch_size)
        self.train_dataset = TrainingDataset(
            config.data.train_images, config.data.train_ground_truth, transform, merge=config.data.merge_patches
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=opt.batch_size,
            shuffle=True,
            num_workers=opt.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=False,
        )
        self.valid_dataset = EvaluationDataset(config.data.valid_images, config.data.valid_ground_truth)
        logger.info("Training patches: %d - validation images: %d", len(self.train_dataset), len(self.valid_dataset))

        self.criterion = make_criterion(opt.loss).to(self.device)
        self.optimizer = make_optimizer(
            self.model.parameters(), opt.optimizer, opt.learning_rate, **opt.optimizer_kwargs
        )
        self.state = TrainingState()

    @property
    def best_path(self) -> Path:
        return Path(self.config.checkpoint_dir) / f"{self.experiment}_best.pth"

    @property
    def last_path(self) -> Path:
        return Path(self.config.checkpoint_dir) / f"{self.experiment}_last.pth"

    def resume(self, path: str | Path | None = None) -> None:
        """Restore model, optimizer and counters from a ``_last.pth`` checkpoint."""
        path = Path(path) if path else self.last_path
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.state = TrainingState(
            epoch=checkpoint.get("epoch", 0),
            best_psnr=checkpoint.get("best_psnr", 0.0),
            epochs_without_improvement=checkpoint.get("epochs_without_improvement", 0),
        )
        logger.info("Resumed from %s at epoch %d (best PSNR %.3f)", path, self.state.epoch, self.state.best_psnr)

    def train_epoch(self) -> dict[str, float]:
        self.model.train()
        threshold = self.config.validation.threshold
        total_loss = total_psnr = 0.0
        num_batches = len(self.train_loader)
        start = time.time()

        for batch_idx, (inputs, targets) in enumerate(self.train_loader, start=1):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                pred_ink = (outputs <= threshold).cpu().numpy()
                gt_ink = (targets <= 0.5).cpu().numpy()
                total_psnr += psnr(pred_ink, gt_ink)

            if batch_idx % self.config.training.log_every == 0 or batch_idx == num_batches:
                elapsed = time.time() - start
                eta = elapsed / batch_idx * (num_batches - batch_idx)
                logger.info("  batch %d/%d - loss %.4f - ETA %.0fs", batch_idx, num_batches, loss.item(), eta)

        return {"train_loss": total_loss / num_batches, "train_psnr": total_psnr / num_batches}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        binarizer = Binarizer(
            self.model,
            device=self.device,
            patch_size=self.config.validation.patch_size,
            threshold=self.config.validation.threshold,
            batch_size=self.config.validation.batch_size,
        )
        total_loss = total_psnr = 0.0
        for index in range(len(self.valid_dataset)):
            image, gt, _ = self.valid_dataset[index]
            output = binarizer.predict(image)
            total_loss += self.criterion(output.unsqueeze(0).to(self.device), gt.unsqueeze(0).to(self.device)).item()
            total_psnr += psnr((output[0] <= binarizer.threshold).numpy(), (gt[0] <= 0.5).numpy())
        n = len(self.valid_dataset)
        return {"valid_loss": total_loss / n, "valid_psnr": total_psnr / n}

    def fit(self) -> float:
        """Run the training; returns the best validation PSNR."""
        opt = self.config.training
        while self.state.epoch < opt.epochs:
            self.state.epoch += 1
            logger.info("Epoch %d/%d", self.state.epoch, opt.epochs)

            metrics = {**self.train_epoch(), **self.validate()}
            improved = metrics["valid_psnr"] > self.state.best_psnr
            if improved:
                self.state.best_psnr = metrics["valid_psnr"]
                self.state.epochs_without_improvement = 0
                save_checkpoint(
                    self.best_path,
                    self.model,
                    epoch=self.state.epoch,
                    best_psnr=self.state.best_psnr,
                    learning_rate=opt.learning_rate,
                )
            else:
                self.state.epochs_without_improvement += 1

            save_checkpoint(
                self.last_path,
                self.model,
                optimizer=self.optimizer.state_dict(),
                epoch=self.state.epoch,
                best_psnr=self.state.best_psnr,
                epochs_without_improvement=self.state.epochs_without_improvement,
                learning_rate=opt.learning_rate,
            )

            metrics["best_psnr"] = self.state.best_psnr
            logger.info(
                "Epoch %d - train loss %.4f - valid loss %.4f - valid PSNR %.3f - best %.3f%s",
                self.state.epoch,
                metrics["train_loss"],
                metrics["valid_loss"],
                metrics["valid_psnr"],
                self.state.best_psnr,
                " (new best)"
                if improved
                else f" ({self.state.epochs_without_improvement}/{opt.patience} without improvement)",
            )
            for callback in self.callbacks:
                callback(self.state.epoch, metrics)

            if self.state.epochs_without_improvement >= opt.patience:
                logger.info("No improvement of the validation PSNR for %d epochs: stopping", opt.patience)
                break

        return self.state.best_psnr

"""Optional Weights & Biases logging (requires ``pip install docbin[train]``)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from docbin.training.config import TrainingConfig


class WandbLogger:
    """Epoch callback that sends the training and validation metrics to Weights & Biases."""

    def __init__(self, experiment: str, config: TrainingConfig, project: str, entity: str | None = None):
        import wandb

        self._wandb = wandb
        if wandb.run is None:
            wandb.init(project=project, entity=entity, name=experiment, config=asdict(config))

    def __call__(self, epoch: int, metrics: dict[str, Any]) -> None:
        logs = {}
        for key, value in metrics.items():
            for prefix in ("train_", "valid_"):
                if key.startswith(prefix):
                    key = f"{prefix[:-1]}/{key[len(prefix) :]}"
                    break
            logs[key] = value
        self._wandb.log({"epoch": epoch, **logs})

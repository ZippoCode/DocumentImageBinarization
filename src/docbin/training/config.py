"""Training configuration (see ``configs/training``)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    train_images: str
    train_ground_truth: str
    valid_images: str
    valid_ground_truth: str
    patch_size: int = 256
    augmentation: str = "default"
    merge_patches: bool = True


@dataclass
class OptimizationConfig:
    epochs: int = 150
    batch_size: int = 4
    num_workers: int = 2
    learning_rate: float = 1.5e-4
    loss: str = "binary_cross_entropy"
    optimizer: str = "AdamW"
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    patience: int = 30
    seed: int | None = None
    log_every: int = 100


@dataclass
class ValidationConfig:
    patch_size: int = 256
    threshold: float = 0.5
    batch_size: int = 4


@dataclass
class TrainingConfig:
    data: DataConfig
    training: OptimizationConfig = field(default_factory=OptimizationConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    checkpoint_dir: str = "weights"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainingConfig:
        def build(section_cls, values):
            values = values or {}
            known = {f.name for f in fields(section_cls)}
            unknown = set(values) - known
            if unknown:
                raise ValueError(f"Unknown keys in {section_cls.__name__}: {', '.join(sorted(unknown))}")
            return section_cls(**values)

        unknown = set(raw) - {"data", "training", "validation", "checkpoint_dir"}
        if unknown:
            raise ValueError(f"Unknown top-level keys: {', '.join(sorted(unknown))}")
        if "data" not in raw:
            raise ValueError("Missing 'data' section")
        return cls(
            data=build(DataConfig, raw["data"]),
            training=build(OptimizationConfig, raw.get("training")),
            validation=build(ValidationConfig, raw.get("validation")),
            checkpoint_dir=raw.get("checkpoint_dir", "weights"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        with open(path, encoding="utf-8") as file:
            return cls.from_dict(yaml.safe_load(file) or {})

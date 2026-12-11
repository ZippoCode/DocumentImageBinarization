"""Network definition and construction from configuration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn
import yaml

from docbin.models.ffc import FFCResNetGenerator

__all__ = ["DEFAULT_NETWORK_CONFIG", "FFCResNetGenerator", "build_model", "load_network_config"]

#: Configuration of the released models: 9 FFC residual blocks, 75% of the bottleneck channels on
#: the global (spectral) branch, plain convolutions in the encoder.
DEFAULT_NETWORK_CONFIG: dict[str, Any] = {
    "input_channels": 3,
    "output_channels": 1,
    "block_number": 9,
    "init_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0},
    "down_sample_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0},
    "resnet_conv_kwargs": {"ratio_gin": 0.75, "ratio_gout": 0.75},
}


def load_network_config(path: str | Path) -> dict[str, Any]:
    """Read a network configuration YAML file (see ``configs/network``)."""
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Network configuration {path} must be a mapping")
    return config


def build_model(config: Mapping[str, Any] | None = None) -> nn.Module:
    """Build the binarization network.

    Missing keys fall back to :data:`DEFAULT_NETWORK_CONFIG`, so ``build_model()`` returns the
    architecture of the released checkpoints.
    """
    merged = {**DEFAULT_NETWORK_CONFIG, **(config or {})}
    return FFCResNetGenerator(
        input_nc=merged["input_channels"],
        output_nc=merged["output_channels"],
        n_blocks=merged["block_number"],
        init_conv_kwargs=dict(merged["init_conv_kwargs"]),
        downsample_conv_kwargs=dict(merged["down_sample_conv_kwargs"]),
        resnet_conv_kwargs=dict(merged["resnet_conv_kwargs"]),
    )

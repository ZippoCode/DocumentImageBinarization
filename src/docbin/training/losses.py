"""Loss functions and optimizers selectable from the training configuration."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn


class LogMSELoss(nn.MSELoss):
    """``log10`` of the mean squared error."""

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return torch.log10(super().forward(inputs, targets) + 1e-10)


LOSSES = {
    "binary_cross_entropy": nn.BCEWithLogitsLoss,
    "mean_square_error": nn.MSELoss,
    "log_mean_square_error": LogMSELoss,
}

OPTIMIZERS = {
    "Adam": torch.optim.Adam,
    "AdamW": torch.optim.AdamW,
}


def make_criterion(name: str) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}. Available: {', '.join(LOSSES)}")
    return LOSSES[name]()


def make_optimizer(
    params: Iterable[torch.nn.Parameter], name: str, learning_rate: float, **kwargs
) -> torch.optim.Optimizer:
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {name!r}. Available: {', '.join(OPTIMIZERS)}")
    return OPTIMIZERS[name](params, lr=learning_rate, **kwargs)

from pathlib import Path

import pytest
import torch

from docbin.checkpoints import load_checkpoint
from docbin.models import build_model
from docbin.training import Trainer, TrainingConfig, make_criterion, make_optimizer

from conftest import REPO_ROOT


def tiny_config(images: Path, gts: Path, checkpoint_dir: Path, epochs: int = 2, patience: int = 30) -> TrainingConfig:
    return TrainingConfig.from_dict(
        {
            "data": {
                "train_images": str(images),
                "train_ground_truth": str(gts),
                "valid_images": str(images),
                "valid_ground_truth": str(gts),
                "patch_size": 32,
            },
            "training": {"epochs": epochs, "batch_size": 2, "num_workers": 0, "seed": 0, "patience": patience},
            "validation": {"patch_size": 32},
            "checkpoint_dir": str(checkpoint_dir),
        }
    )


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs/training").glob("*.yaml")), ids=lambda p: p.name)
def test_repository_configs_are_valid(path):
    config = TrainingConfig.from_yaml(path)
    assert config.data.patch_size == config.validation.patch_size
    make_optimizer(
        torch.nn.Linear(1, 1).parameters(), config.training.optimizer, 1e-3, **config.training.optimizer_kwargs
    )
    make_criterion(config.training.loss)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"data": {}, "typo": 1})


def test_adam_is_really_adam():
    params = torch.nn.Linear(1, 1).parameters()
    assert type(make_optimizer(params, "Adam", 1e-3)) is torch.optim.Adam


def test_fit_saves_checkpoints_and_resumes(tmp_path, document_folders):
    config = tiny_config(*document_folders, tmp_path / "weights", epochs=2)
    trainer = Trainer(build_model({"block_number": 1}), config, "tiny", device="cpu")
    best = trainer.fit()

    assert trainer.state.epoch == 2  # exactly `epochs` epochs
    assert trainer.best_path.is_file() and trainer.last_path.is_file()
    checkpoint = load_checkpoint(build_model({"block_number": 1}), trainer.best_path)
    assert checkpoint["best_psnr"] == pytest.approx(best)

    config.training.epochs = 3
    resumed = Trainer(build_model({"block_number": 1}), config, "tiny", device="cpu")
    resumed.resume()
    assert resumed.state.epoch == 2
    resumed.fit()
    assert resumed.state.epoch == 3


def test_early_stopping(tmp_path, document_folders):
    config = tiny_config(*document_folders, tmp_path / "weights", epochs=10, patience=1)
    trainer = Trainer(build_model({"block_number": 1}), config, "tiny", device="cpu")
    trainer.validate = lambda: {"valid_loss": 1.0, "valid_psnr": 5.0}  # never improves after epoch 1
    trainer.fit()
    assert trainer.state.epoch == 2

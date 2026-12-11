import pytest
import torch

from docbin.checkpoints import PRETRAINED, load_checkpoint
from docbin.models import DEFAULT_NETWORK_CONFIG, build_model, load_network_config

from conftest import REPO_ROOT


@pytest.mark.parametrize("size", [(64, 64), (128, 128)])
def test_output_shape_and_range(small_model, size):
    small_model.eval()
    x = torch.rand(2, 3, *size)
    with torch.no_grad():
        y = small_model(x)
    assert y.shape == (2, 1, *size)
    assert y.min() >= -1 and y.max() <= 1  # tanh output


def test_default_config_matches_network_yaml():
    yaml_config = load_network_config(REPO_ROOT / "configs/network/network_blocks_9.yaml")
    assert yaml_config == DEFAULT_NETWORK_CONFIG


@pytest.mark.parametrize("blocks", [6, 9, 18])
def test_network_configs_build(blocks):
    config = load_network_config(REPO_ROOT / f"configs/network/network_blocks_{blocks}.yaml")
    model = build_model(config)
    n_res_blocks = sum(type(m).__name__ == "FFCResnetBlock" for m in model.modules())
    assert n_res_blocks == blocks


def test_global_branch_has_image_wide_receptive_field(small_model):
    """Changing one corner pixel changes the output at the opposite corner (thanks to the FFT)."""
    small_model.eval()
    x = torch.rand(1, 3, 64, 64)
    x2 = x.clone()
    x2[..., 0, 0] += 1.0
    with torch.no_grad():
        diff = (small_model(x) - small_model(x2)).abs()
    assert diff[..., -1, -1].item() > 0


@pytest.mark.parametrize("name", list(PRETRAINED))
def test_released_checkpoint_loads_strictly(name):
    path = REPO_ROOT / "checkpoints" / PRETRAINED[name].filename
    if not path.is_file():
        pytest.skip(f"{path} not available locally")
    checkpoint = load_checkpoint(build_model(), path)
    assert checkpoint["epoch"] > 0

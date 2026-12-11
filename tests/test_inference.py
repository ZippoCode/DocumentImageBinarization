import numpy as np
import pytest
import torch

from docbin.checkpoints import PRETRAINED, download_pretrained
from docbin.inference import Binarizer

from conftest import SMALL_NETWORK, make_document


def test_binarize_returns_binary_image_of_same_size(small_model):
    image, _ = make_document(70, 90)
    result = Binarizer(small_model, device="cpu", patch_size=32).binarize(image)
    assert result.size == image.size and result.mode == "L"
    assert set(np.unique(np.asarray(result))) <= {0, 255}


def test_model_is_in_eval_mode(small_model):
    small_model.train()
    Binarizer(small_model, device="cpu")
    assert not small_model.training


def test_result_does_not_depend_on_batch_size(small_model):
    """Regression test: with BatchNorm in training mode the output depended on the other tiles in the batch."""
    image, _ = make_document(70, 90)
    one = Binarizer(small_model, device="cpu", patch_size=32, batch_size=1).predict(image)
    many = Binarizer(small_model, device="cpu", patch_size=32, batch_size=8).predict(image)
    assert torch.allclose(one, many, atol=1e-5)


def test_accepts_path_array_and_tensor(small_model, tmp_path):
    image, _ = make_document(40, 40)
    path = tmp_path / "doc.png"
    image.save(path)
    binarizer = Binarizer(small_model, device="cpu", patch_size=32)
    reference = binarizer.predict(image)
    assert torch.equal(binarizer.predict(path), reference)
    assert torch.equal(binarizer.predict(np.asarray(image)), reference)
    assert binarizer.predict(torch.rand(3, 40, 40)).shape == (1, 40, 40)


def test_from_checkpoint(small_checkpoint):
    binarizer = Binarizer.from_checkpoint(small_checkpoint, SMALL_NETWORK, device="cpu", patch_size=32)
    assert binarizer.patch_size == 32


def test_invalid_batch_size(small_model):
    with pytest.raises(ValueError):
        Binarizer(small_model, batch_size=0)


@pytest.mark.parametrize("patch_size", [0, 30, 100])
def test_invalid_patch_size(small_model, patch_size):
    with pytest.raises(ValueError):
        Binarizer(small_model, patch_size=patch_size)


def test_unknown_pretrained_name():
    with pytest.raises(KeyError):
        download_pretrained("does-not-exist")


def test_pretrained_registry_is_consistent():
    for name, weights in PRETRAINED.items():
        assert str(weights.patch_size) in name
        assert weights.url.endswith(weights.filename) and len(weights.sha256) == 64

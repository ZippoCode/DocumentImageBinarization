import numpy as np
import pytest
import torch
from PIL import Image

from docbin.data import EvaluationDataset, TrainingDataset, build_train_transform, create_training_patches
from docbin.data.transforms import RandomCrop, RandomRotation

from conftest import make_document


def test_pairs_use_dibco_gt_naming(document_folders):
    dataset = EvaluationDataset(*document_folders)
    image, gt, name = dataset[0]
    assert name == "0.png" and image.shape == (3, 70, 90) and gt.shape == (1, 70, 90)


def test_missing_ground_truth(tmp_path, document_folders):
    images, _ = document_folders
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        EvaluationDataset(images, empty)


def test_paired_crop_keeps_alignment():
    image, gt = make_document(80, 80)
    out = RandomCrop(32)({"image": image, "gt": gt})
    img = np.asarray(out["image"]).mean(axis=2) < 128
    assert np.array_equal(img, np.asarray(out["gt"]) < 128)


def test_rotation_fills_background_with_white():
    image = Image.new("RGB", (40, 40), (255, 255, 255))
    gt = Image.new("L", (40, 40), 255)
    out = RandomRotation((45, 45))({"image": image, "gt": gt})
    assert np.asarray(out["gt"]).min() == 255 and np.asarray(out["image"]).min() == 255


@pytest.mark.parametrize("augmentation", ["default", "gaussian", "equalize_contrast"])
def test_training_dataset(document_folders, augmentation):
    dataset = TrainingDataset(*document_folders, transform=build_train_transform(augmentation, 32))
    image, gt = dataset[0]
    assert image.shape == (3, 32, 32) and gt.shape == (1, 32, 32)
    assert image.dtype == torch.float32 and 0 <= gt.min() and gt.max() <= 1


def test_unknown_augmentation():
    with pytest.raises(ValueError):
        build_train_transform("nope", 32)


def test_create_training_patches_leaves_year_out(tmp_path):
    images, gts = tmp_path / "img", tmp_path / "gt"
    for year in ("2009", "2010"):
        (images / year).mkdir(parents=True)
        (gts / year).mkdir(parents=True)
        image, gt = make_document(50, 70)
        image.save(images / year / "1.png")
        gt.save(gts / year / "1.png")

    count = create_training_patches(images, gts, tmp_path / "out", held_out="2010", patch_size=32, stride=16)
    # one image of 50x70 with stride 16: ceil(50/16) * ceil(70/16) = 4 * 5 patches
    assert count == 20
    assert len(list((tmp_path / "out/train").iterdir())) == 20
    assert Image.open(tmp_path / "out/train_gt/0.png").size == (32, 32)

    with pytest.raises(FileExistsError):
        create_training_patches(images, gts, tmp_path / "out", held_out="2010", patch_size=32, stride=16)
    with pytest.raises(ValueError):
        create_training_patches(images, gts, tmp_path / "out2", held_out="2042")

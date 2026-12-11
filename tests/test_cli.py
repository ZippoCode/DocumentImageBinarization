import json

import numpy as np
import pytest
import yaml
from PIL import Image

from docbin.cli import build_parser, main

from conftest import SMALL_NETWORK, make_document


@pytest.fixture
def network_yaml(tmp_path):
    path = tmp_path / "net.yaml"
    path.write_text(yaml.safe_dump(SMALL_NETWORK))
    return path


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--help"])
    out = capsys.readouterr().out
    for command in ("binarize", "evaluate", "train", "make-patches"):
        assert command in out


def test_binarize(tmp_path, small_checkpoint, network_yaml):
    image, _ = make_document(50, 60)
    image.save(tmp_path / "page.png")
    code = main(
        [
            "binarize",
            str(tmp_path / "page.png"),
            "-o",
            str(tmp_path / "out"),
            "-w",
            str(small_checkpoint),
            "--network-config",
            str(network_yaml),
            "--patch-size",
            "32",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    result = Image.open(tmp_path / "out/page_bin.png")
    assert result.size == (60, 50)
    assert set(np.unique(np.asarray(result))) <= {0, 255}


def test_binarize_missing_image(tmp_path, small_checkpoint, network_yaml):
    args = ["binarize", str(tmp_path / "nope.png"), "-w", str(small_checkpoint), "--network-config", str(network_yaml)]
    assert main(args + ["-o", str(tmp_path / "out"), "--device", "cpu"]) == 1


def test_unknown_weights(tmp_path):
    with pytest.raises(SystemExit):
        main(["binarize", "x.png", "-w", str(tmp_path / "missing.pth")])


def test_evaluate_prints_metrics(capsys, document_folders, small_checkpoint, network_yaml, tmp_path):
    images, gts = document_folders
    code = main(
        [
            "evaluate",
            "--images",
            str(images),
            "--ground-truth",
            str(gts),
            "--save-dir",
            str(tmp_path / "pred"),
            "-w",
            str(small_checkpoint),
            "--network-config",
            str(network_yaml),
            "--patch-size",
            "32",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "F-measure" in out and "DRD" in out and "pseudo" not in out
    assert len(list((tmp_path / "pred").iterdir())) == 3
    json.dumps(out)  # plain text output

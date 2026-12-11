import pytest
import torch

from docbin.tiling import merge_tiles, split_into_tiles


@pytest.mark.parametrize("height,width,tile", [(64, 64, 32), (70, 90, 32), (10, 10, 32), (33, 65, 16)])
def test_split_merge_roundtrip(height, width, tile):
    image = torch.rand(3, height, width)
    tiles, grid = split_into_tiles(image, tile)
    assert tiles.shape[1:] == (3, tile, tile)
    assert grid == (-(-height // tile), -(-width // tile))
    assert torch.equal(merge_tiles(tiles, grid, (height, width)), image)


def test_exact_multiple_adds_no_extra_tile():
    tiles, grid = split_into_tiles(torch.rand(1, 64, 128), 32)
    assert grid == (2, 4) and tiles.shape[0] == 8


def test_padding_is_white():
    tiles, _ = split_into_tiles(torch.zeros(1, 10, 10), 16)
    assert tiles[0, 0, :10, :10].eq(0).all()
    assert tiles[0, 0, 10:, :].eq(1).all() and tiles[0, 0, :, 10:].eq(1).all()


def test_tiles_are_row_major():
    image = torch.arange(4.0).reshape(1, 2, 2).repeat_interleave(8, 1).repeat_interleave(8, 2)
    tiles, _ = split_into_tiles(image, 8)
    assert [t[0, 0, 0].item() for t in tiles] == [0, 1, 2, 3]


def test_merge_rejects_wrong_count():
    with pytest.raises(ValueError):
        merge_tiles(torch.rand(3, 1, 8, 8), (2, 2), (16, 16))

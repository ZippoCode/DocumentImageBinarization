"""Split images into square tiles and stitch them back.

The network is applied tile by tile: an image is padded with white on the bottom and right edges up to
a multiple of the tile size, cut into non-overlapping tiles and, after prediction, reassembled and
cropped to the original size.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def split_into_tiles(image: torch.Tensor, tile_size: int, fill: float = 1.0) -> tuple[torch.Tensor, tuple[int, int]]:
    """Cut a ``(C, H, W)`` image into tiles.

    Returns the tiles as a ``(rows * cols, C, tile_size, tile_size)`` tensor in row-major order and
    the ``(rows, cols)`` grid shape.
    """
    if image.dim() != 3:
        raise ValueError(f"Expected a (C, H, W) tensor, got shape {tuple(image.shape)}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    channels, height, width = image.shape
    rows, cols = math.ceil(height / tile_size), math.ceil(width / tile_size)
    padded = F.pad(image, (0, cols * tile_size - width, 0, rows * tile_size - height), value=fill)

    tiles = padded.unfold(1, tile_size, tile_size).unfold(2, tile_size, tile_size)  # (C, rows, cols, t, t)
    tiles = tiles.permute(1, 2, 0, 3, 4).reshape(rows * cols, channels, tile_size, tile_size)
    return tiles, (rows, cols)


def merge_tiles(tiles: torch.Tensor, grid: tuple[int, int], size: tuple[int, int]) -> torch.Tensor:
    """Inverse of :func:`split_into_tiles`: stitch tiles into a ``(C, H, W)`` image of the given size."""
    rows, cols = grid
    n, channels, tile_h, tile_w = tiles.shape
    if n != rows * cols:
        raise ValueError(f"Expected {rows * cols} tiles for a {rows}x{cols} grid, got {n}")

    image = tiles.reshape(rows, cols, channels, tile_h, tile_w).permute(2, 0, 3, 1, 4)
    image = image.reshape(channels, rows * tile_h, cols * tile_w)
    height, width = size
    return image[:, :height, :width]

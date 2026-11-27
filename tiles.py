"""Contiguous tiling of a large frame and the inverse stitch.

A tile is `tile_size` square (518 by default, 37x14, so the DINOv2 patch grid
divides it exactly). Tiles are cut in raster order row-major, so `index = ty*nx + tx`.

Position encodings use the coordinates of the *whole frame*, not of the tile:
the same scene point keeps the same (u, v) no matter which tile contains it.
"""
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F


def grid_shape(hw, tile):
    """Number of tiles (rows, cols) needed to cover `hw`."""
    h, w = hw
    if tile < 1:
        raise ValueError('tile_size must be a positive integer')
    return ceil(h / tile), ceil(w / tile)


def pad_to_tiles(x, tile, mode='reflect'):
    """Pad the trailing two dimensions up to a whole number of tiles.

    A 2-D frame is promoted to (1, H, W) because reflection padding needs 3-D.
    """
    squeeze = x.ndim == 2
    if squeeze:
        x = x[None]
    h, w = x.shape[-2:]
    ph, pw = (-h) % tile, (-w) % tile
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return (x[0] if squeeze else x), (h, w)


def split_tiles(x, tile):
    """(H, W) -> (n_tiles, tile, tile) in raster order (row-major)."""
    if x.ndim != 2:
        raise ValueError(f'split_tiles expects a 2-D frame, got shape {tuple(x.shape)}')
    h, w = x.shape
    ny, nx = h // tile, w // tile
    if ny * tile != h or nx * tile != w:
        raise ValueError(f'{h}x{w} is not a whole number of {tile} tiles; pad first')
    y = x.reshape(ny, tile, nx, tile).permute(0, 2, 1, 3)
    return y.reshape(ny * nx, tile, tile)


def stitch_tiles(tiles, hw, tile):
    """Inverse of `split_tiles`, cropped back to `hw`."""
    if tiles.ndim != 3:
        raise ValueError(f'stitch_tiles expects (n_tiles, tile, tile), got {tuple(tiles.shape)}')
    ny, nx = grid_shape(hw, tile)
    if tiles.shape[0] != ny * nx:
        raise ValueError(f'expected {ny * nx} tiles, got {tiles.shape[0]}')
    y = tiles.reshape(ny, nx, tile, tile).permute(0, 2, 1, 3)
    return y.reshape(ny * tile, nx * tile)[:hw[0], :hw[1]]


def coord_map(hw, tile, ny, nx, dtype=torch.float32, device=None):
    """(n_tiles, 2, tile, tile) coordinates normalised to the whole frame, in [-1, 1]."""
    h, w = hw
    idx = np.arange(ny * nx)
    ty, tx = idx // nx, idx % nx
    base_y = (ty * tile)[:, None, None]
    base_x = (tx * tile)[:, None, None]
    rows = np.arange(tile)[None, :, None] + base_y
    cols = np.arange(tile)[None, None, :] + base_x
    v = 2.0 * np.clip(rows / max(h - 1, 1), 0.0, 1.0) - 1.0
    u = 2.0 * np.clip(cols / max(w - 1, 1), 0.0, 1.0) - 1.0
    v = np.broadcast_to(v, (ny * nx, tile, tile))
    u = np.broadcast_to(u, (ny * nx, tile, tile))
    out = np.stack((v, u), axis=1).astype(np.float32)
    return torch.from_numpy(out).to(dtype=dtype, device=device)


def seam_map(hw, tile, ny, nx, width=2, dtype=torch.float32, device=None):
    """1-pixel-wide (times `width`) lines on every interior tile border."""
    h, w = hw
    mask = np.zeros((ny * tile, nx * tile), dtype=np.float32)
    for k in range(1, ny):
        mask[k * tile:k * tile + width, :] = 1.0
    for k in range(1, nx):
        mask[:, k * tile:k * tile + width] = 1.0
    mask = mask[:h, :w]
    return torch.from_numpy(mask[None, None]).to(dtype=dtype, device=device)


def tile_preview(frame_u8, tile, path):
    """Draw the tile grid over an 8-bit frame so the layout can be inspected."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame_u8).convert('RGB')
    draw = ImageDraw.Draw(image)
    h, w = frame_u8.shape[:2]
    ny, nx = grid_shape((h, w), tile)
    for k in range(1, nx):
        draw.line((k * tile, 0, k * tile, h), fill=(255, 80, 40), width=2)
    for k in range(1, ny):
        draw.line((0, k * tile, w, k * tile), fill=(255, 80, 40), width=2)
    draw.text((6, 6), f'{ny} x {nx} tiles of {tile} px', fill=(255, 240, 120))
    image.thumbnail((1800, 1800))
    image.save(path)

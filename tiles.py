"""Overlapping tiling of a large frame with a feathered stitch.

Tiles are `tile_size` square (518 by default, 37x14) and advance by
`stride = tile_size - 2 * tile_overlap`, so neighbouring tiles share a band of
`2 * tile_overlap` pixels. The band is what gives every tile context across the
seam; the band is also where the two predictions are blended instead of cut.

The frame is padded only up to the last tile start, which is a few dozen pixels
rather than a whole tile: 3672x5496 with 518 px tiles and 28 px overlap needs
an 80x104 pad instead of 472x202.

Position encodings use the coordinates of the *whole frame*: the same scene
point keeps the same (v, u) whichever tile contains it.
"""
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F


def stride_for(tile, overlap):
    if overlap < 0 or 2 * overlap >= tile:
        raise ValueError('tile_overlap must satisfy 0 <= 2*overlap < tile_size')
    return tile - 2 * overlap


def grid_starts(length, tile, stride):
    """Uniform tile starts covering `length`, plus the padded length they need."""
    if length <= tile:
        return [0], tile
    count = ceil((length - tile) / stride) + 1
    return [k * stride for k in range(count)], (count - 1) * stride + tile


def pad_frame(x, tile, stride):
    """Pad the trailing two dimensions so the uniform grid covers the frame."""
    squeeze = x.ndim == 2
    if squeeze:
        x = x[None]
    h, w = x.shape[-2:]
    _, ph = grid_starts(h, tile, stride)
    _, pw = grid_starts(w, tile, stride)
    if ph > h or pw > w:
        x = F.pad(x, (0, pw - w, 0, ph - h), mode='reflect')
    return (x[0] if squeeze else x), (h, w)


def split_tiles(x, tile, stride):
    """(H, W) -> (n_tiles, tile, tile) in raster order over the uniform grid."""
    if x.ndim != 2:
        raise ValueError(f'split_tiles expects a 2-D frame, got {tuple(x.shape)}')
    ys, _ = grid_starts(x.shape[0], tile, stride)
    xs, _ = grid_starts(x.shape[1], tile, stride)
    rows = [torch.stack([x[y:y + tile, x0:x0 + tile] for x0 in xs], 0) for y in ys]
    return torch.stack(rows, 0).reshape(-1, tile, tile)


def _ramp(tile, stride, has_lo, has_hi):
    """1-D blend weight: ramps across the overlap band, flat where there is no neighbour."""
    overlap = tile - stride
    w = np.ones(tile, dtype=np.float32)
    if overlap > 0 and has_lo:
        w[:overlap] = (np.arange(overlap, dtype=np.float32) + .5) / overlap
    if overlap > 0 and has_hi:
        w[-overlap:] = (np.arange(overlap, dtype=np.float32)[::-1] + .5) / overlap
    return w


def blend_weights(tile, stride, ys, xs, dtype=torch.float32, device=None):
    """(n_tiles, tile, tile) separable window; sums to one on every covered pixel."""
    wy = torch.from_numpy(np.stack([_ramp(tile, stride, k > 0, k < len(ys) - 1)
                                    for k in range(len(ys))]))
    wx = torch.from_numpy(np.stack([_ramp(tile, stride, k > 0, k < len(xs) - 1)
                                    for k in range(len(xs))]))
    w = wy[:, None, :, None] * wx[None, :, None, :]
    return w.reshape(-1, tile, tile).to(dtype=dtype, device=device)


def _fold(values, hw, tile, stride):
    """Sum overlapping tiles back onto the padded frame."""
    n = values.shape[0]
    cols = values.reshape(n, -1).t().contiguous()[:, None]     # (tile*tile, 1, n)
    out = F.fold(cols.reshape(1, tile * tile, n), hw, (tile, tile), stride=stride)
    return out[0, 0]


def stitch_tiles(tiles, hw, tile, stride, weights):
    """Weighted average of the overlapping predictions, cropped back to `hw`."""
    if tiles.ndim != 3:
        raise ValueError(f'stitch_tiles expects (n_tiles, tile, tile), got {tuple(tiles.shape)}')
    ys, ph = grid_starts(hw[0], tile, stride)
    xs, pw = grid_starts(hw[1], tile, stride)
    if tiles.shape[0] != len(ys) * len(xs):
        raise ValueError(f'expected {len(ys) * len(xs)} tiles, got {tiles.shape[0]}')
    num = _fold(tiles * weights, (ph, pw), tile, stride)
    with torch.no_grad():
        den = _fold(weights, (ph, pw), tile, stride)
    return (num / den.clamp_min(1e-6))[:hw[0], :hw[1]]


def coverage(hw, tile, stride, dtype=torch.float32, device=None):
    """How many tiles cover each pixel (1 or 2/4 in the overlap bands), cropped to `hw`."""
    ys, ph = grid_starts(hw[0], tile, stride)
    xs, pw = grid_starts(hw[1], tile, stride)
    ones = torch.ones((len(ys) * len(xs), tile, tile), dtype=torch.float32)
    den = _fold(ones, (ph, pw), tile, stride)[:hw[0], :hw[1]]
    den = den / den.max().clamp_min(1e-6)
    return den[None, None].to(dtype=dtype, device=device)


def coord_map(hw, tile, stride, dtype=torch.float32, device=None):
    """(n_tiles, 2, tile, tile) coordinates normalised to the whole frame, in [-1, 1].

    Channel 0 is v (row), channel 1 is u (column); both come from the global grid,
    so a scene point keeps the same encoding in every tile that contains it.
    """
    ys, _ = grid_starts(hw[0], tile, stride)
    xs, _ = grid_starts(hw[1], tile, stride)
    rows = np.arange(tile)
    out = np.empty((len(ys) * len(xs), 2, tile, tile), dtype=np.float32)
    k = 0
    for y0 in ys:
        v = 2.0 * np.clip((y0 + rows) / max(hw[0] - 1, 1), 0, 1) - 1
        vv = np.broadcast_to(v.astype(np.float32)[:, None], (tile, tile))
        for x0 in xs:
            u = 2.0 * np.clip((x0 + rows) / max(hw[1] - 1, 1), 0, 1) - 1
            out[k, 0] = vv
            out[k, 1] = np.broadcast_to(u.astype(np.float32)[None, :], (tile, tile))
            k += 1
    return torch.from_numpy(out).to(dtype=dtype, device=device)


def tile_preview(frame_u8, tile, stride, path):
    """Draw the (overlapping) tile grid over an 8-bit frame."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame_u8).convert('RGB')
    draw = ImageDraw.Draw(image)
    h, w = frame_u8.shape[:2]
    ys, _ = grid_starts(h, tile, stride)
    xs, _ = grid_starts(w, tile, stride)
    for x in xs[1:]:
        draw.line((x, 0, x, h), fill=(255, 80, 40), width=1)
        draw.line((x + tile, 0, min(x + tile, w), h), fill=(80, 200, 255), width=1)
    for y in ys[1:]:
        draw.line((0, y, w, y), fill=(255, 80, 40), width=1)
        draw.line((0, y + tile, w, min(y + tile, h)), fill=(80, 200, 255), width=1)
    draw.text((6, 6), f'{len(ys)} x {len(xs)} tiles of {tile} px, stride {stride}', fill=(255, 240, 120))
    image.thumbnail((1800, 1800))
    image.save(path)

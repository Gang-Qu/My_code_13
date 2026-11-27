"""Lightweight fusion applied once to the stitched full-frame depth map.

The fusion works at a reduced scale (1/4 by default) so a 3672x5496 frame costs
a few hundred MB instead of tens of GB. It predicts a residual on the stitched
depth, conditioned on the measurement and on a seam map that marks tile borders,
then adds the residual back at full resolution. The last convolution is
zero-initialised, so training starts from the untouched stitched prediction.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TileFusion(nn.Module):
    def __init__(self, channels=16, factor=4, use_seam=True):
        super().__init__()
        if factor not in (1, 2, 4, 8):
            raise ValueError('fusion_factor must be one of 1, 2, 4, 8')
        self.factor = factor
        self.use_seam = use_seam
        inputs = 2 + int(use_seam)
        self.net = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, depth, measurement, seam=None):
        """depth/measurement: (H, W); seam: (1, 1, H, W) or None. Returns (H, W)."""
        if depth.shape != measurement.shape:
            raise ValueError(f'depth {tuple(depth.shape)} and measurement '
                             f'{tuple(measurement.shape)} must match')
        f = self.factor
        # Autocast can hand us a half-precision depth map; keep every input in that dtype.
        dtype = depth.dtype
        inputs = [depth[None, None], measurement.to(dtype)[None, None]]
        if self.use_seam:
            if seam is None:
                raise ValueError('fusion_use_seam=True requires a seam map')
            inputs.append(seam.to(dtype))
        if f > 1:
            inputs = [F.avg_pool2d(x, f, ceil_mode=True) for x in inputs]
        residual = self.net(torch.cat(inputs, dim=1))
        if f > 1:
            residual = F.interpolate(residual, size=depth.shape, mode='bilinear', align_corners=False)
        return depth + residual[0, 0]

    def extra_repr(self):
        return f'channels={self.net[0].out_channels}, factor={self.factor}, use_seam={self.use_seam}'

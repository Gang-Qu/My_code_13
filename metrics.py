"""Metric-depth losses and pooled evaluation statistics.

Every quantity is computed on the stitched full frame, so a pixel always counts
once no matter which tile produced it.
"""
from decimal import Decimal

import numpy as np
import torch

DEPTH_BIN_WIDTH_M = Decimal('0.1')
RELATIVE_ERROR_LIMIT = .03
DELTA_BASE = 1.25


def depth_bin_edges(minimum, maximum):
    lo, hi = Decimal(str(minimum)), Decimal(str(maximum))
    bins = int(((hi - lo) / DEPTH_BIN_WIDTH_M).to_integral_value(rounding='ROUND_CEILING'))
    return np.array([float(lo + i * DEPTH_BIN_WIDTH_M) for i in range(bins)] + [float(hi)])


def loss_terms(pred, gt, valid, c):
    """L1 in metres, optional multi-scale L1 and a supervised finite-difference term."""
    if pred.shape != gt.shape or gt.shape != valid.shape or pred.ndim != 3:
        raise ValueError(f'loss needs matching [B,H,W]: pred={tuple(pred.shape)}')
    if valid.dtype != torch.bool:
        raise ValueError(f'valid must be torch.bool, got {valid.dtype}')
    if not torch.isfinite(pred).all():
        raise FloatingPointError('non-finite depth prediction')
    count = valid.sum()
    if count.item() == 0:
        raise ValueError('no supervised pixels in this frame; check the valid mask')
    if not (torch.isfinite(gt[valid]) & (gt[valid] > 0)).all():
        raise ValueError('valid=True ground truth must be finite and positive')

    residual = torch.where(valid, pred, 0.) - torch.where(valid, gt, 0.)
    l1 = residual.abs().sum() / count

    horizontal = valid[..., :, 1:] & valid[..., :, :-1]
    vertical = valid[..., 1:, :] & valid[..., :-1, :]
    edge_sum = ((residual[..., :, 1:] - residual[..., :, :-1])[horizontal].abs().sum()
                + (residual[..., 1:, :] - residual[..., :-1, :])[vertical].abs().sum())
    pairs = horizontal.sum() + vertical.sum()
    edge = edge_sum / pairs.clamp_min(1)

    total = c['depth_l1_weight'] * l1 + c['depth_edge_weight'] * edge
    result = dict(depth_l1=l1, depth_edge=edge)
    weight = float(c.get('depth_ms_weight', 0.))
    if weight > 0:
        ms = pred.new_zeros(())
        levels = 0
        p, g, m = pred, gt, valid
        for _ in range(2):
            p = torch.nn.functional.avg_pool2d(p[:, None], 2).squeeze(1)
            g = torch.nn.functional.avg_pool2d(torch.where(m, g, 0.)[:, None], 2).squeeze(1)
            m = torch.nn.functional.avg_pool2d(m.float()[:, None], 2).squeeze(1) > .999
            if m.sum() == 0:
                break
            ms = ms + (p - g)[m].abs().mean()
            levels += 1
        if levels:
            result['depth_multiscale'] = ms / levels
            total = total + weight * result['depth_multiscale']
    result['loss'] = total
    return result


def make_amp(c, device):
    """AMP applies to the training forward only; evaluation stays in FP32."""
    enabled = bool(c['amp'] and device.type == 'cuda')
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[c['amp_dtype']]
    if enabled and dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError('bfloat16 is not supported on this device; use float16 or amp=False')
    use_scaler = enabled and dtype is torch.float16
    if hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    return enabled, dtype, scaler


class EpochStats:
    """Pool pixels and bins across frames; never average per-frame ratios."""

    def __init__(self, c):
        self.edges = depth_bin_edges(c['depth_min'], c['depth_max'])
        self.total = np.zeros(8)
        self.bins = np.zeros((len(self.edges) - 1, 8))

    def update(self, pred, gt, valid):
        if pred.shape != gt.shape or gt.shape != valid.shape or pred.ndim != 3:
            raise ValueError('EpochStats needs matching [B,H,W] arrays')
        p = pred[valid].astype(np.float64)
        g = gt[valid].astype(np.float64)
        if not np.isfinite(p).all():
            raise FloatingPointError('non-finite prediction at valid pixels')
        if not (np.isfinite(g) & (g > 0)).all():
            raise ValueError('valid=True ground truth must be finite and positive')
        e = np.abs(p - g)
        ratio = np.full_like(g, np.inf)
        positive = p > 0
        ratio[positive] = np.maximum(p[positive] / g[positive], g[positive] / p[positive])

        def columns():
            yield e
            yield e / g
            yield e * e
            for k in (1, 2, 3):
                yield ratio < DELTA_BASE ** k
            yield e / g <= RELATIVE_ERROR_LIMIT

        self.total += np.array([len(g), *(v.sum() for v in columns())], dtype=np.float64)

        boundaries = self.edges.astype(gt.dtype) if np.issubdtype(gt.dtype, np.floating) else self.edges
        n_bins = len(self.edges) - 1
        ids = np.searchsorted(boundaries[1:-1], g, side='right')
        ids[(g < boundaries[0]) | (g > boundaries[-1])] = n_bins
        counts = np.bincount(ids, minlength=n_bins + 1)
        for j, values in enumerate(columns(), 1):
            self.bins[:, j - 1] += np.bincount(ids, weights=values, minlength=n_bins + 1)[:n_bins]
        self.bins[:, 7] += counts[:n_bins]
        return None

    def result(self):
        n = self.total[0]
        names = ['mae_m', 'abs_rel', 'rmse_m', 'delta1', 'delta2', 'delta3', 'accuracy_3pct']
        values = dict.fromkeys(names) if not n else dict(zip(
            names, [self.total[1] / n, self.total[2] / n, (self.total[3] / n) ** .5,
                    *list(self.total[4:] / n)]))
        bins = []
        for i, lower in enumerate(self.edges[:-1]):
            valid = int(self.bins[i, 7])
            upper = self.edges[i + 1]
            within = int(self.bins[i, 6])
            bins.append(dict(lower_m=float(lower), upper_m=float(upper),
                             upper_inclusive=i == len(self.edges) - 2,
                             valid_pixels=valid,
                             pixel_fraction=(valid / n) if n else 0.0,
                             within_3pct_pixels=within,
                             accuracy_3pct=(within / valid) if valid else None))
        return dict(valid_pixels=int(n), within_3pct_pixels=int(self.total[7]),
                    **values, depth_bins=bins)

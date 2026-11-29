"""Per-frame and per-epoch artefacts.

Every frame writes metric arrays (TIFF/NPZ) plus one PNG panel figure:
measurement, prediction, ground truth and the absolute error map. The epoch
writes metrics.json, depth_bins.csv and depth_bins.png.
"""
from pathlib import Path
import json

import numpy as np
import tifffile


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _depth_panel(ax, image, c, title):
    lo, hi = float(c['depth_min']), float(c['depth_max'])
    im = ax.imshow(image, cmap='turbo', vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def preview(path, y, z, c, gt=None, error=None):
    plt = _plt()
    panels = [(y, 'Measurement')]
    depth_items = [(z, 'Prediction (m)')]
    if gt is not None:
        depth_items.append((gt, 'Ground truth (m)'))
    n = 1 + len(depth_items) + int(error is not None)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)

    axes[0].imshow(np.clip(y, 0, 1), cmap='gray')
    axes[0].set_title('Measurement', fontsize=10)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    last = None
    for ax, (image, title) in zip(axes[1:], depth_items):
        last = _depth_panel(ax, image, c, title)
    fig.colorbar(last, ax=list(axes[1:1 + len(depth_items)]), shrink=.8, label='metres')

    if error is not None:
        ax = axes[-1]
        vmax = float(np.nanpercentile(error, 99)) or 1.0
        im = ax.imshow(error, cmap='magma', vmin=0, vmax=max(vmax, 1e-3))
        ax.set_title('|error| (m)', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_result(folder, name, y, z, c, gt=None, geometry=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(folder / f'{name}_depth_m.tiff', z.astype(np.float32), photometric='minisblack')
    arrays = dict(depth_m=z.astype(np.float32),
                  geometry_json=np.asarray(json.dumps(geometry or {})))
    if gt is not None:
        arrays['gt_m'] = gt.astype(np.float32)
    np.savez_compressed(folder / f'{name}.npz', **arrays)
    error = None if gt is None else np.abs(z - gt)
    preview(folder / f'{name}.png', y, z, c, gt, error)


def save_preview(folder, name, y, z, c, gt=None):
    """PNG only: used for the in-training snapshots, where arrays would be too heavy."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    error = None if gt is None else np.abs(z - gt)
    preview(folder / f'{name}.png', y, z, c, gt, error)
    return folder / f'{name}.png'


def plot_test_bins(folder, result):
    plt = _plt()
    bins = result['depth_bins']
    centers = [(b['lower_m'] + b['upper_m']) / 2 for b in bins]
    fig, (population, accuracy) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                              constrained_layout=True)
    try:
        for ax, key, label, color in (
                (population, 'pixel_fraction', 'Share of valid test pixels (%)', '#28647d'),
                (accuracy, 'accuracy_3pct', 'Within 3% of GT in bin (%)', '#b75530')):
            values = [float('nan') if b[key] is None else 100 * b[key] for b in bins]
            ax.plot(centers, values, 'o-', markersize=3, color=color)
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
        population.set_ylim(bottom=0)
        accuracy.set_ylim(-2, 102)
        accuracy.set_xlabel('Ground-truth depth bin centre (m)')
        width = result['evaluation']['bin_width_m']
        fig.suptitle(f"Epoch {result['epoch']} — test reconstruction in {width:g} m bins")
        fig.savefig(Path(folder) / 'depth_bins.png', dpi=160)
    finally:
        plt.close(fig)


def plot_curve(folder, history, key, ylabel):
    """Training curve across epochs (loss or a test metric)."""
    plt = _plt()
    rows = [row for row in history if row.get(key) is not None]
    epochs = [row['epoch'] for row in rows]
    values = [row[key] for row in rows]
    if not epochs:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.plot(epochs, values, 'o-', color='#28647d', markersize=3)
    ax.set_xlabel('epoch')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.25)
    fig.savefig(Path(folder) / f'{key}.png', dpi=160)
    plt.close(fig)

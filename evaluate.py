"""Test-set reconstruction and the metrics written next to every epoch."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import keep_training_frame, paired_files, read_pair, train_depth_threshold
from metrics import EpochStats
from outputs import plot_test_bins, save_result
from reconstruct_real import geometry
from settings import SETTINGS


@torch.no_grad()
def predict(net, y, c, device):
    frame = torch.from_numpy(y).to(device)
    return net(frame).float().cpu().numpy()


def evaluate(net, c, pairs, folder, device, epoch, export_images=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    net.eval()
    stats = EpochStats(c)
    rows, skipped = [], []
    threshold = train_depth_threshold(c)
    for i, (image, label) in enumerate(pairs):
        y, gt, valid, meta = read_pair(image, label, c)
        if not keep_training_frame(meta, threshold):
            skipped.append(str(label))
            continue
        pred = predict(net, y, c, device)
        stats.update(pred[None], gt[None], valid[None])
        rows.append(dict(source=image.name, **meta))
        if export_images:
            save_result(folder, f'{i:04d}_{image.stem}', y, pred, c, gt, geometry(y, c, meta))
    result = dict(**stats.result(), epoch=epoch, per_image=rows, skipped_frames=skipped,
                  evaluation=dict(min_frame_depth_percent=threshold,
                                  retained_frames=len(rows),
                                  total_frames=len(rows) + len(skipped),
                                  bin_width_m=.1, relative_error_limit=.03,
                                  rule='abs(pred-gt)/gt <= 0.03', config=c))
    (folder / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    fields = ['lower_m', 'upper_m', 'upper_inclusive', 'valid_pixels', 'pixel_fraction',
              'within_3pct_pixels', 'accuracy_3pct']
    with (folder / 'depth_bins.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['depth_bins'])
    plot_test_bins(folder, result)
    return result


if __name__ == '__main__':
    from reconstruct_real import load_checkpoint
    checkpoint = SETTINGS.get('checkpoint')
    if not checkpoint:
        raise SystemExit('set checkpoint in settings.py to evaluate a saved run')
    folder = Path(SETTINGS['output']) / 'evaluation'
    net, config = load_checkpoint(checkpoint, SETTINGS['device'],
                                  strict=SETTINGS['strict_inference_weights'],
                                  report_path=folder / 'weight_load.json')
    pairs = paired_files(SETTINGS['val_y'], SETTINGS['val_depth'])
    evaluate(net, config, pairs, folder, SETTINGS['device'], Path(checkpoint).stem)

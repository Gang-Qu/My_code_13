"""Reconstruct native-size captures with no ground truth.

Also hosts the checkpoint loader shared by evaluate.py, so a standalone run
rebuilds exactly the architecture and settings used for training.
"""
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from data import center_region, image_files, measurement, resize_measurement
from model import DepthModel, load_matching_tensors
from outputs import save_result
from settings import SETTINGS


def geometry(y, c, meta=None):
    g = dict(meta or {})
    g.update(hw=list(y.shape), tile_size=c['tile_size'], tile_chunk=c['tile_chunk'],
             use_coordinate_prior=c.get('use_coordinate_prior', True),
             use_fusion=c.get('use_fusion', True),
             coordinate_origin='frame top-left, zero-based y,x, normalised to the frame')
    return g


@torch.no_grad()
def reconstruct(net, y, c, device):
    frame = torch.from_numpy(np.ascontiguousarray(y)).to(device)
    z = net(frame).float()
    if not z.isfinite().all():
        raise FloatingPointError('non-finite full-frame depth')
    return z.cpu().numpy()


def run_real(net, c, folder, device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    net.eval()
    files = image_files(c['real_dir'])
    for i, image in enumerate(files):
        y, valid = measurement(image, c)
        source_hw = y.shape
        if c.get('expected_hw'):
            y, valid = resize_measurement(y, valid, c['expected_hw'])
        region, meta = center_region(source_hw, y.shape, c)
        y = y[region]
        z = reconstruct(net, y, c, device)
        save_result(folder, f'{i:04d}_{image.stem}', y, z, c, None, geometry(y, c, meta))
    print(f'  real: {len(files)} frames -> {folder}', flush=True)


def load_checkpoint(path, device, *, strict=True, report_path=None):
    if type(strict) is not bool:
        raise ValueError('strict_inference_weights must be True or False')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    config = dict(ck['config'])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.get('seed', 41))
        net = DepthModel(config, load_pretrained=False)
    report = load_matching_tensors(net, ck['model'], strict)
    if not report['loaded']:
        raise ValueError(f'{path}: no tensor matched the current model')
    report.update(source=str(Path(path).resolve()), strict_inference_weights=strict)
    net.weight_load = report
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    return net.to(device).eval(), config


if __name__ == '__main__':
    checkpoint = SETTINGS.get('checkpoint')
    if not checkpoint:
        raise SystemExit('set checkpoint in settings.py to run real captures')
    folder = Path(SETTINGS['output']) / 'real' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    net, config = load_checkpoint(checkpoint, SETTINGS['device'],
                                  strict=SETTINGS['strict_inference_weights'],
                                  report_path=folder / 'weight_load.json')
    run_real(net, config, folder, SETTINGS['device'])

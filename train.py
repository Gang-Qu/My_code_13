"""Train metric depth on whole frames, one epoch at a time.

A step is a single full frame: every tile is pushed through DA V2, the depth
tiles are stitched, a light fusion head restores full resolution, and the loss
is computed once on the stitched frame. After every epoch the held-out test set
and, optionally, the real captures are reconstructed and exported.
"""
from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import keep_training_frame, paired_files, read_pair, train_depth_threshold
from evaluate import evaluate
from metrics import loss_terms, make_amp
from model import DepthModel
from outputs import plot_curve, save_preview
from reconstruct_real import run_real
from settings import SETTINGS
from tiles import grid_shape


def training_pairs(c):
    pairs = paired_files(c['train_y'], c['train_depth'], training=True)
    if not pairs:
        raise ValueError(f'no paired frames in {c["train_y"]}')
    return pairs


def describe_frame(y, c):
    ny, nx = grid_shape(y.shape, c['tile_size'])
    return f'{y.shape[0]}x{y.shape[1]} -> {ny}x{nx} tiles of {c["tile_size"]}'


def train(c):
    threshold = train_depth_threshold(c)
    pairs = training_pairs(c)
    val = paired_files(c['val_y'], c['val_depth'])
    run = Path(c['output']) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding='utf8')

    torch.manual_seed(c['seed'])
    np.random.seed(c['seed'])
    device = torch.device(c['device'])
    net = DepthModel(c, load_pretrained=c.get('load_pretrained', True)).to(device)
    size = net.describe_size(c.get('expected_hw'))
    (run / 'model_size.json').write_text(json.dumps(size, indent=2), encoding='utf8')
    print(f'model: {size["params_total"]/1e6:.1f}M params '
          f'({", ".join(f"{k} {v}M" for k, v in size["params_millions"].items())})', flush=True)
    if 'tiles' in size:
        print(f'frame {c["expected_hw"]} -> {size["grid"][0]}x{size["grid"][1]} = {size["tiles"]} tiles '
              f'of {size["tile_size"]} px, DA input {size["da_input_size"]} px, '
              f'relative cost {size["relative_cost"]} (518 px tile = 1.0)', flush=True)
    report = net.weight_load or dict(details={}, sources={}, final_da_source='random init')
    (run / 'weight_load.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    for key, detail in report['details'].items():
        print(f'load {key}: matched {len(detail["loaded"])}, missing {len(detail["missing"])}, '
              f'extra {len(detail["unexpected"])}, shape {len(detail["shape_mismatch"])}', flush=True)

    opt = net.trainable_groups(c)
    amp, dtype, scaler = make_amp(c, device)
    history = []
    for epoch in range(1, c['epochs'] + 1):
        net.train()
        if c['freeze_da']:
            net.da.eval()
        elif c['freeze_encoder']:
            net.da.pretrained.eval()
        order = torch.randperm(len(pairs)).tolist()
        running, seen = 0.0, 0
        for step, idx in enumerate(order, 1):
            image, depth = pairs[idx]
            y, gt, valid, meta = read_pair(image, depth, c, training=True)
            if not keep_training_frame(meta, threshold):
                continue
            frame = torch.from_numpy(y).to(device)
            gt_t = torch.from_numpy(gt).to(device)[None]
            valid_t = torch.from_numpy(valid).to(device)[None]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                pred = net(frame)[None]
            terms = loss_terms(pred.float(), gt_t, valid_t, c)
            loss = terms['loss']
            every = int(c.get('train_save_every', 0) or 0)
            if every and step % every == 0:
                shot = run / 'train_preview' / f'epoch{epoch:03d}_step{step:06d}'
                path = save_preview(shot, f'{idx:04d}_{Path(image).stem}',
                                    y, pred.detach().float().cpu().numpy()[0], c, gt)
                print(f'\n  step {step}: train preview -> {path}', flush=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
                opt.step()
            running += float(loss.detach())
            seen += 1
            if step % c['train_log_every'] == 0 or step == len(order):
                print(f'\repoch {epoch}/{c["epochs"]} frame {step}/{len(order)} '
                      f'loss {running / max(seen, 1):.5f}  [{describe_frame(y, c)}]',
                      end='', flush=True)
        print(flush=True)
        if seen == 0:
            raise ValueError('no frame passed the depth-coverage filter; lower min_frame_depth_percent')

        path = run / 'checkpoints' / f'epoch_{epoch:03d}.pt'
        torch.save(dict(model=net.state_dict(), config=c, epoch=epoch), path)

        export = epoch % c['test_export_every'] == 0 or epoch == c['epochs']
        test = evaluate(net, c, val, run / 'test' / f'epoch{epoch:03d}', device, epoch,
                        export_images=export)
        mae = test['mae_m']
        acc = test['accuracy_3pct']
        print(f'epoch {epoch}: test MAE ' + ('n/a' if mae is None else f'{mae:.4f} m') +
              ', acc@3% ' + ('n/a' if acc is None else f'{acc:.1%}') +
              f', valid px {test["valid_pixels"]}', flush=True)
        if c['real_each_epoch']:
            if Path(c['real_dir']).is_dir():
                run_real(net, c, run / 'real' / f'epoch{epoch:03d}', device)
            else:
                print(f'  real: {c["real_dir"]} not found, skipped', flush=True)
        history.append(dict(epoch=epoch, train_loss=running / max(seen, 1),
                            mae_m=test['mae_m'], accuracy_3pct=test['accuracy_3pct'],
                            abs_rel=test['abs_rel']))
        (run / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
        plot_curve(run, history, 'mae_m', 'test MAE (m)')
        plot_curve(run, history, 'train_loss', 'training L1+edge loss')
    return run


if __name__ == '__main__':
    train(SETTINGS)

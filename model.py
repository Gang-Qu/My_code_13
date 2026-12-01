"""Tiled Depth Anything V2 for large frames.

One frame is cut into contiguous `tile_size` tiles, every tile is passed through
DA V2 together with a learned position encoding of its coordinates in the whole
frame, and the per-tile depth maps are stitched back before a light fusion head
and the loss.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent / 'da_vendor'))

from depth_anything_v2.dpt import DepthAnythingV2
from data import model_input
from fusion import TileFusion
from tiles import (blend_weights, coord_map, coverage, grid_starts, pad_frame, split_tiles,
                   stitch_tiles, stride_for)

SPECS = {'vits': (64, [48, 96, 192, 384]),
         'vitb': (128, [96, 192, 384, 768]),
         'vitl': (256, [256, 512, 1024, 1024])}


def model_spec(c):
    """Resolve the DPT width from settings, falling back to the official preset.

    Changing these widths no longer matches the pretrained file exactly; the
    loader keeps every compatible tensor and only re-initialises the layers
    whose shape changed.
    """
    default_features, default_channels = SPECS[c['encoder']]
    features = int(c.get('dpt_features') or default_features)
    channels = list(c.get('dpt_out_channels') or default_channels)
    if features < 1:
        raise ValueError('dpt_features must be positive')
    if len(channels) != 4 or any(int(v) < 1 for v in channels):
        raise ValueError('dpt_out_channels must list four positive widths')
    channels = [int(v) for v in channels]
    return features, channels


def da_input_size(tile, scale):
    """Side length DA runs at: a multiple of 14, at most `tile`."""
    if not 0 < scale <= 1:
        raise ValueError('da_input_scale must be in (0, 1]')
    return max(14, int(round(tile * scale / 14)) * 14)


class InverseDepthCalibration(nn.Module):
    """Shared affine map from relative inverse depth to metres (relative mode)."""

    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, relative_inverse):
        gate = F.softplus(self.log_scale)
        return 1.0 / (F.softplus(gate * relative_inverse + self.bias) + 1e-6)


def configure_attention(net, backend):
    """Select an attention implementation; state_dict names and shapes are unchanged."""
    from depth_anything_v2.dinov2_layers.attention import Attention
    if backend not in ('sdpa', 'original'):
        raise ValueError(f'attention_backend={backend!r}; use sdpa or original')
    if backend == 'sdpa' and not hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
        raise RuntimeError('attention_backend=sdpa needs PyTorch>=2.0; use original instead')
    for layer in net.modules():
        if isinstance(layer, Attention):
            layer.use_sdpa = backend == 'sdpa'


def load_matching_tensors(module, state, strict):
    """Copy only same-name, same-shape tensors; report everything that was skipped."""
    if not isinstance(state, dict):
        raise ValueError('expected a state_dict-like mapping of tensors')
    target = module.state_dict()
    matched, mismatches, incompatible = {}, {}, []
    for name in sorted(target.keys() & state.keys()):
        value = state[name]
        if not torch.is_tensor(value):
            incompatible.append(name)
        elif value.shape != target[name].shape:
            mismatches[name] = dict(source=list(value.shape), target=list(target[name].shape))
        else:
            matched[name] = value
    module.load_state_dict(state if strict else matched, strict=strict)
    return dict(loaded=sorted(matched), missing=sorted(target.keys() - state.keys()),
                unexpected=sorted(state.keys() - target.keys()),
                shape_mismatch=mismatches, incompatible=sorted(incompatible))


def load_training_weights(net, c):
    """Initialise DA from the official file, then overlay a checkpoint if given."""
    strict = c.get('strict_weight_load', False)
    priority = c.get('da_weight_priority', True)
    mode = c.get('da_model_type', 'metric')
    da_key = 'relative_da_weights' if mode == 'relative' else 'da_weights'
    order = ('checkpoint', da_key) if priority else (da_key, 'checkpoint')
    sources = {k: str(Path(c[k]).expanduser().resolve()) for k in order if c.get(k)}
    if not sources:
        raise ValueError(f'set {da_key} or checkpoint in settings.py')
    report = dict(details={}, sources=sources, final_da_source='initialization')
    for key, path in sources.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f'{key}: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if key == 'checkpoint':
            if not isinstance(state, dict) or 'model' not in state:
                raise ValueError(f'{path}: not a My_code_13 checkpoint')
            detail = load_matching_tensors(net, state['model'], strict)
        else:
            detail = load_matching_tensors(net.da, state, strict)
            report['final_da_source'] = str(path)
        report['details'][key] = detail
    return report


class DepthModel(nn.Module):
    def __init__(self, c, load_pretrained=True):
        super().__init__()
        features, channels = model_spec(c)
        mode = c.get('da_model_type', 'metric')
        if mode not in ('metric', 'relative'):
            raise ValueError("da_model_type must be 'metric' or 'relative'")
        maximum = c['metric_max_depth'] if mode == 'metric' else None
        if not 0 < c['depth_min'] < c['depth_max'] or (maximum is not None and c['depth_max'] > maximum):
            raise ValueError('check metric depth range and depth units')
        self.tile = int(c['tile_size'])
        if self.tile % 14:
            raise ValueError('tile_size must be a multiple of 14 (DINOv2 patch size)')
        self.overlap = int(c.get('tile_overlap', 0) or 0)
        self.stride = stride_for(self.tile, self.overlap)
        self.da = DepthAnythingV2(encoder=c['encoder'], features=features,
                                  out_channels=channels, max_depth=maximum)
        self.calibration = InverseDepthCalibration() if mode == 'relative' else None
        configure_attention(self.da, c['attention_backend'])
        self.checkpoint_tiles = c.get('checkpoint_tiles', True)
        self.tile_chunk = int(c.get('tile_chunk', 1))
        self.da_size = da_input_size(self.tile, float(c.get('da_input_scale', 1.0)))
        self.dpt_features, self.dpt_out_channels = features, channels
        self.coord_embed = None
        if c.get('use_coordinate_prior', True):
            self.coord_embed = nn.Conv2d(2, self.da.pretrained.embed_dim, 14, stride=14, bias=False)
            nn.init.zeros_(self.coord_embed.weight)
        self.fusion = (TileFusion(c.get('fusion_channels', 16), c.get('fusion_factor', 4),
                                  c.get('fusion_use_seam', True))
                       if c.get('use_fusion', True) else None)
        self._grid_cache = {}
        self.da.requires_grad_(not c['freeze_da'])
        self.da.pretrained.requires_grad_(not (c['freeze_encoder'] or c['freeze_da']))
        self.weight_load = load_training_weights(self, c) if load_pretrained else None

    # ------------------------------------------------------------------ tiles
    def _grid(self, hw, device, dtype):
        """Coordinates, blend weights and coverage depend only on the frame shape."""
        key = (tuple(hw), str(device))
        if key not in self._grid_cache:
            ys, _ = grid_starts(hw[0], self.tile, self.stride)
            xs, _ = grid_starts(hw[1], self.tile, self.stride)
            self._grid_cache[key] = dict(
                coords=coord_map(hw, self.tile, self.stride, device=device),
                weights=blend_weights(self.tile, self.stride, ys, xs, device=device),
                coverage=coverage(hw, self.tile, self.stride, device=device),
                grid=(len(ys), len(xs)))
        grid = self._grid_cache[key]
        return grid['coords'], grid['weights'], grid['coverage'].to(dtype), grid['grid']

    def _predict_chunk(self, tiles, coords):
        if self.da_size != self.tile:
            tiles = F.interpolate(tiles[:, None], size=(self.da_size, self.da_size),
                                  mode='bilinear', align_corners=False)[:, 0]
            coords = F.interpolate(coords, size=(self.da_size, self.da_size),
                                   mode='bilinear', align_corners=False)
        x = model_input(tiles)
        tokens = None
        if self.coord_embed is not None:
            tokens = self.coord_embed(coords).flatten(2).transpose(1, 2)
        depth = self.da(x, coord_tokens=tokens).float()
        if self.da_size != self.tile:
            depth = F.interpolate(depth[:, None], size=(self.tile, self.tile),
                                  mode='bilinear', align_corners=False)[:, 0]
        return self.calibration(depth) if self.calibration is not None else depth

    def tile_grid(self, hw):
        return grid_starts(hw[0], self.tile, self.stride), grid_starts(hw[1], self.tile, self.stride)

    def describe_size(self, hw=None):
        """Parameter counts and a relative cost estimate for the current settings."""
        parts = {}
        for name, module in (('da_encoder', self.da.pretrained), ('da_decoder', self.da.depth_head),
                             ('coordinate_prior', self.coord_embed), ('fusion', self.fusion),
                             ('calibration', self.calibration)):
            if module is not None:
                parts[name] = sum(p.numel() for p in module.parameters())
        info = dict(encoder=self.da.encoder, dpt_features=self.dpt_features,
                    dpt_out_channels=list(self.dpt_out_channels), tile_size=self.tile,
                    da_input_size=self.da_size, fusion_factor=getattr(self.fusion, 'factor', None),
                    params_total=sum(parts.values()),
                    params_millions={k: round(v / 1e6, 2) for k, v in parts.items()})
        if hw is not None:
            ys, _ = grid_starts(hw[0], self.tile, self.stride)
            xs, _ = grid_starts(hw[1], self.tile, self.stride)
            ny, nx = len(ys), len(xs)
            info.update(grid=[ny, nx], tiles=ny * nx, tile_overlap=self.overlap,
                        tile_stride=self.stride,
                        relative_cost=round(ny * nx * (self.da_size / 518) ** 2, 2))
        return info

    def forward(self, frame, return_tiles=False):
        """frame: (H, W) float tensor. Returns (H, W) metric depth."""
        if frame.ndim != 2:
            raise ValueError(f'expected a (H, W) frame, got {tuple(frame.shape)}')
        hw = tuple(frame.shape)
        padded, _ = pad_frame(frame, self.tile, self.stride)
        tiles = split_tiles(padded, self.tile, self.stride)
        coords, weights, coverage_map, _ = self._grid(hw, frame.device, frame.dtype)
        preds = []
        for y, p in zip(tiles.split(self.tile_chunk), coords.split(self.tile_chunk)):
            if (self.checkpoint_tiles and self.training and torch.is_grad_enabled()):
                out = torch.utils.checkpoint.checkpoint(self._predict_chunk, y, p, use_reentrant=False)
            else:
                out = self._predict_chunk(y, p)
            preds.append(out)
        coarse = stitch_tiles(torch.cat(preds), hw, self.tile, self.stride, weights)
        if self.fusion is not None:
            hint = coverage_map if self.fusion.use_seam else None
            coarse = self.fusion(coarse, frame.float(), hint)
        return (coarse, dict(tiles=tiles.shape[0], chunk=self.tile_chunk)) if return_tiles else coarse

    def trainable_groups(self, c):
        groups = []
        for module, lr in ((self.da.pretrained, c['lr_encoder']), (self.da.depth_head, c['lr_decoder']),
                           (self.coord_embed, c['lr_extra']), (self.fusion, c['lr_extra'])):
            if module is not None:
                params = [p for p in module.parameters() if p.requires_grad]
                if params:
                    groups.append(dict(params=params, lr=lr))
        if self.calibration is not None:
            groups.append(dict(params=list(self.calibration.parameters()), lr=c['lr_calibration'],
                               weight_decay=0.0))
        if not groups:
            raise ValueError('all weights frozen: unfreeze DA or enable an optional module')
        return torch.optim.AdamW(groups)

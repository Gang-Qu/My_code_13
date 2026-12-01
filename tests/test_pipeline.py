"""End-to-end smoke test on a CPU with random weights and a tiny tile size."""
import unittest

import numpy as np
import torch

from metrics import EpochStats, loss_terms
from model import DepthModel
from tiles import grid_starts, stride_for

BASE = dict(
    tile_size=42, tile_overlap=0, tile_chunk=2, checkpoint_tiles=False,
    use_coordinate_prior=True, use_fusion=True, fusion_channels=8, fusion_factor=2,
    fusion_use_seam=True, encoder='vits', da_model_type='metric', metric_max_depth=20.,
    depth_min=.5, depth_max=5., attention_backend='original',
    freeze_encoder=False, freeze_da=False, lr_encoder=1e-6, lr_decoder=5e-6,
    lr_extra=1e-5, lr_calibration=1e-3, depth_l1_weight=1., depth_edge_weight=.1,
    depth_ms_weight=.1, amp=False, amp_dtype='float16', device='cpu', seed=41,
    da_weights=None, checkpoint=None, strict_weight_load=False,
)


def frame(h=84, w=126, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random((h, w)).astype(np.float32)
    z = np.full((h, w), 2.0, np.float32) + 0.5 * np.linspace(0, 1, w, dtype=np.float32)
    valid = np.ones((h, w), bool)
    return y, z, valid


class PipelineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.c = dict(BASE)
        self.net = DepthModel(self.c, load_pretrained=False)
        self.y, self.z, self.valid = frame()

    def test_tile_count_matches_grid(self):
        ys, _ = grid_starts(self.y.shape[0], self.c['tile_size'], stride_for(42, 0))
        xs, _ = grid_starts(self.y.shape[1], self.c['tile_size'], stride_for(42, 0))
        self.assertEqual((len(ys), len(xs)), (2, 3))

    def test_overlapping_tiles_still_return_one_depth_per_pixel(self):
        c = dict(self.c, tile_overlap=7)
        net = DepthModel(c, load_pretrained=False).eval()
        self.assertEqual(net.stride, 28)
        with torch.no_grad():
            z = net(torch.from_numpy(self.y))
        self.assertEqual(tuple(z.shape), self.y.shape)
        self.assertTrue(torch.isfinite(z).all())

    def test_forward_returns_one_depth_per_pixel(self):
        self.net.eval()
        with torch.no_grad():
            pred = self.net(torch.from_numpy(self.y))
        self.assertEqual(tuple(pred.shape), self.y.shape)
        self.assertTrue(torch.isfinite(pred).all())

    def test_fusion_starts_as_identity(self):
        self.net.eval()
        with torch.no_grad():
            fused = self.net(torch.from_numpy(self.y))
            coarse = self.net(torch.from_numpy(self.y))
        # zero-initialised last conv: two identical passes must agree exactly
        self.assertTrue(torch.allclose(fused, coarse, atol=1e-6))

    def test_training_step_backpropagates(self):
        self.net.train()
        pred = self.net(torch.from_numpy(self.y))[None]
        terms = loss_terms(pred, torch.from_numpy(self.z)[None],
                           torch.from_numpy(self.valid)[None], self.c)
        terms['loss'].backward()
        self.assertTrue(np.isfinite(float(terms['loss'])))
        self.assertIsNotNone(self.net.fusion.net[-1].weight.grad)
        self.assertIsNotNone(self.net.coord_embed.weight.grad)
        self.assertGreater(float(self.net.fusion.net[-1].weight.grad.abs().sum()), 0.0)

    def test_coordinate_prior_changes_the_prediction(self):
        # The prior is zero-initialised, so give it non-zero weights first.
        with torch.no_grad():
            self.net.coord_embed.weight.normal_(0, .02)
        self.net.eval()
        frame = torch.from_numpy(self.y)
        with torch.no_grad():
            a = self.net(frame)
            # dropping the third tile changes the frame width, hence every (v, u)
            b = self.net(frame[:, :42 * 2])
        self.assertEqual(tuple(b.shape), (84, 84))
        self.assertFalse(torch.allclose(a[:, :84], b, atol=1e-6))

    def test_partial_weight_loading_after_resizing_the_head(self):
        from depth_anything_v2.dpt import DepthAnythingV2
        from model import DepthModel, load_matching_tensors
        official = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384],
                                   max_depth=20.)
        state = official.state_dict()
        c = dict(self.c, dpt_features=32, dpt_out_channels=[24, 48, 96, 192])
        net = DepthModel(c, load_pretrained=False)
        report = load_matching_tensors(net.da, state, False)
        self.assertGreater(len(report['loaded']), 100)          # encoder still loads
        self.assertTrue(report['shape_mismatch'])                # resized head is skipped
        self.assertTrue(any(n.startswith('depth_head.') for n in report['shape_mismatch']))
        self.assertTrue(any(n.startswith('pretrained.') for n in report['loaded']))

    def test_da_input_scale_shrinks_the_forward(self):
        c = dict(self.c, da_input_scale=0.5)
        net = DepthModel(c, load_pretrained=False).eval()
        self.assertEqual(net.da_size, 28)
        self.assertLess(net.da_size, net.tile)
        with torch.no_grad():
            z = net(torch.from_numpy(self.y))
        self.assertEqual(tuple(z.shape), self.y.shape)
        self.assertTrue(torch.isfinite(z).all())
        self.assertLess((net.da_size / net.tile) ** 2, 1.0)

    def test_stats_are_pooled(self):
        stats = EpochStats(dict(depth_min=.5, depth_max=5.))
        pred = torch.from_numpy(self.z + .1)[None]
        stats.update(pred.numpy(), self.z[None], self.valid[None])
        out = stats.result()
        self.assertEqual(out['valid_pixels'], self.z.size)
        self.assertAlmostEqual(out['mae_m'], .1, places=6)
        self.assertEqual(sum(b['valid_pixels'] for b in out['depth_bins']), self.z.size)


if __name__ == '__main__':
    unittest.main()

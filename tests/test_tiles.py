import unittest

import numpy as np
import torch

from tiles import (blend_weights, coord_map, coverage, grid_starts, pad_frame,
                   split_tiles, stitch_tiles, stride_for)


class TilingTest(unittest.TestCase):
    def test_grid_for_the_real_frame(self):
        stride = stride_for(518, 28)
        self.assertEqual(stride, 462)
        ys, ph = grid_starts(3672, 518, stride)
        xs, pw = grid_starts(5496, 518, stride)
        self.assertEqual((len(ys), len(xs)), (8, 12))
        self.assertEqual((ph, pw), (3752, 5600))          # 80 x 104 of padding, not 472 x 202

    def test_overlap_must_be_smaller_than_half_a_tile(self):
        with self.assertRaises(ValueError):
            stride_for(518, 259)
        self.assertEqual(stride_for(518, 0), 518)

    def test_split_and_stitch_are_lossless(self):
        frame = torch.arange(3672 * 5496, dtype=torch.float32).reshape(3672, 5496) % 1000
        padded, _ = pad_frame(frame, 518, 462)
        tiles = split_tiles(padded, 518, 462)
        self.assertEqual(tuple(tiles.shape), (96, 518, 518))
        ys, _ = grid_starts(3672, 518, 462)
        xs, _ = grid_starts(5496, 518, 462)
        weights = blend_weights(518, 462, ys, xs)
        back = stitch_tiles(tiles, (3672, 5496), 518, 462, weights)
        self.assertEqual(tuple(back.shape), (3672, 5496))
        self.assertTrue(torch.allclose(back, frame, atol=1e-3))

    def test_blend_weights_average_to_one(self):
        ys, _ = grid_starts(3672, 518, 462)
        xs, _ = grid_starts(5496, 518, 462)
        weights = blend_weights(518, 462, ys, xs)
        ones = torch.ones((len(ys) * len(xs), 518, 518))
        field = stitch_tiles(ones, (3672, 5496), 518, 462, weights)
        self.assertTrue(torch.allclose(field, torch.ones_like(field), atol=1e-4))

    def test_tiles_are_contiguous_in_raster_order(self):
        frame = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)
        tiles = split_tiles(frame, 2, 2)
        self.assertEqual(tiles.shape[0], 8)
        self.assertTrue(torch.equal(tiles[0], frame[0:2, 0:2]))
        self.assertTrue(torch.equal(tiles[3], frame[0:2, 6:8]))
        self.assertTrue(torch.equal(tiles[4], frame[2:4, 0:2]))

    def test_coordinates_are_global_and_shared_by_overlapping_tiles(self):
        coords = coord_map((3672, 5496), 518, 462)
        self.assertEqual(tuple(coords.shape), (96, 2, 518, 518))
        self.assertGreaterEqual(float(coords.min()), -1.0)
        self.assertLessEqual(float(coords.max()), 1.0)
        self.assertAlmostEqual(float(coords[0, 0, 0, 0]), -1.0, places=6)   # v at y=0
        self.assertAlmostEqual(float(coords[0, 1, 0, 0]), -1.0, places=6)   # u at x=0
        # tile 1 starts 462 px to the right, so column j-462 must equal column j of tile 0
        self.assertAlmostEqual(float(coords[1, 1, 0, 10]), float(coords[0, 1, 0, 472]), places=5)
        self.assertAlmostEqual(float(coords[1, 0, 100, 0]), float(coords[0, 0, 100, 0]), places=6)

    def test_coverage_counts_tiles_per_pixel(self):
        cov = coverage((1036, 2072), 518, 462)
        self.assertEqual(tuple(cov.shape), (1, 1, 1036, 2072))
        self.assertAlmostEqual(float(cov.max()), 1.0)
        self.assertGreater(float(cov[0, 0, 0, 462]), 0.0)
        self.assertGreater(float(cov[0, 0, 470, 480]), 0.0)


if __name__ == '__main__':
    unittest.main()

import unittest

import numpy as np
import torch

from tiles import (coord_map, grid_shape, pad_to_tiles, seam_map, split_tiles,
                   stitch_tiles)


class TilingTest(unittest.TestCase):
    def test_3672x5496_needs_8x11_tiles(self):
        self.assertEqual(grid_shape((3672, 5496), 518), (8, 11))
        self.assertEqual(grid_shape((3626, 5180), 518), (7, 10))

    def test_pad_and_roundtrip_is_lossless(self):
        rng = np.random.default_rng(0)
        frame = torch.from_numpy(rng.random((3672, 5496)).astype(np.float32))
        padded, original = pad_to_tiles(frame, 518)
        self.assertEqual(tuple(padded.shape), (8 * 518, 11 * 518))
        tiles = split_tiles(padded, 518)
        self.assertEqual(tuple(tiles.shape), (88, 518, 518))
        back = stitch_tiles(tiles, frame.shape, 518)
        self.assertEqual(tuple(back.shape), tuple(frame.shape))
        self.assertTrue(torch.equal(back, frame))

    def test_tiles_are_contiguous_not_interleaved(self):
        frame = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)
        tiles = split_tiles(frame, 2)
        # raster order: (0,0) (0,1) (0,2) (0,3) (1,0) ...
        self.assertEqual(tiles.shape[0], 8)
        self.assertTrue(torch.equal(tiles[0], frame[0:2, 0:2]))
        self.assertTrue(torch.equal(tiles[3], frame[0:2, 6:8]))
        self.assertTrue(torch.equal(tiles[4], frame[2:4, 0:2]))

    def test_coordinates_are_global_and_bounded(self):
        coords = coord_map((3672, 5496), 518, 8, 11)
        self.assertEqual(tuple(coords.shape), (88, 2, 518, 518))
        self.assertGreaterEqual(float(coords.min()), -1.0)
        self.assertLessEqual(float(coords.max()), 1.0)
        # tile 0 starts at the frame corner; tile 1 starts one tile to the right
        self.assertAlmostEqual(float(coords[0, 0, 0, 0]), -1.0, places=6)
        self.assertAlmostEqual(float(coords[0, 1, 0, 0]), -1.0, places=6)
        self.assertAlmostEqual(float(coords[1, 1, 0, 0]), 2 * 518 / 5495 - 1, places=5)
        self.assertAlmostEqual(float(coords[1, 0, 0, 0]), -1.0, places=6)
        # the same scene row keeps the same v whatever the tile
        self.assertAlmostEqual(float(coords[0, 0, 10, 0]), float(coords[1, 0, 10, 0]), places=6)

    def test_seam_map_marks_only_interior_borders(self):
        seam = seam_map((1036, 2072), 518, 2, 4, width=1)
        self.assertEqual(tuple(seam.shape), (1, 1, 1036, 2072))
        self.assertEqual(float(seam[0, 0, 518, 0]), 1.0)
        self.assertEqual(float(seam[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(seam[0, 0, 517, 0]), 0.0)


if __name__ == '__main__':
    unittest.main()

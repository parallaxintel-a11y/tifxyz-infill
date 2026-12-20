"""Synthetic checks for the offline visual comparison."""

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from compare_ct import regular, xy_cut
from ct_check import grid_points


class TestComparison(TestCase):
    def test_face_and_scored_slab_share_the_center_cell(self):
        grid = np.random.default_rng(71).normal(size=(6, 6, 3))
        image = regular(grid, 20)
        slab = grid_points(grid, (2, 2))
        self.assertEqual(image.shape, (100, 100, 3))
        assert_allclose(image[40:60, 40:60, ::-1], slab[4], atol=1e-13)

    def test_subdivision_preserves_all_vertices(self):
        grid = np.random.default_rng(19).uniform(size=(5, 7, 3))
        out = regular(grid, 4, 0)
        self.assertEqual(out.shape, (17, 25, 3))
        assert_array_equal(out[::4, ::4], grid)
        with self.assertRaises(ValueError):
            regular(grid, 0)

    def test_section_on_a_known_plane(self):
        y, x = np.mgrid[0:4, 0:5]
        grid = np.stack((x + 21, y + 83, x + 2 * y), axis=2)
        for z in (4, 4.25):
            lines = xy_cut(regular(grid, 4, 0), z, (21, 83))
            assert_allclose(lines[..., 0] + 2 * lines[..., 1], z)
            length = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
            self.assertTrue((length > 0).all())
            self.assertAlmostEqual(float(length.sum()), np.sqrt(20))

    def test_in_plane_edge_counted_once(self):
        y, x = np.mgrid[0:3, 0:4]
        grid = np.stack((x, y, y), axis=2)
        edges = xy_cut(grid, 1, (0, 0))
        self.assertEqual(edges.shape, (3, 2, 2))
        assert_allclose(edges[..., 1], 1)
        for z in (-1, 3):
            self.assertEqual(xy_cut(grid, z, (0, 0)).shape, (0, 2, 2))
        self.assertEqual(xy_cut(grid * 0, 0, (0, 0)).size, 0)

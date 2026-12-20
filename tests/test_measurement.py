"""Numerical cross-checks for the standalone reproduction scripts."""

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from ct_check import Volume, central_quad, grid_points


class CheckMeasurement(TestCase):
    def test_linear_interpolation_across_boundaries(self):
        rng = np.random.default_rng(42)
        cube = rng.integers(0, 256, size=(256, 256, 256), dtype=np.uint8)
        sample = rng.uniform(126.3, 129.2, size=(20, 20, 3))
        volume = Volume.__new__(Volume)
        volume.shape = np.array(cube.shape)
        volume.chunk = lambda k: cube[tuple(slice(128 * i, 128 * (i + 1)) for i in k)]
        got = volume.sample(sample)
        correct = map_coordinates(
            cube, np.moveaxis(sample, -1, 0), order=1, output=np.float64
        )
        assert_allclose(got, correct, rtol=1.0e-13, atol=1.0e-12)

    def test_quad_coordinates(self):
        y, x = np.mgrid[0:15, 0:15]
        a = np.stack((10 + 20 * x, 12 + 20 * y, 55 + 0 * x), axis=2).astype(float)
        m = (x >= 5) & (x <= 8) & (y >= 3) & (y <= 6)
        g = grid_points(a, central_quad(m))
        self.assertEqual(g.shape, (9, 20, 20, 3))
        assert_allclose(g[4, 0, 0], [55, 92.5, 130.5])
        assert_allclose(g[-1, -1, -1], [59, 111.5, 149.5])

"""Geometry and exclusion checks independent of the benchmark data files."""

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from matching import (
    Neighbors,
    deviations,
    local_distance,
    select,
    take,
    triangle_distance,
)
from overlap import unfiltered


def plane():
    i, j = np.indices((29, 31), dtype=float)
    return np.stack([20 * j + 100, 20 * i + 100, np.full(i.shape, 300.0)], axis=-1)


def subject():
    target = plane()
    target[11:14, 12:14] = -1
    return target


class Geometry(TestCase):
    def test_face_edge_corner_and_degeneracy(self):
        triangle = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]])
        queries = np.array(
            [[0.12, 0.24, 3.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [-2.0, -1.0, 0.0]]
        )
        assert_allclose(
            triangle_distance(queries, triangle), [3.0, np.sqrt(0.5), 0.0, np.sqrt(5)]
        )
        segment = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [2, 0, 0]])
        assert_allclose(
            triangle_distance(np.array([1.0, 1.0, 3.0]), segment), np.sqrt(10.0)
        )

    def test_distance_is_invariant_under_grid_flip_and_widening_is_monotone(self):
        grid = plane()
        grid[12, 13, 2] += 3.0
        p = np.array([[12, 13], [13, 12], [12, 12]])
        q = take(grid, p) + np.array(
            [[4.0, 8.0, 6.0], [5.0, 26.0, -9.0], [36.0, 32.0, -1.0]]
        )
        for radius in (1, 2):
            one = local_distance(q, grid, p, radius)
            rev = p.copy()
            rev[:, 0] = len(grid) - 1 - rev[:, 0]
            assert_allclose(local_distance(q, grid[::-1], rev, radius), one, atol=1e-10)
            assert_allclose(
                local_distance(q, grid.transpose(1, 0, 2), p[:, ::-1], radius),
                one,
                atol=1e-10,
            )
        self.assertTrue(
            (
                local_distance(q, grid, p, 2) <= local_distance(q, grid, p, 1) + 1.0e-10
            ).all()
        )

    def test_affine_reindex_unchanged_coordinates_and_normal_distance(self):
        grid = plane()[::-1].transpose(1, 0, 2)
        match = Neighbors("flipped", grid)
        toy = subject()
        selection, n_holes, within = select(toy, [match])
        self.assertEqual((len(selection), n_holes, within), (1, 1, 1))
        points, correspondence = selection[1]
        expected = take(plane(), points)
        assert_array_equal(take(grid, correspondence.ij), expected)
        errors = deviations(expected + [2.0, -1.0, -7.0], match, correspondence.ij)
        assert_allclose(list(errors.values()), 7.0)
        assert_array_equal(toy, subject())

    def test_missing_witness_rejects_entire_gap(self):
        partial = plane()
        partial[11, 13] = -1.0
        sel, _, _ = select(subject(), [Neighbors("partial", partial)])
        self.assertFalse(sel)

    def test_sheet_offset_and_open_padding(self):
        other = plane() + [0.0, 0.0, 5.0]
        sel, _, _ = select(subject(), [Neighbors("other", other)])
        self.assertFalse(sel)
        opened = subject()
        opened[:11, 11] = -1.0
        self.assertEqual(select(opened, [Neighbors("reference", plane())]), ({}, 0, 0))

    def test_reference_choice_uses_collar_only(self):
        ref = plane()
        secondary = ref + [0.0, 0.0, 1.0]
        ref[11:14, 12:14, 2] += 2
        sel, _, _ = select(subject(), [Neighbors("a", secondary), Neighbors("b", ref)])
        self.assertEqual(sel[1][1].source, "b")

    def test_precheck_retains_input_and_recovers_plane(self):
        original = subject().astype(np.float32)
        targets = np.argwhere(original[..., 0] == -1)
        values = unfiltered(original, targets)
        assert_array_equal(original, subject())
        assert_allclose(values, take(plane(), targets), atol=1.0e-6)

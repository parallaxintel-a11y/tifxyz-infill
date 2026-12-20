"""Check flattening metrics without requiring the optional libigl wheel."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from flatten import compare_uv, open_quads, template, unroll
from flatten_summary import METHODS, pair, validate


class TestFlatten(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((15, 17), dtype=bool)
        self.mask[6:9, 7:10] = True
        self.scale = (0.25, 0.125)
        self.faces, self.init, self.rim, self.edges = template(
            self.mask.shape, self.scale
        )

    def test_unit_block(self):
        faces, init, rim, edges = template((2, 2), self.scale)
        assert_array_equal(faces, [[2, 0, 1], [2, 1, 3]])
        assert_array_equal(init, [[0, 0], [4, 0], [0, 8], [4, 8]])
        self.assertEqual(len(set(rim)), 4)
        self.assertEqual(len(edges), 5)

    def test_drop_both_triangles_per_affected_quad(self):
        ids, faces = open_quads(self.mask, self.faces)
        self.assertFalse(self.mask.ravel()[ids].any())
        self.assertEqual(len(ids), self.mask.size - 9)
        self.assertEqual(len(faces), len(self.faces) - 2 * 16)
        self.assertEqual(set(faces.ravel()), set(range(len(ids))))
        extra = self.mask.copy()
        extra[7, 8] = False
        ids, _ = open_quads(extra, self.faces)
        self.assertEqual(np.sum(~extra) - len(ids), 1)

    def test_rigid_motion_does_not_change_the_measurement(self):
        moved = self.init @ np.array([[0.0, -1.0], [1.0, 0.0]]) + [541, -127]
        values = compare_uv(self.init, moved, self.mask, self.edges)
        for key in ("mean_edge", "p95_edge", "near_uv", "hidden_uv"):
            self.assertAlmostEqual(values[key], 0, places=10)
        scaled = compare_uv(self.init, moved * 1.1, self.mask, self.edges)
        self.assertGreater(scaled["mean_edge"], 0.39)
        self.assertGreater(scaled["near_uv"], 0.5)

    def test_hidden_displacement_cannot_enter_the_primary_score(self):
        changed = self.init.copy()
        changed[self.mask.ravel()] += [3, -4]
        result = compare_uv(self.init, changed, self.mask, self.edges)
        self.assertEqual(result["mean_edge"], 0)
        self.assertAlmostEqual(result["near_uv"], 0)
        self.assertAlmostEqual(result["hidden_uv"], 5)
        changed[self.mask.ravel()] = np.nan
        open_result = compare_uv(self.init, changed, self.mask, self.edges)
        self.assertEqual(open_result["mean_edge"], 0)
        self.assertIsNone(open_result["hidden_uv"])

    def test_reference_edge_set_by_exhaustive_grid_walk(self):
        lower = np.nonzero(self.mask)
        expected = []
        for a, b in self.edges:

            def distance(i):
                row, col = np.unravel_index(i, self.mask.shape)
                return min(max(abs(row - y), abs(col - x)) for y, x in zip(*lower))

            if 1 <= min(distance(a), distance(b)) <= 2:
                expected.append(np.linalg.norm(self.init[a] - self.init[b]))
        score = compare_uv(self.init, self.init * 2, self.mask, self.edges)
        self.assertEqual(score["edges"], len(expected))
        self.assertAlmostEqual(score["mean_edge"], np.mean(expected))
        self.assertAlmostEqual(score["p95_edge"], np.percentile(expected, 95))

    @unittest.skipUnless(importlib.util.find_spec("igl"), "optional SLIM dependency")
    def test_planar_grid_and_degenerate_geometry(self):
        xyz = np.column_stack([self.init, np.ones(len(self.init))]).reshape(
            *self.mask.shape, 3
        )
        for missing in (None, self.mask):
            visible = ~self.mask.ravel()
            measured = unroll(xyz, self.scale, missing)
            assert_allclose(measured[visible], self.init[visible], atol=1e-6)
        xyz[0, 1] = xyz[0, 0]
        with self.assertRaises(ArithmeticError):
            unroll(xyz, self.scale)


class TestPairing(unittest.TestCase):
    def setUp(self):
        self.base = [dict(dataset="a", crop="1", family="b", mask="r", gate="0")]
        obs = dict(
            **self.base[0],
            row="11",
            col="2",
            edges="15",
            mean_edge="0.02",
            p95_edge="0.05",
            near_uv="0.2",
            hidden_uv="0.5",
        )
        self.filled = [
            dict(obs, method=m, accepted=str(int(m != "adaptive"))) for m in METHODS
        ]
        self.control = [dict(obs, method="open", orphaned="0", hidden_uv="")]

    def combine(self):
        result = list(pair(self.base, self.filled, self.control))
        validate(self.base, result)
        return result[0]

    def test_all_methods_must_use_the_same_crop_and_edges(self):
        self.filled.reverse()
        self.assertEqual(self.combine()["adaptive_mean_edge"], "0.02")
        for field, value in [
            ("row", "12"),
            ("edges", "14"),
            ("mask", "s"),
            ("method", "extra"),
        ]:
            with self.subTest(field=field):
                original = self.control[0][field]
                self.control[0][field] = value
                with self.assertRaises(ValueError):
                    self.combine()
                self.control[0][field] = original

    def test_reject_incomplete_duplicate_and_altered_runs(self):
        row = self.filled.pop()
        with self.assertRaises(ValueError):
            self.combine()
        self.filled.append(self.filled[0])
        with self.assertRaises(ValueError):
            self.combine()
        self.filled[-1] = dict(row, accepted="1")
        with self.assertRaises(ValueError):
            self.combine()

    def test_empty_scores_only_for_open_surfaces_with_orphans(self):
        self.control[0].update(orphaned="2", edges="")
        with self.assertRaises(ValueError):
            self.combine()
        self.control[0].update(mean_edge="", p95_edge="", near_uv="")
        self.assertEqual(self.combine()["orphaned"], "2")
        for value in ("nan", "", "-0.2", "inf"):
            with self.subTest(value=value):
                self.filled[0]["hidden_uv"] = value
                with self.assertRaises(ValueError):
                    self.combine()

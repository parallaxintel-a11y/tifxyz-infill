"""Run with python -m unittest discover -s tests from an editable install."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from numpy.testing import assert_allclose, assert_array_equal

from tifxyz_infill import Config, repair, valid_nodes
from tifxyz_infill.core import (
    _partial,
    kernel_from_precision,
    precision,
    quality,
    solve_stencil,
)
from tifxyz_infill.io import load_surface, process


def fixture(dtype=np.float32):
    r, c = np.indices((41, 51), dtype=dtype)
    return np.stack(
        [22 + 3 * c - 0.5 * r, 27 + 3 * r + 0.25 * c, 130 - 0.25 * c + 0.5 * r], axis=2
    ).astype(dtype)


def bend():
    r, c = np.indices((51, 51), dtype=float)
    t = (c - 25) * 0.032
    return np.stack(
        [130 + 80 * np.sin(t), 3 * r + 15, 45 + 80 * np.cos(t) + 0.002 * r**2], axis=-1
    )


class TestGeometry(unittest.TestCase):
    def test_plane(self):
        for dtype in [np.float32, np.float64]:
            xyz = fixture(dtype)
            a = xyz.copy()
            a[16:25, 15:24] = -1
            before = a.copy()
            result = repair(a)
            self.assertEqual(result.inferred.sum(), 81)
            assert_array_equal(before, a)
            assert_allclose(result.xyz, xyz, atol=0.00005, rtol=0)
            self.assertEqual(result.xyz.dtype, dtype)
            assert_array_equal(result.xyz[~result.inferred], before[~result.inferred])

    def test_single_vertex_nan_or_negative_depth(self):
        xyz = fixture()
        for axis, value in ((0, -1), (2, -1), (2, 0), (1, np.nan), (0, np.inf)):
            a = xyz.copy()
            a[20, 25, axis] = value
            result = repair(a)
            self.assertEqual(result.inferred.sum(), 1)
            assert_allclose(result.xyz, xyz, rtol=0, atol=0.0001)
            self.assertTrue(np.isfinite(result.xyz).all())

    def test_unobserved_bytes_cannot_influence_estimate(self):
        a = bend()
        b = a.copy()
        a[20:31, 20:31] = -1
        b[20:31, 20:31, 0] = -1
        b[20:31, 20:31, 1:] = 987654321.0
        assert_array_equal(repair(a).xyz, repair(b).xyz)

    def test_transform(self):
        xyz = bend()
        xyz[21:28, 22:29] = -1
        before = repair(xyz)
        self.assertEqual(before.inferred.sum(), 49)
        q = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        offset = np.array([220, 600, 150.0])
        after = xyz @ q * 2.35 + offset
        after[~valid_nodes(xyz)] = -1
        result = repair(after)
        assert_array_equal(before.inferred, result.inferred)
        assert_allclose(
            result.xyz, before.xyz @ q * 2.35 + offset, atol=0.00005, rtol=0
        )

    def test_stencil_and_window_energy_agree(self):
        x = bend()
        m = np.zeros(x.shape[:2], bool)
        m[8:17, 20:25] = True
        m[12:14, 20:32] = True
        x[m] = -1
        for k in (3, 4, 6):
            p, _ = precision(x, ~m, k, 0.00001)
            left = solve_stencil(x, m, kernel_from_precision(p, k))
            right = _partial(x, ~m, m, p, k)
            assert_allclose(left, right, rtol=1e-9, atol=0.00001)

    def test_independent_components_and_transpose(self):
        src = fixture(np.float64)
        x = src.copy()
        x[15:19, 11:19] = -1
        x[17:21, 21:26] = -1
        a = repair(x)
        self.assertEqual(a.inferred.sum(), 52)
        self.assertTrue(any(r["partial"] for r in a.records))
        b = repair(x.swapaxes(0, 1))
        assert_allclose(a.xyz, b.xyz.swapaxes(0, 1), atol=0.00001)
        assert_allclose(a.xyz, src, atol=0.00001)

    def test_outer_padding_includes_diagonal_contact(self):
        a = fixture()
        for i in range(13):
            a[i, i] = -1
        a[12:15, 12:15] = -1
        result = repair(a)
        self.assertFalse(result.inferred.any())
        assert_array_equal(result.xyz, a)
        self.assertFalse(result.records)

    def test_absent_support(self):
        a = fixture()[:4, :4].copy()
        a[1, 1] = -1.0
        b = repair(a)
        self.assertEqual(b.records[0]["status"], "insufficient support")
        self.assertFalse(b.inferred.any())

    def test_artist_mask_protects_entire_component(self):
        a = fixture()
        a[18:22, 13:17] = -1
        blocked = np.zeros(a.shape[:2], bool)
        blocked[22, 17] = True
        result = repair(a, blocked=blocked)
        self.assertFalse(result.inferred.any())
        assert_array_equal(result.xyz, a)
        self.assertEqual(result.records[0]["status"], "protected mask")

    def test_limits_and_validation(self):
        a = fixture()
        a[21:24, 27:31] = -1
        self.assertEqual(
            repair(a, Config(max_nodes=10)).records[0]["status"], "size limit"
        )
        self.assertEqual(
            repair(a, Config(max_width=3)).records[0]["status"], "size limit"
        )
        for kwargs in ({"span": 1}, {"shrink": 0}, {"max_nodes": 0}, {"collar": 1}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        for shape in [(0, 20, 3), (1, 2), (3, 4, 1)]:
            with self.assertRaises(ValueError):
                repair(np.zeros(shape))
        with self.assertRaises(ValueError):
            repair(a, blocked=np.zeros((2, 2)))

    def test_guard_rails(self):
        a = fixture()
        m = np.zeros(a.shape[:2], bool)
        m[12, 12] = 1
        self.assertTrue(quality(a, m)["safe"])
        a[12, 12] = a[11, 12]
        self.assertFalse(quality(a, m)["safe"])
        a[12, 12] += 1000.0
        self.assertFalse(quality(a, m)["safe"])


class TestSurface(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.src = self.home / "input.tifxyz"
        self.src.mkdir()
        self.dest = self.home / "proposal.tifxyz"
        self.xyz = fixture()
        self.xyz[15:20, 23:28] = -1
        for k, name in enumerate("xyz"):
            tifffile.imwrite(
                self.src / (name + ".tif"), self.xyz[..., k], tile=(16, 16)
            )
        (self.src / "meta.json").write_text(
            json.dumps(
                dict(
                    format="tifxyz",
                    scale=[0.25, 0.27],
                    uuid="source",
                    bbox=[[0, 0, 0], [0, 0, 0]],
                )
            )
        )
        self.mask = np.full((82, 102, 3), 255, dtype=np.uint8)
        self.mask[25, 25, 0] = 0
        self.mask[22, 29, 1] = 0
        tifffile.imwrite(self.src / "mask.tif", self.mask, photometric="rgb")

    def test_geometry_round_trip_and_mask(self):
        a, mask, scale = load_surface(self.src)
        self.assertTrue(mask[12, 12])
        self.assertEqual(mask.sum(), 1)
        assert_array_equal(a, self.xyz)
        report = process(self.src, self.dest)
        self.assertEqual(report["vertices_proposed"], 25)
        b, mask2, scale2 = load_surface(self.dest)
        assert_array_equal(mask, mask2)
        assert_array_equal(scale, scale2)
        assert_array_equal(b[valid_nodes(a)], a[valid_nodes(a)])
        assert_allclose(b, fixture(), atol=0.0001)
        meta = json.loads((self.dest / "meta.json").read_text())
        self.assertEqual(meta["uuid"], "proposal")
        self.assertEqual(
            meta["bbox"], [b[~mask].min(0).tolist(), b[~mask].max(0).tolist()]
        )
        flags = tifffile.imread(self.dest / "inferred.tif")
        assert_array_equal(flags == 255, ~valid_nodes(a))
        with self.assertRaises(FileExistsError):
            process(self.src, self.dest)
        with self.assertRaises(ValueError):
            process(self.dest)
        with self.assertRaises(ValueError):
            process(self.src, self.src / "nested")

    def test_dry_run_and_bad_inputs(self):
        self.assertEqual(process(self.src)["vertices_proposed"], 25)
        self.assertFalse(self.dest.exists())
        tifffile.imwrite(self.src / "mask.tif", self.mask[:39])
        with self.assertRaises(ValueError):
            process(self.src, self.dest)
        self.assertFalse(self.dest.exists())
        (self.src / "meta.json").write_text('{"format":"tifxyz","scale":[0,1]}')
        with self.assertRaises(ValueError):
            load_surface(self.src)


if __name__ == "__main__":
    unittest.main()

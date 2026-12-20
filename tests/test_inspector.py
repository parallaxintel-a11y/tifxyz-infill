"""Selection controls, immutable inputs and positive-geometry edge diagnostics."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from numpy.testing import assert_array_equal

from tifxyz_infill.core import Config
from tifxyz_infill.inspector import (
    FORMAT,
    _patch,
    _read_run,
    _stretches,
    inspect,
)
from tifxyz_infill.io import load_surface, process


def snapshot(path):
    return {
        f.name: hashlib.sha256(f.read_bytes()).digest()
        for f in path.iterdir()
        if f.is_file()
    }


def image(path, a):
    tifffile.imwrite(path, a, photometric="minisblack", metadata=None)


class InspectorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = self.root = Path(folder.name)
        src = self.src = root / "original.tifxyz"
        src.mkdir()
        y, x = np.indices((62, 68), dtype=np.float32)
        points = np.stack([120 + x * 2, 22 + y, 51 + 0.01 * (x - y) ** 2], axis=2)
        points[15:18, 15:20] = -1
        points[20:22, 19:24] = -1
        points[35:38, 34:39] = np.nan
        points[0, 1:7] = -1
        mask = np.full((124, 136), 255, dtype="u1")
        mask[106:110, 16:20] = 0
        image(src / "mask.tif", mask)
        for j, c in enumerate("xyz"):
            image(src / (c + ".tif"), points[:, :, j])
        meta = dict(format="tifxyz", scale=[0.5, 1.0], uuid="synthetic-control")
        (src / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self.proposals = root / "review.tifxyz"
        process(src, self.proposals, Config(review=True))
        self.selected = root / "selected.tifxyz"
        self.choices = root / "choice.json"
        self.run = _read_run(src, self.proposals)
        self.ids = [r["component"] for r in self.run.queue]
        self.assertEqual(len(self.ids), 3)
        self.record = dict(
            format=FORMAT,
            fingerprint=self.run.fingerprint,
            keep=self.ids[:1],
            exclude=self.ids[1:2],
        )

    def apply(self, **updates):
        data = dict(self.record, **updates)
        self.choices.write_text(json.dumps(data), encoding="utf-8")
        return inspect(self.src, self.proposals, self.selected, self.choices)

    def test_boundary_protection_and_missing_neighbors(self):
        r = next(v for v in self.run.queue if v["box"][:2] == [15, 15])
        p = _patch(self.run, r)
        i = (20 - p["origin"][0]) * p["shape"][1] + 19 - p["origin"][1]
        self.assertIsNone(p["xyz"][i])
        self.assertNotIn(i, p["target"])
        self.assertEqual(len(p["target"]), 15)
        self.assertFalse(self.run.labels[self.run.blocked].any())
        self.assertFalse(self.run.labels[0, :].any())

    def test_inspect_without_private_metadata(self):
        viewer = self.root / "demo.html"
        inspect(self.src, self.proposals, viewer)
        contents = viewer.read_text(encoding="utf-8")
        for token in (
            "synthetic-control",
            str(self.root),
            "__INSPECTION_DATA__",
            "http://",
            "https://",
        ):
            self.assertNotIn(token, contents)
        data = json.loads(
            contents.split('id="dataset" type="application/json">')[1].split(
                "</script>"
            )[0]
        )
        self.assertEqual(data["fingerprint"], self.record["fingerprint"])
        self.assertEqual([p["id"] for p in data["patches"]], self.ids)
        self.assertRaises(FileExistsError, inspect, self.src, self.proposals, viewer)

    def test_selected_only_and_inputs_immutable(self):
        before = [snapshot(p) for p in (self.src, self.proposals)]
        summary = self.apply()
        self.assertEqual(summary["components_kept"], 1)
        selected, blocked, scale = load_surface(self.selected)
        mask = tifffile.imread(self.selected / "inferred.tif")
        desired = self.run.labels == self.ids[0]
        assert_array_equal(mask, desired.astype("u1") * 255)
        assert_array_equal(selected[desired], self.run.proposed[desired])
        assert_array_equal(selected[~desired], self.run.original[~desired])
        self.assertEqual(selected.dtype, self.run.original.dtype)
        self.assertEqual(
            selected[~desired].tobytes(), self.run.original[~desired].tobytes()
        )
        assert_array_equal(blocked, self.run.blocked)
        assert_array_equal(scale, self.run.scale)
        self.assertEqual(
            (self.src / "mask.tif").read_bytes(),
            (self.selected / "mask.tif").read_bytes(),
        )
        self.assertEqual(before, [snapshot(p) for p in (self.src, self.proposals)])
        report = json.loads((self.selected / "infill.json").read_text())
        self.assertEqual(report["selection"], self.record)
        decisions = {r["decision"] for r in report["components"] if "decision" in r}
        self.assertEqual(decisions, {"keep", "exclude", "pending"})
        self.assertRaises(ValueError, _read_run, self.src, self.selected)
        self.assertRaises(ValueError, process, self.selected)

    def test_no_explicit_choices_means_no_vertices(self):
        self.assertEqual(self.apply(keep=[], exclude=[])["vertices_kept"], 0)
        assert_array_equal(load_surface(self.selected)[0], self.run.original)

    def test_all_kept(self):
        self.apply(keep=self.ids, exclude=[])
        assert_array_equal(load_surface(self.selected)[0], self.run.proposed)

    def test_invalid_decisions_make_no_directory(self):
        for updates in [
            dict(keep=[-1]),
            dict(keep=[True]),
            dict(keep=[self.ids[0]] * 2),
            dict(exclude=[self.ids[0]]),
            dict(keep="all"),
            dict(keep=[float(self.ids[0])]),
            dict(unknown=[]),
            dict(fingerprint="different"),
            dict(format="invalid"),
        ]:
            with self.subTest(updates=updates):
                self.assertRaises(ValueError, self.apply, **updates)
                self.assertFalse(self.selected.exists())

    def test_proposal_changed_after_review(self):
        x = self.run.proposed[..., 0].copy()
        x[self.run.labels == self.ids[0]] += 0.01
        image(self.proposals / "x.tif", x)
        self.assertRaisesRegex(ValueError, "different run", self.apply)
        self.assertFalse(self.selected.exists())

    def test_observed_point_changed(self):
        y = self.run.original[..., 1].copy()
        y[12, 15] += 1
        image(self.src / "y.tif", y)
        self.assertRaisesRegex(ValueError, "outside the gaps", self.apply)

    def test_source_mask_changed(self):
        image(self.src / "mask.tif", np.zeros((124, 136), dtype="u1"))
        self.assertRaisesRegex(ValueError, "protected mask", self.apply)

    def test_cannot_write_inside_either_input(self):
        for path in (self.src, self.proposals):
            self.assertRaises(
                ValueError, inspect, self.src, self.proposals, path / "review.html"
            )
            self.assertRaises(FileExistsError, inspect, self.src, self.proposals, path)

    def test_partial_component_rejected(self):
        k = self.ids[0]
        i, j = np.argwhere(self.run.labels == k)[0]
        mask = tifffile.imread(self.proposals / "inferred.tif")
        mask[i, j] = 0
        image(self.proposals / "inferred.tif", mask)
        p = self.run.proposed.copy()
        p[i, j] = self.run.original[i, j]
        for index, c in enumerate("xyz"):
            image(self.proposals / (c + ".tif"), p[..., index])
        self.assertRaisesRegex(ValueError, "complete", self.apply)

    def test_reject_unranked_run(self):
        target = self.root / "unranked.tifxyz"
        process(self.src, target)
        self.assertRaisesRegex(ValueError, "--review", _read_run, self.src, target)


class ObservedEdges(unittest.TestCase):
    def test_axes_have_separate_scales(self):
        y, x = np.indices((5, 6), dtype=float)
        grid = np.stack([x, y * 100, np.ones_like(y)], axis=-1)
        observed = np.ones_like(x, dtype=bool)
        self.assertEqual(_stretches(grid, observed), [])
        grid[3, 3, 0] += 4
        # Distances 5 and 3 on that row. Only the former exceeds 3x.
        self.assertEqual(_stretches(grid, observed), [[20, 21, 5.0]])
        observed[3, 3] = False
        self.assertEqual(_stretches(grid, observed), [])

    def test_sparse_support(self):
        y, x = np.indices((2, 3), dtype=float)
        grid = np.stack([x, y, np.ones_like(y)], axis=-1)
        grid[1, 1, 0] = 1000
        self.assertEqual(_stretches(grid, np.ones_like(x, dtype=bool)), [])


if __name__ == "__main__":
    unittest.main()

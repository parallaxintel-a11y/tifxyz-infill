"""The optional review order must not alter the proposed surface."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from numpy.testing import assert_allclose, assert_array_equal

from tifxyz_infill import Config, repair
from tifxyz_infill.cli import main
from tifxyz_infill.core import _Response, _solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from review_metrics import concordance, split


def surface():
    r, c = np.indices((80, 90), dtype=np.float64)
    return np.stack(
        [20 + 4 * c, 50 + 4 * r, 70 + 2 * np.sin(0.12 * c) + 0.005 * r**2], axis=2
    )


def holes():
    x = surface()
    x[15:18, 15:18] = -1
    x[30:43, 35:48] = -1
    x[36:40, 50:53] = -1
    x[50:55, 70:73] = -1
    return x


class TestSensitivity(unittest.TestCase):
    def test_against_independent_dense_solve(self):
        from scipy.sparse import csc_matrix

        m = np.zeros((9, 10), bool)
        m[2:5, 4:8] = 1
        m[3:6, 6:7] = 1
        n = m.sum()
        rng = np.random.default_rng(45)
        b = rng.normal(size=(n, n))
        h = np.eye(n) + b.T @ b
        r = rng.normal(size=(n, 3))
        probe = _Response()
        got = _solve(csc_matrix(h), r, m, probe)
        assert_allclose(got, np.linalg.solve(h, r), atol=1e-13)
        # Direct distances make this independent of the implementation's EDT.
        d2 = (
            ((np.argwhere(m)[:, None] - np.argwhere(~m)[None, :]) ** 2)
            .sum(-1)
            .min(axis=1)
        )
        self.assertTrue(np.any(d2 > 1))
        force = d2 / np.linalg.norm(d2)
        expected = np.linalg.norm(np.linalg.solve(h, force)) ** 0.5
        self.assertAlmostEqual(expected, probe.gain)

    def test_rank_has_no_effect_on_shape_or_gate(self):
        x = holes()
        blocked = np.zeros(x.shape[:2], bool)
        blocked[51, 71] = 1
        ref = repair(x, blocked=blocked)
        run = repair(x, Config(review=True), blocked)
        self.assertEqual(
            [r["status"] for r in ref.records], [r["status"] for r in run.records]
        )
        assert_array_equal(run.xyz, ref.xyz)
        assert_array_equal(run.inferred, ref.inferred)
        self.assertTrue(any(r.get("partial") for r in run.records))
        self.assertFalse(
            any("review_rank" in r or "sensitivity" in r for r in ref.records)
        )
        select = []
        for r in run.records:
            if r["status"] == "proposed":
                select.append((r["review_rank"], r["sensitivity"]))
            else:
                self.assertNotIn("review_rank", r)
        ranks, values = zip(*sorted(select))
        self.assertEqual(ranks, (1, 2, 3))
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in values))
        self.assertEqual(list(values), sorted(values, reverse=True))

    def test_rescaling_and_reindexing(self):
        x = surface()
        missing = np.zeros(x.shape[:2], bool)
        missing[20:26, 20:34] = True
        missing[24:36, 30:33] = True
        y = x[..., [1, 0, 2]] * 2.5 + [31, 29, 18]
        x[missing] = -1
        y[missing] = np.nan

        def measure(data):
            (rec,) = repair(data, Config(review=True)).records
            self.assertEqual(rec["review_rank"], 1)
            return rec["sensitivity"]

        score = measure(x)
        self.assertGreater(score, 0)
        self.assertAlmostEqual(measure(y) / score, 2.5, places=6)
        self.assertAlmostEqual(measure(x[::-1].swapaxes(0, 1)) / score, 1, places=6)

    def test_planar_support(self):
        x = surface()
        x[..., 2] = 100.0
        x[23:37, 21:34] = -1
        (r,) = repair(x, Config(review=True)).records
        self.assertLess(r["sensitivity"], 1e-8)
        self.assertEqual(r["review_rank"], 1)

    def test_cli_and_report_agree(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.tifxyz"
            target = Path(d) / "review.tifxyz"
            path.mkdir()
            for k, ch in enumerate("xyz"):
                tifffile.imwrite(path / (ch + ".tif"), holes()[:, :, k])
            (path / "meta.json").write_text(
                json.dumps(dict(format="tifxyz", scale=[0.25, 0.25]))
            )
            stream = io.StringIO()
            args = ["app", str(path), str(target), "--review", "2"]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(stream):
                main()
            cli = json.loads(stream.getvalue())["review_first"]
            rows = json.loads((target / "infill.json").read_text())["components"]
            self.assertEqual([r["review_rank"] for r in cli], [1, 2])
            full = sorted(rows, key=lambda r: r["review_rank"])
            self.assertEqual(len(full), 4)
            for got, expected in zip(cli, full):
                self.assertEqual(got, {k: expected[k] for k in got})
            with (
                patch.object(sys, "argv", ["app", str(path), "--review", "-1"]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                main()

    def test_ties_and_per_surface_budget(self):
        rows = [
            dict(
                dataset=d,
                mask="same",
                sensitivity=z,
                p95=z,
                normal95=z,
                mean=z,
                area=10,
            )
            for d, z in [("a", 11), ("a", 2), ("a", 15), ("b", 1), ("b", 7)]
        ]
        self.assertEqual(concordance(rows, "sensitivity"), dict(pairs=4, agreement=1.0))
        self.assertEqual(concordance(rows, "area"), dict(pairs=4, agreement=0.5))
        worst = split(rows, "sensitivity", 5)
        self.assertEqual(worst["inspect"]["count"], 2)
        self.assertEqual(worst["inspect"]["p95"]["mean"], 11)
        self.assertEqual(worst["remaining"]["p95"]["at_least_10"], 1)
        tied = split(rows, "area", 10)
        self.assertEqual(tied["inspect"]["p95"]["mean"], 6)
        self.assertEqual(tied["p95_hits_over_ties"], [0, 1])
        self.assertEqual(worst["p95_hits_over_ties"], [1, 1])

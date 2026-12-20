"""Compare numeric CT samples in a small, fixed subset of the masked-grid trials.

Fetch only raw OME-Zarr level 0 chunks containing required interpolation samples.
The local cache is for research use. Do not upload CT or crop data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from fetch import BASE
from validate import TAGS, cases, predictions

HERE = Path(__file__).resolve().parent


def central_quad(mask):
    """One fully hidden grid cell closest to the centroid, ties in raster order."""
    ok = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    if not ok.any():
        raise ValueError("mask has no fully hidden quadrilateral")
    candidates = np.argwhere(ok)
    r2 = np.sum((candidates + 0.5 - np.argwhere(mask).mean(axis=0)) ** 2, axis=1)
    return candidates[np.argmin(r2)]


def grid_points(grid, start):
    """Return a fixed 9-layer slab on a 20 by 20 bilinear grid in CT zyx order."""
    i, j = start
    a, b, c, d = grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]
    y, x = np.mgrid[:20, :20][..., None].astype(float)
    y, x = (y + 0.5) / 20, (x + 0.5) / 20
    center = (1 - y) * ((1 - x) * a + x * b) + y * ((1 - x) * c + x * d)
    u = (1 - y) * (b - a) + y * (d - c)
    v = (1 - x) * (c - a) + x * (d - b)
    normal = np.cross(u, v)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if length.min() < 1e-10:
        raise ArithmeticError("degenerate quad")
    normal /= length
    return (
        center[None, ...] + np.arange(-4, 5)[:, None, None, None] * normal[None, ...]
    )[..., ::-1]


def cached_file(url, path, expected=None, offline=False):
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=38) as response:
                    b = response.read((expected or 65536) + 1)
                if expected and len(b) != expected:
                    raise ValueError("wrong chunk size")
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(b)
                tmp.replace(path)
                break
            except urllib.error.HTTPError as error:
                if (
                    expected
                    and error.code == 404
                    and b"<Code>NoSuchKey</Code>" in error.read(4096)
                ):
                    # Zarr v2 permits sparse arrays. Only a verified missing object
                    # has the declared fill value. Transport errors still fail.
                    path.with_suffix(".missing").write_text("Zarr fill value 0\n")
                    path.write_bytes(bytes(expected))
                    break
                if attempt == 2 or error.code < 500:
                    raise
                time.sleep(1 + attempt)
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    if expected is not None and path.stat().st_size != expected:
        raise ValueError("cached chunk has wrong size")
    return path


class Volume:
    def __init__(self, tag, key, folder, offline):
        if not key.startswith("PHerc") or not key.endswith(".zarr/") or ".." in key:
            raise ValueError("unrecognized data source")
        self.prefix = BASE + key + "0/"
        self.folder = folder / tag
        self.folder.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        meta = cached_file(
            self.prefix + ".zarray", self.folder / ".zarray", offline=offline
        )
        m = json.loads(meta.read_text())
        expected = dict(
            zarr_format=2,
            fill_value=0,
            order="C",
            dtype="|u1",
            compressor=None,
            filters=None,
            dimension_separator="/",
        )
        if any(m[k] != value for k, value in expected.items()) or m["chunks"] != [
            128,
            128,
            128,
        ]:
            raise ValueError("expected the raw uint8 Zarr v2 release")
        self.shape = np.array(m["shape"])
        self.paths = {}

    def file(self, k):
        key = "/".join(map(str, k))
        dst = self.folder / key.replace("/", "-")
        return k, cached_file(self.prefix + key, dst, 128**3, self.offline)

    def prepare(self, sites):
        """Fetch just chunks needed by any method's trilinear interpolation."""
        keys = set()
        for g in sites:
            a = g.reshape(-1, 3)
            lo = np.floor(a).astype(int)
            if (lo < 0).any() or (lo + 1 >= self.shape).any():
                raise ValueError("sample outside volume")
            lower = lo // 128
            upper = (lo + 1) // 128
            # A cross-chunk sample may need up to eight pieces.
            keys.update(map(tuple, np.unique(lower, axis=0)))
            crossed = (lower != upper).any(axis=1)
            if crossed.any():
                for bit in np.ndindex(2, 2, 2):
                    keys.update(
                        map(
                            tuple,
                            np.unique(
                                np.where(bit, upper[crossed], lower[crossed]), axis=0
                            ),
                        )
                    )
        if len(keys) > 80:
            raise ValueError("unexpected download size for one volume")
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.paths.update(pool.map(self.file, sorted(keys)))
        print("Chunks for", self.folder.name, len(keys), flush=True)

    @lru_cache(maxsize=24)
    def chunk(self, k):
        return np.fromfile(self.paths[k], dtype=np.uint8).reshape(128, 128, 128)

    def sample(self, site):
        """Evaluate trilinear interpolation at voxel-centered xyz projections."""
        loc = site.reshape(-1, 3)
        ijk = np.floor(loc).astype(int)
        w = loc - ijk
        out = np.zeros(len(loc))
        for b in np.ndindex(2, 2, 2):
            corners = ijk + b
            weights = np.where(b, w, 1 - w).prod(axis=1)
            keys = corners // 128
            offsets = corners % 128
            keycode = np.ravel_multi_index(keys.T, tuple((self.shape + 127) // 128))
            for idx in np.unique(keycode):
                sel = keycode == idx
                block = self.chunk(tuple(keys[np.argmax(sel)]))
                out[sel] += weights[sel] * block[tuple(offsets[sel].T)]
        return out.reshape(site.shape[:-1])

    def release_digest(self):
        h = hashlib.sha256()
        for k, p in sorted(self.paths.items()):
            h.update(("/".join(map(str, k)) + "\n").encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()


def inputs(tag):
    """Make every mesh prediction before requesting CT."""
    series = []
    for info, truth, missing in cases(tag, limit=5):
        cell = central_quad(missing)
        site = {"reference": grid_points(truth, cell)}
        results = {}
        obs = truth.astype(np.float32)
        obs[missing] = -1
        for method in TAGS:
            pred, allowed = predictions(method, obs, missing)
            estimate = obs.astype(float)
            estimate[missing] = pred.astype(np.float32)
            site[method] = grid_points(estimate, cell)
            results[method] = allowed
        series.append((info, site, results))
    return series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=HERE.parent / "data" / "ct")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    writer = None
    with args.output.open("x", newline="") as f:
        for tag, key in json.loads((HERE / "volumes.json").read_text()).items():
            trial = inputs(tag)
            ref = Volume(tag, key, args.cache, args.offline)
            ref.prepare(site[k] for _, site, _ in trial for k in site)
            digest = ref.release_digest()
            for info, site, accepted in trial:
                truth = ref.sample(site["reference"])
                for method in TAGS:
                    texture = ref.sample(site[method])
                    diff = texture - truth
                    row = dict(
                        **info,
                        method=method,
                        accepted=int(accepted[method]),
                        samples=diff.size,
                        mae=float(abs(diff).mean()),
                        rmse=float(np.mean(diff**2) ** 0.5),
                        mid_mae=float(abs(diff[4]).mean()),
                        layermean_mae=float(abs(diff.mean(axis=0)).mean()),
                        reference_std=float(truth.std()),
                        chunks=len(ref.paths),
                        absent=sum(
                            path.with_suffix(".missing").is_file()
                            for path in ref.paths.values()
                        ),
                        digest=digest,
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            ref.chunk.cache_clear()
            f.flush()


if __name__ == "__main__":
    main()

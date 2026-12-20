"""Paired numerical checks on a dense mesh with a known patch temporarily hidden."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
import tifffile
from scipy.signal import convolve2d

from tifxyz_infill.core import valid_nodes

HERE = Path(__file__).resolve().parent


@lru_cache
def load_native():
    fn = ctypes.CDLL(str(HERE / "native" / "vc.so")).vc_fill
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    return fn


def native(roi, missing):
    x = np.array(roi, dtype=np.float32, order="C", copy=True)
    x[missing] = -1
    n = load_native()(x.ctypes.data, *x.shape[:2], 0.0, 2000)
    if n != missing.sum() or not np.array_equal(x[~missing], roi[~missing]):
        raise ArithmeticError(
            f"native count or boundary mismatch {n} vs {missing.sum()}"
        )
    return x[missing].astype(np.float64)


def readmesh(name):
    p = HERE.parent / "data" / (name + ".tifxyz")
    mats = []
    for c in "xyz":
        mats.append(tifffile.imread(p / (c + ".tif")).astype(np.float32))
    return np.stack(mats, -1)


def interior(x):
    v = valid_nodes(x)
    hood = np.ones((3, 3), bool)
    return nd.label(nd.binary_fill_holes(v, structure=hood) & ~v, hood)


def samples(mesh, count, radius, seed):
    """Seeded disjoint crops. Content or successful solves never influence selection."""
    valid = valid_nodes(mesh)
    d = 2 * radius + 1
    ok = nd.minimum_filter(valid.astype("u1"), size=d, mode="constant", cval=0) > 0
    rng = np.random.default_rng(seed)
    for i in range(count):
        y, x = np.nonzero(ok)
        if len(x) == 0:
            return
        j = int(rng.integers(0, len(x)))
        r, c = int(y[j]), int(x[j])
        ok[
            max(r - 2 * radius, 0) : r + 2 * radius + 1,
            max(c - 2 * radius, 0) : c + 2 * radius + 1,
        ] = False
        yield (
            i,
            r,
            c,
            mesh[r - radius : r + radius + 1, c - radius : c + radius + 1].astype(
                float
            ),
        )


@lru_cache
def holes(n):
    yy, xx = np.indices((n, n)) - n // 2
    masks = [
        ("small", (abs(yy) <= 2) & (abs(xx) <= 2)),
        ("disc", yy**2 + xx**2 <= 7**2),
        (
            "crack",
            (abs(xx) <= 10) & (abs(yy - 0.4 * xx - 1.7 * np.sin(xx * 0.49)) < 2.2),
        ),
        ("oblong", ((xx + 0.45 * yy) / 5.2) ** 2 + ((yy - 0.45 * xx) / 11.5) ** 2 <= 1),
        ("square", (abs(yy) <= 9) & (abs(xx) <= 9)),
    ]
    return masks


def eval_geom(truth, xy, missing):
    """Distances in voxels, with scale-normalized and surface-normal errors."""
    rec = truth.copy()
    rec[missing] = xy
    center = truth[missing]
    yy, xx = np.where(missing)
    hu = truth[yy, xx + 1] - truth[yy, xx - 1]
    hv = truth[yy + 1, xx] - truth[yy - 1, xx]
    step = (np.linalg.norm(hu, axis=1) + np.linalg.norm(hv, axis=1)) * 0.25
    n = np.cross(hu, hv)
    nn = np.linalg.norm(n, axis=1)
    nh = n / np.maximum(nn[:, None], 1e-10)
    rec_n = np.cross(
        rec[yy, xx + 1] - rec[yy, xx - 1], rec[yy + 1, xx] - rec[yy - 1, xx]
    )
    delta = xy - center
    d = np.linalg.norm(delta, axis=-1)
    dn = np.abs((delta * nh).sum(axis=1))
    return dict(
        n=len(d),
        mean=d.mean(),
        p50=np.median(d),
        p95=np.quantile(d, 0.95),
        maximum=d.max(),
        normal=dn.mean(),
        normal95=np.quantile(dn, 0.95),
        rmse=np.sqrt(np.mean(d * d)),
        relative=np.mean(d / np.maximum(step, 0.00001)),
        folds=int(np.sum(np.sum(rec_n * n, axis=1) <= 0)),
    )


lap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
bi = convolve2d(lap, lap)

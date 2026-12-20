"""Match naturally occurring gaps to another geometric trace before testing any fill."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from tifxyz_infill.core import NEIGHBORS, Config, valid_nodes


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def take(data, indices):
    return data[indices[..., 0], indices[..., 1]]


@dataclass
class GridMatch:
    source: str
    offset: float
    fraction: float
    ij: np.ndarray


class Neighbors:
    """The comparison surface is never exposed to either estimator."""

    def __init__(self, name, xyz):
        self.name = name
        self.xyz = xyz.astype(np.float64, copy=False)
        known = valid_nodes(xyz)
        self.grid = np.argwhere(known)
        self.positions = take(self.xyz, self.grid)
        self.tree = cKDTree(self.positions)
        self.interior = ndi.binary_erosion(known, structure=NEIGHBORS)
        cross = ndi.binary_erosion(known)
        normals = np.cross(*np.gradient(self.xyz, axis=(0, 1)))
        lengths = np.linalg.norm(normals, axis=2)
        self.reliable = take(cross & (lengths > 1e-6), self.grid)
        self.normals = normals / np.maximum(1e-6, lengths[..., None])

    def transfer(self, xyz, ring, target):
        if len(ring) < 12:
            return None
        values = take(xyz, ring)
        distance, index = self.tree.query(values)
        close = distance <= 18
        if close.mean() < 0.85:
            return None
        points = self.grid[index]
        # A shift of the source indices keeps the linear fit well scaled.
        centre = ring.mean(axis=0)
        design = np.c_[ring - centre, np.ones(len(ring))]
        fit, _, rank, _ = np.linalg.lstsq(design[close], points[close], rcond=None)
        if rank != 3:
            return None
        sv = np.linalg.svd(fit[:2], compute_uv=False)
        if sv[1] < 0.5 or sv[0] > 2:
            return None
        residual = np.linalg.norm(design @ fit - points, axis=1)
        fraction = float(np.mean(close & (residual <= 1.2)))
        if fraction < 0.85:
            return None
        usable = close & self.reliable[index]
        if usable.sum() < 12 or usable.mean() < 0.6:
            return None
        delta = values[usable] - self.positions[index[usable]]
        normal = take(self.normals, points[usable])
        offset = float(np.median(np.abs(dot(delta, normal))))
        if offset > 3:
            return None
        predicted = np.c_[target - centre, np.ones(len(target))] @ fit
        mapped = np.rint(predicted).astype(np.intp)
        if np.any(mapped < 1) or np.any(mapped >= np.array(self.interior.shape) - 1):
            return None
        if not take(self.interior, mapped).all():
            return None
        return GridMatch(self.name, offset, fraction, mapped)


def select(xyz, refs, config=Config()):
    valid = valid_nodes(xyz)
    regions, _ = ndi.label(~valid, NEIGHBORS)
    result = {}
    n_all = 0
    within = 0
    for k, box in enumerate(ndi.find_objects(regions), 1):
        if any(
            interval.start == 0 or interval.stop == dim
            for interval, dim in zip(box, valid.shape)
        ):
            continue
        n_all += 1
        target = np.argwhere(regions[box] == k) + np.array([s.start for s in box])
        if (
            len(target) > config.max_nodes
            or max(s.stop - s.start for s in box) > config.max_width
        ):
            continue
        within += 1
        cut = tuple(slice(max(0, s.start - 4), s.stop + 4) for s in box)
        radius = ndi.binary_dilation(
            regions[cut] == k, structure=NEIGHBORS, iterations=4
        )
        ring = np.argwhere(radius & valid[cut]) + np.array([s.start for s in cut])
        candidates = [
            m for r in refs if (m := r.transfer(xyz, ring, target)) is not None
        ]
        if candidates:
            result[k] = (
                target,
                min(candidates, key=lambda item: (item.offset, item.source)),
            )
    return result, n_all, within


def triangle_distance(query, corners):
    """Distances from broadcast points to closed triangles, degenerate edges included."""
    a, b, c = (corners[..., j, :] for j in range(3))

    def segment(x, y):
        v = y - x
        t = np.clip(dot(query - x, v) / np.maximum(dot(v, v), 1e-30), 0.0, 1.0)
        return np.linalg.norm(query - x - t[..., None] * v, axis=-1)

    edges = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
    e = b - a
    f = c - a
    normal = np.cross(e, f)
    denom = dot(normal, normal)
    safe = np.maximum(denom, 1e-24)
    u = dot(np.cross(query - a, f), normal) / safe
    v = dot(np.cross(e, query - a), normal) / safe
    inside = (denom > 1e-24) & (u >= 0) & (v >= 0) & (u + v <= 1)
    perp = np.abs(dot(query - a, normal)) / np.sqrt(safe)
    return np.where(inside, perp, edges)


def local_distance(query, reference, mapped, radius):
    """Average two triangle-mesh distances, one per consistent diagonal choice."""
    offsets = np.array(list(np.ndindex((2 * radius,) * 2))) - radius
    square = (
        mapped[:, None, None, :]
        + offsets[None, :, None, :]
        + np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    )
    bounds = np.array(reference.shape[:2])
    present = np.all((square >= 0) & (square < bounds), axis=(2, 3))
    quads = take(reference, np.clip(square, 0, bounds - 1))
    present &= valid_nodes(quads).all(axis=2)
    if not present.any(axis=1).all():
        raise ValueError("outside supported neighborhood")
    quads = np.where(present[..., None, None], quads, 0.0)
    diagonals = []
    for halves in ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]):
        tri = quads[:, :, halves, :]
        distances = triangle_distance(query[:, None, None, :], tri)
        diagonals.append(np.where(present, distances.min(axis=2), np.inf).min(axis=1))
    return np.mean(diagonals, axis=0)


def deviations(points, ref, mapped):
    """Summary in voxels for the same comparison patch for both methods."""
    pts = points.astype(np.float64)
    norm = take(ref.normals, mapped)
    if not (np.linalg.norm(norm, axis=1) > 0.999).all():
        raise ValueError("no surface normal at target")
    return dict(
        patch3=local_distance(pts, ref.xyz, mapped, 1).mean(),
        patch5=local_distance(pts, ref.xyz, mapped, 2).mean(),
        tangent=np.abs(dot(pts - take(ref.xyz, mapped), norm)).mean(),
    )

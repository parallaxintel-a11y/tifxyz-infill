"""How far does a repair move the intact neighborhood after SLIM flattening?"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt
from validate import HERE, cases, predictions


@lru_cache(maxsize=8)
def template(shape, scale):
    """Full grid, with each quad split along its southwest to northeast diagonal."""
    row, col = np.indices(shape)
    ids = np.arange(row.size, dtype=np.int32).reshape(shape)
    nw, ne = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    sw, se = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.empty((2 * nw.size, 3), dtype=np.int32, order="F")
    faces[::2] = np.column_stack([sw, nw, ne])
    faces[1::2] = np.column_stack([sw, ne, se])
    step = 1 / np.asarray(scale, dtype=np.float32)
    init = np.column_stack([col.ravel(), row.ravel()]).astype(np.float32) * step
    rim = ids[(row == 0) | (row == shape[0] - 1) | (col == 0) | (col == shape[1] - 1)]
    edges = np.concatenate([faces[:, [i, j]] for i, j in ((0, 1), (1, 2), (2, 0))])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return faces, np.asfortranarray(init, dtype=np.float64), rim, edges


def open_quads(mask, faces):
    """Keep both triangles only if all four corners survive."""
    intact = ~mask.ravel()[faces].reshape(-1, 6).any(axis=1)
    kept = faces[np.repeat(intact, 2)]
    ids, inverse = np.unique(kept.ravel(), return_inverse=True)
    return ids, np.asfortranarray(inverse.reshape(-1, 3), dtype=np.int32)


def unroll(grid, scale, missing=None):
    import igl

    faces, uv, rim, _ = template(grid.shape[:2], scale)
    xyz = np.asfortranarray(grid.reshape(-1, 3), dtype=np.float64)
    if missing is not None:
        ids, faces = open_quads(missing, faces)
        if len(ids) != np.count_nonzero(~missing):
            raise ValueError("an observed vertex has no surviving quad")
        xyz = np.asfortranarray(xyz[ids])
        uv = np.asfortranarray(uv[ids])
        rim = np.searchsorted(ids, rim).astype(np.int32)
    a, b, c = (xyz[f] for f in faces.T)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ArithmeticError("degenerate source triangle")
    state = igl.slim_precompute(
        xyz,
        faces,
        uv.copy(order="F"),
        igl.SYMMETRIC_DIRICHLET,
        rim,
        np.asfortranarray(uv[rim]),
        0.0,
    )
    flat = igl.slim_solve(state, 50).copy()
    if not np.isfinite(flat).all():
        raise ArithmeticError("non-finite flattening")
    x, y, z = (flat[f] for f in faces.T)
    u, v = y - x, z - x
    if np.any(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] <= 0):
        raise ArithmeticError("collapsed or flipped UV triangle")
    if missing is not None:
        padded = np.full((grid.shape[0] * grid.shape[1], 2), np.nan)
        padded[ids] = flat
        return padded
    return flat


def compare_uv(truth, result, mask, edges):
    """Use visible-only edge length changes. Also compare positions without rescaling."""
    distance = distance_transform_cdt(~mask, metric="chessboard").ravel()
    near = (distance > 0) & (distance <= 2)
    d = distance[edges].min(axis=1)
    p, q = edges[(d > 0) & (d <= 2)].T

    def lengths(uv):
        return np.linalg.norm(uv[p] - uv[q], axis=1)

    delta = np.abs(lengths(result) - lengths(truth))
    far = distance > 4
    if not len(delta) or far.sum() < 3 or not (distance == 0).any():
        raise ValueError("mask lacks support")
    a = truth - truth[far].mean(axis=0)
    b = result - result[far].mean(axis=0)
    u, _, vt = np.linalg.svd(b[far].T @ a[far])
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    moved = np.linalg.norm(b @ u @ vt - a, axis=1)
    return {
        "edges": len(delta),
        "mean_edge": delta.mean(),
        "p95_edge": np.percentile(delta, 95),
        "near_uv": moved[near].mean(),
        "hidden_uv": moved[distance == 0].mean() if np.isfinite(result).all() else None,
    }


def evaluate(name, leave_open=False):
    meta = json.loads(
        (HERE.parent / "data" / (name + ".tifxyz") / "meta.json").read_text()
    )
    scale = tuple(meta["scale"])
    last = None
    methods = ("open",) if leave_open else ("vc", "biharmonic", "adaptive")
    for info, truth, mask in cases(name):
        if info["crop"] != last:
            intact = unroll(truth, scale)
            last = info["crop"]
        faces, _, _, edges = template(mask.shape, scale)
        for method in methods:
            grid = truth.astype(np.float32, copy=True)
            grid[mask] = -1.0
            entry = {**info, "method": method, "accepted": ""}
            if leave_open:
                ids, _ = open_quads(mask, faces)
                entry["orphaned"] = int(np.count_nonzero(~mask) - len(ids))
                if entry["orphaned"]:
                    yield {
                        **entry,
                        "edges": "",
                        "mean_edge": "",
                        "p95_edge": "",
                        "near_uv": "",
                        "hidden_uv": "",
                    }
                    continue
            else:
                hidden, accepted = predictions(method, grid, mask)
                grid[mask] = hidden
                entry["accepted"] = int(accepted)
            if not np.array_equal(grid[~mask], truth[~mask]):
                raise ValueError("an observed point changed")
            flat = unroll(grid, scale, mask if leave_open else None)
            values = compare_uv(intact, flat, mask, edges)
            for k, v in values.items():
                entry[k] = (
                    "" if v is None else v if k == "edges" else round(float(v), 8)
                )
            yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--leave-open", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    catalog = json.loads((HERE / "datasets.json").read_text())
    names = [r["id"] for r in catalog if r["group"] == "external"]
    if args.only and not set(args.only).issubset(names):
        parser.error("choose a held-out dataset name")
    with args.output.open("x", newline="") as out:
        writer = None
        for name in names:
            if args.only and name not in args.only:
                continue
            print(name, flush=True)
            for entry in evaluate(name, args.leave_open):
                if writer is None:
                    writer = csv.DictWriter(
                        out, fieldnames=list(entry), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(entry)
                out.flush()


if __name__ == "__main__":
    main()

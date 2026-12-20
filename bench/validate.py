"""Compare five methods on masked public meshes. Save numerical metrics only."""

import argparse
import csv
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from compare import bi, eval_geom, holes, interior, lap, native, readmesh, samples
from scipy.ndimage import find_objects

from tifxyz_infill import Config, repair
from tifxyz_infill.core import infer, solve_stencil

HERE = Path(__file__).resolve().parent
SEED = 8731
RADIUS = 22
LIMIT = 44
TAGS = ["vc", "harmonic", "biharmonic", "isotropic", "adaptive"]


@lru_cache
def real_shapes():
    """Copy just the topology of losses in a different source segment."""
    labels, _ = interior(readmesh("p500-275"))
    out = []
    for number, sl in enumerate(find_objects(labels), 1):
        local = labels[sl] == number
        if 12 <= local.sum() <= 350 and max(local.shape) <= 21:
            full = np.zeros((2 * RADIUS + 1,) * 2, dtype=bool)
            h, w = local.shape
            y, x = RADIUS - h // 2, RADIUS - w // 2
            full[y : y + h, x : x + w] = local
            out.append((f"real-{number}", full))
    if not out:
        raise ValueError("no transferable masks")
    return out


def predictions(tag, grid, mask):
    """Primary comparison includes component detection and quality for both patch solvers."""
    if tag == "vc":
        return native(grid, mask), True
    if tag in ("harmonic", "biharmonic"):
        return solve_stencil(
            grid.astype(np.float64), mask, lap if tag == "harmonic" else bi
        ), True
    cfg = Config(shrink=1) if tag == "isotropic" else Config()
    result = repair(grid, cfg)
    if not np.array_equal(grid[~mask], result.xyz[~mask]):
        raise ValueError("observed point changed")
    if np.array_equal(mask, result.inferred):
        return result.xyz[mask], True
    # Report unfiltered accuracy as well if the safety check held the proposal.
    # Restrict the estimate to the same bounding box and collar as the CLI.
    sl = find_objects(mask.astype("u1"))[0]
    box = tuple(
        slice(max(0, x.start - cfg.collar), min(n, x.stop + cfg.collar))
        for x, n in zip(sl, mask.shape)
    )
    trial, _ = infer(grid[box], mask[box], cfg)
    return trial, False


def score(truth, mask, tag):
    # The solver function receives no labels through the grid, any other
    # argument or hidden state. Round each method's predictions to float32.
    grid = truth.astype(np.float32, copy=True)
    grid[mask] = -1.0
    t = time.perf_counter_ns()
    pred, accepted = predictions(tag, grid, mask)
    ms = (time.perf_counter_ns() - t) * 1.0e-6
    if pred.shape != truth[mask].shape or not np.isfinite(pred).all():
        raise ArithmeticError("missing prediction")
    pred = pred.astype(np.float32).astype(np.float64)
    return dict(
        method=tag, accepted=int(accepted), ms=ms, **eval_geom(truth, pred, mask)
    )


def cases(name, limit=LIMIT):
    a = readmesh(name)
    shapes = real_shapes()
    masks = holes(2 * RADIUS + 1)
    for i, y, x, mesh in samples(a, limit, RADIUS, SEED):
        for label, (kind, mask) in [
            ("geometric", masks[i % len(masks)]),
            ("transferred", shapes[i % len(shapes)]),
        ]:
            yield (
                dict(dataset=name, crop=i, row=y, col=x, family=label, mask=kind),
                mesh,
                mask,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--group", choices=["external", "development"], default="external")
    p.add_argument("--only", nargs="+")
    p.add_argument("--limit", type=int, default=LIMIT)
    args = p.parse_args()
    if args.limit < 1:
        p.error("choose a positive crop count")
    catalog = json.loads((HERE / "datasets.json").read_text())
    selected = [
        x["id"]
        for x in catalog
        if x["group"] == args.group and (not args.only or x["id"] in args.only)
    ]
    if not selected:
        p.error("no matching datasets")
    # Pay import and first-call setup away from the measured runs.
    _, x, m = next(cases("p9b-small", 1))
    for tag in TAGS:
        score(x, m, tag)
    trial = 0
    with args.output.open("x", newline="") as handle:
        writer = None
        for name in selected:
            print("Starting", name, flush=True)
            for info, truth, mask in cases(name, args.limit):
                shift = trial % len(TAGS)
                for tag in TAGS[shift:] + TAGS[:shift]:
                    entry = {**info, **score(truth, mask, tag)}
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(entry))
                        writer.writeheader()
                    writer.writerow(entry)
                handle.flush()
                trial += 1
            print("Completed", name, "total", trial, flush=True)


if __name__ == "__main__":
    main()

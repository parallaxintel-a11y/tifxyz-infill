"""Draw registered surface and XY comparisons locally for research.

Install Pillow 10.1+ for this optional figure. Run bench/fetch.py for p500-275
and the selected grid, then bash bench/reference.sh. Run this script from
the repository root. Keep the generated images under runs/ with the scans.

Try: python bench/compare_ct.py --dataset p500-612

The default grid uses six cases (about 30 MiB for missing CT chunks on a
fresh cache). For all 36 cases, repeat on p139-w29, p306-w74 and p841-14.
The upper row samples five cells per axis. The lower row shows the same
128 x 128 slice through the nearest integer Z to the original cell center.
Its overlays intersect a 9 x 9 cell patch with that plane after subdivision.
A trace can miss the plane or fall outside the frame. The scores use the
nine layers of the center cell before display resampling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ct_check import Volume, central_quad, grid_points
from validate import cases, predictions

HERE = Path(__file__).resolve().parent
SERIES = ("p139-w29", "p306-w74", "p841-14", "p500-612")
METHODS = ("reference", "vc", "biharmonic", "adaptive")
LABELS = ("Held-out surface", "VC with Ceres", "Biharmonic", "Local covariance")


def xy_cut(grid, z, origin):
    """Intersect a triangulated xyz grid with one plane. Output pairs in pixel space.

    A horizontal edge in the plane is retained only on the lower side.
    Fully coplanar triangles have no unique intersection line and are omitted.
    """
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    tri = np.stack((a, b, d, a, d, c), axis=2).reshape(-1, 3, 3)
    below = tri[..., 2] < z
    active = below.any(axis=1) & ~below.all(axis=1)
    if not active.any():
        return np.empty((0, 2, 2))
    left = tri[active]
    right = np.roll(left, -1, axis=1)
    cross = (left[..., 2] < z) != (right[..., 2] < z)
    p, q = left[cross], right[cross]
    t = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    xy = p[:, :2] + (q[:, :2] - p[:, :2]) * t[:, None]
    edges = xy.reshape(-1, 2, 2) - np.array(origin)
    return edges[np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1) > 1e-9]


def regular(grid, parts, offset=0.5):
    """Subdivide each surface cell by bilinear interpolation, in row-major order."""
    if offset not in (0, 0.5) or parts < 1:
        raise ValueError("expected grid points or pixel centers")
    result = grid.astype(float)
    for axis in (0, 1):
        n = grid.shape[axis] - 1
        position = (np.arange(parts * n + int(offset == 0)) + offset) / parts
        index = np.minimum(np.floor(position).astype(int), n - 1)
        blend = (position - index).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        result = (1 - blend) * np.take(result, index, axis) + blend * np.take(
            result, index + 1, axis
        )
    return result


def patches(truth, missing):
    """Prepare all geometry first, without access to the CT data."""
    i, j = central_quad(missing)
    if min(i, j, truth.shape[0] - i - 2, truth.shape[1] - j - 2) < 4:
        raise ValueError("not enough observed context around the selected cell")
    damaged = truth.astype(np.float32, copy=True)
    damaged[missing] = -1
    center = truth[i : i + 2, j : j + 2].astype(float).mean(axis=(0, 1))
    x, y, z = np.rint(center).astype(int)
    origin = (x - 64, y - 64)
    line_yy, line_xx = np.mgrid[y - 64 : y + 64, x - 64 : x + 64]
    xy = np.stack((np.full_like(line_yy, z), line_yy, line_xx), axis=2)
    out = {}
    for method in METHODS:
        keep = True
        if method == "reference":
            mesh = truth.astype(float)
        else:
            pred, keep = predictions(method, damaged, missing)
            mesh = damaged.astype(float)
            mesh[missing] = pred.astype(np.float32)
        face = regular(mesh[i - 2 : i + 4, j - 2 : j + 4], 20)[..., ::-1]
        dense = regular(mesh[i - 4 : i + 6, j - 4 : j + 6], 4, 0)
        lines = xy_cut(dense, z, origin).round(3)
        out[method] = dict(
            face=face, slab=grid_points(mesh, (i, j)), lines=lines, kept=bool(keep)
        )
    return out, xy


def sheet(volume, info, panels, xy):
    """Measure first, then display all intensities on the native 0 to 255 scale."""
    from PIL import Image, ImageDraw, ImageFont

    def raster(values):
        if not np.isfinite(values).all():
            raise ValueError("invalid slice")
        im = Image.fromarray(np.rint(values).clip(0, 255).astype(np.uint8))
        return im.resize((384, 384), Image.Resampling.BILINEAR).convert("RGB")

    page = Image.new("RGB", (1616, 1060), "#f5f4ee")
    draw = ImageDraw.Draw(page)
    title = ImageFont.load_default(size=31)
    text = ImageFont.load_default(size=22)
    ink = "#142e34"
    heading = f"{info['dataset']}   /   crop {info['crop']}   /   {info['mask']}"
    draw.text((16, 12), heading, font=title, fill=ink)
    draw.text(
        (16, 57),
        "Surface at original intensity   |   Mean absolute error over 9 layers of the boxed cell, in gray levels",
        font=text,
        fill=ink,
    )
    z = int(xy[0, 0, 0])
    draw.text(
        (16, 534),
        f"Same XY slice at Z = {z} in all columns   |   Orange shows the intersection of each mesh with this plane",
        font=text,
        fill=ink,
    )
    reference = volume.sample(panels["reference"]["slab"])
    scan = raster(volume.sample(xy))
    scores = {}
    for idx, name in enumerate(METHODS):
        panel = panels[name]
        x = 16 + 400 * idx
        error = float(abs(volume.sample(panel["slab"]) - reference).mean())
        scores[name] = error
        label = LABELS[idx]
        if idx:
            label += f"   {error:.2f}"
        if not panel["kept"]:
            label += "   withheld"
        draw.text((x, 96), label, font=text, fill=ink)
        face = raster(volume.sample(panel["face"]))
        ImageDraw.Draw(face).rectangle((153, 153, 230, 230), outline="#ffaf47", width=2)
        page.paste(face, (x, 132))
        trace = scan.copy()
        pen = ImageDraw.Draw(trace)
        for edge in panel["lines"]:
            pen.line([tuple(pt) for pt in (edge + 0.5) * 3], fill="#ff821b", width=2)
        page.paste(trace, (x, 573))
    draw.text(
        (16, 976),
        "Artificial gaps in a traced surface. The original trace may contain errors. The images do not establish material continuity.",
        fill=ink,
        font=text,
    )
    draw.text(
        (16, 1012),
        "Modified from Angelotti et al., Vesuvius Challenge - CT Scans of Herculaneum Papyri   |   scrollprize.org/data   |   CC BY-NC 4.0",
        fill=ink,
        font=text,
    )
    return page, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=SERIES, default="p500-612")
    p.add_argument("--offline", action="store_true", help="require a populated cache")
    args = p.parse_args()
    tag = args.dataset
    out = HERE.parent / "runs" / ("comparison-" + tag)
    if out.exists():
        p.error("output directory already exists")
    key = json.loads((HERE / "volumes.json").read_text())[tag]
    trials = [(info, *patches(g, mask)) for info, g, mask in cases(tag, limit=5)]
    volume = Volume(tag, key, HERE.parent / "data" / "ct", args.offline)
    sites = [xy for info, panels, xy in trials]
    for info, panels, xy in trials:
        for m in panels.values():
            sites.extend([m["face"], m["slab"]])
    volume.prepare(sites)
    if any(p.with_suffix(".missing").exists() for p in volume.paths.values()):
        raise ValueError(f"{tag} has absent chunks. No comparison written.")
    out.mkdir(parents=True)
    for index, (info, panels, xy) in enumerate(trials):
        page, scores = sheet(volume, info, panels, xy)
        path = out / f"case-{index:02d}.png"
        with path.open("xb") as f:
            page.save(f, format="PNG")
        print(path.name, scores)


if __name__ == "__main__":
    main()

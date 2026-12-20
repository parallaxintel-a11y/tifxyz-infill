"""Read geometry and write a separate, explicitly marked review surface."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tifffile

from .core import Config, repair, valid_nodes


def _mask(path, shape):
    with tifffile.TiffFile(path) as tf:
        channel = tf.series[0]
        if channel.axes == "YX":
            a = channel.asarray()
        elif channel.axes == "YXS":
            a = channel.asarray()[..., 0]
        elif channel.axes == "SYX":
            a = channel.asarray()[0]
        else:
            raise ValueError(f"Unsupported mask axes {channel.axes}")
    rows, cols = shape
    ry, rx = a.shape[0] // rows, a.shape[1] // cols
    if ry < 1 or rx < 1 or a.shape != (ry * rows, rx * cols):
        raise ValueError("Require a mask at grid resolution or an integer multiple")
    return ~(a >= 255).reshape(rows, ry, cols, rx).all(axis=(1, 3))


def load_surface(folder):
    """Read points in xyz order without applying the mask to the coordinate bytes."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "tifxyz":
        raise ValueError("Expected a tifxyz surface")
    scale = np.asarray(meta.get("scale"), dtype=np.float64)
    if scale.shape != (2,) or not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Invalid or absent scale")
    coords = []
    for c in "xyz":
        a = tifffile.imread(folder / (c + ".tif"))
        if (
            a.ndim != 2
            or a.dtype.kind not in "uif"
            or (a.dtype.kind != "f" and a.dtype.itemsize > 4)
        ):
            raise ValueError("Expected one numeric image per coordinate")
        coords.append(a)
    if len({a.shape for a in coords}) != 1 or min(coords[0].shape) == 0:
        raise ValueError("Coordinate dimensions must match and be nonempty")
    dtype = np.float32 if all(a.dtype == np.float32 for a in coords) else np.float64
    points = np.stack(coords, axis=-1, dtype=dtype)
    mask = folder / "mask.tif"
    blocked = _mask(mask, points.shape[:2]) if mask.exists() else None
    return points, blocked, scale


def process(source, destination=None, config=Config()):
    """Never modify the original. Without a destination, compute statistics only."""
    source = Path(source).resolve(strict=True)
    if (source / "inferred.tif").exists():
        raise ValueError("Start from observed geometry, not an earlier proposal")
    if destination is not None:
        destination = Path(destination).absolute()
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        if source in destination.resolve().parents:
            raise ValueError("Choose an output outside the source directory")
    xyz, blocked, scale = load_surface(source)
    result = repair(xyz, config, blocked)
    valid = valid_nodes(result.xyz)
    if blocked is not None:
        valid &= ~blocked
    if not valid.any():
        raise ValueError("No observed vertices")
    report = {
        "algorithm": "local affine-residual covariance",
        "configuration": asdict(config),
        "shape": list(valid.shape),
        "vertices_proposed": int(result.inferred.sum()),
        "components_proposed": sum(c["status"] == "proposed" for c in result.records),
        "interior_components": len(result.records),
        "components": result.records,
    }
    if destination is None:
        return report

    return _write_grid(source, destination, result, valid, blocked, scale, report)


def _write_grid(source, destination, result, valid, blocked, scale, report):
    """Write one new marked grid. A preexisting directory is always refused."""
    bounds = [
        result.xyz[valid].min(axis=0).tolist(),
        result.xyz[valid].max(axis=0).tolist(),
    ]
    metadata = dict(
        format="tifxyz",
        scale=scale.tolist(),
        uuid=destination.stem,
        type="seg",
        bbox=bounds,
    )
    destination.mkdir(exist_ok=False)
    try:
        for i, k in enumerate("xyz"):
            a = np.ascontiguousarray(result.xyz[..., i])
            tifffile.imwrite(
                destination / (k + ".tif"), a, photometric="minisblack", metadata=None
            )
        if blocked is not None:
            shutil.copyfile(source / "mask.tif", destination / "mask.tif")
        tifffile.imwrite(
            destination / "inferred.tif",
            result.inferred.astype("u1") * 255,
            photometric="minisblack",
            metadata=None,
        )
        for name, data in [("meta.json", metadata), ("infill.json", report)]:
            (destination / name).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    except BaseException:
        # This directory was created by the current invocation only.
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return report

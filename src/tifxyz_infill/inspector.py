"""Inspect local geometry and retain explicitly selected components on a new grid."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from .core import NEIGHBORS, Repair, valid_nodes
from .io import _write_grid, load_surface

FORMAT = "tifxyz-selection-1"


@dataclass
class Run:
    original: np.ndarray
    proposed: np.ndarray
    blocked: np.ndarray | None
    scale: np.ndarray
    observed: np.ndarray
    labels: np.ndarray
    report: dict
    queue: list[dict]
    fingerprint: str


def _read_run(source, proposals):
    """Check the original, component labels and fixed proposals without refitting."""
    if (source / "inferred.tif").exists():
        raise ValueError("Expected an original observed surface")
    original, blocked, scale = load_surface(source)
    proposed, blocked2, scale2 = load_surface(proposals)
    if original.shape != proposed.shape or original.dtype != proposed.dtype:
        raise ValueError("Different grid dimensions or types")
    if not np.array_equal(scale, scale2) or not np.array_equal(blocked, blocked2):
        raise ValueError("Different surface scale or protected mask")
    info = (proposals / "infill.json").read_bytes()
    report = json.loads(info)
    inferred = tifffile.imread(proposals / "inferred.tif")
    rows, cols = shape = original.shape[:2]
    if inferred.shape != shape or report.get("shape") != list(shape):
        raise ValueError("Grid and mask dimensions disagree")
    if not np.isin(inferred, [0, 255]).all():
        raise ValueError("Invalid proposal mask")
    mask = inferred == 255
    good = valid_nodes(original)
    if blocked is not None:
        good &= ~blocked
        if (blocked & mask).any():
            raise ValueError("Protected vertex is marked as inferred")
    if (mask & good).any() or not valid_nodes(proposed[mask]).all():
        raise ValueError("Original and proposed geometry do not match")
    if not np.array_equal(original[~mask], proposed[~mask], equal_nan=True):
        raise ValueError("Proposals changed source coordinates outside the gaps")
    if "selection" in report or not report.get("configuration", {}).get("review"):
        raise ValueError("Start with a ranked run made with --review 5")
    labels, count = ndi.label(~good, NEIGHBORS)
    areas = ndi.find_objects(labels)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    used = np.bincount(labels[mask], minlength=count + 1)
    queue = [r for r in report["components"] if r["status"] == "proposed"]
    ids = [r["component"] for r in queue]
    if not ids:
        raise ValueError("No proposals to inspect")
    if (
        any(type(k) is not int for k in ids)
        or sorted(ids) != np.flatnonzero(used).tolist()
    ):
        raise ValueError("Proposal IDs disagree with the mask")
    queue.sort(key=lambda r: r["review_rank"])
    for rank, r in enumerate(queue, 1):
        k = r["component"]
        y, x = areas[k - 1]
        bounds = [y.start, x.start, y.stop, x.stop]
        if (
            not y.start
            or not x.start
            or y.stop == rows
            or x.stop == cols
            or r["box"] != bounds
            or r["nodes"] != sizes[k]
            or used[k] != sizes[k]
            or r["review_rank"] != rank
            or r.get("safe") is not True
        ):
            raise ValueError("Require complete, ranked interior components")
    if (
        mask.sum() != report["vertices_proposed"]
        or len(ids) != report["components_proposed"]
    ):
        raise ValueError("Inconsistent proposal counts")
    # Bind decisions to this exact pair, including the report and artist mask.
    h = hashlib.sha256(info)
    for a in (original, proposed, inferred, scale):
        h.update(np.ascontiguousarray(a).view(np.uint8))
    if blocked is not None:
        h.update((source / "mask.tif").read_bytes())
    labels[~mask] = 0
    return Run(
        original, proposed, blocked, scale, good, labels, report, queue, h.hexdigest()
    )


def _stretches(xyz, observed):
    """Flag unusually long grid edges between two observed vertices.

    Local positive lengths set the scale separately for rows and columns.
    This flag has no effect on proposals or on the sensitivity ranks.
    """
    index = np.arange(observed.size).reshape(observed.shape)
    flagged = []
    for axis in range(2):
        v = np.swapaxes(observed, 0, axis)
        ok = v[:-1] & v[1:]
        if ok.sum() < 6:
            continue
        a = np.swapaxes(xyz, 0, axis)
        delta = a[1:][ok].astype(float) - a[:-1][ok]
        lengths = np.linalg.norm(delta, axis=1)
        positive = lengths[lengths > 0]
        if positive.size < 6:
            continue
        ratios = lengths / np.median(positive)
        ids = np.swapaxes(index, 0, axis)
        starts, ends = ids[:-1][ok], ids[1:][ok]
        for j in np.flatnonzero(ratios > 3):
            flagged.append([int(starts[j]), int(ends[j]), float(ratios[j])])
    return sorted(flagged, key=lambda row: -row[2])


def _patch(run, r):
    """Expose only observed neighbors and this component, even for nested holes."""
    top, left, bottom, right = r["box"]
    d = 5
    y = max(top - d, 0)
    x = max(left - d, 0)
    region = np.s_[y : bottom + d, x : right + d]
    target = run.labels[region] == r["component"]
    visible = target | run.observed[region]
    # Preserve the three spatial coordinates for voxel lookup. Missing vertices
    # are null so the viewer never draws an edge across an unobserved gap.
    coords = run.proposed[region].reshape(-1, 3)
    return dict(
        id=r["component"],
        rank=r["review_rank"],
        box=r["box"],
        sensitivity=r["sensitivity"],
        edges=[r["edge_min"], r["edge_max"]],
        stretches=_stretches(run.original[region], run.observed[region]),
        target=np.flatnonzero(target).tolist(),
        origin=[y, x],
        shape=list(target.shape),
        xyz=[p.tolist() if ok else None for p, ok in zip(coords, visible.ravel())],
    )


def _page(run):
    payload = dict(
        format=FORMAT,
        fingerprint=run.fingerprint,
        patches=[_patch(run, r) for r in run.queue],
    )
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = (
        files("tifxyz_infill").joinpath("viewer.html").read_text(encoding="utf-8")
    )
    return template.replace("__INSPECTION_DATA__", data)


def _selection(choices, run):
    keys = {"format", "fingerprint", "keep", "exclude"}
    if (
        not isinstance(choices, dict)
        or set(choices) != keys
        or choices["format"] != FORMAT
        or choices["fingerprint"] != run.fingerprint
    ):
        raise ValueError("These decisions are for a different run")
    keep, exclude = choices["keep"], choices["exclude"]
    if not isinstance(keep, list) or not isinstance(exclude, list):
        raise ValueError("Expected lists of component numbers")
    all_ids = keep + exclude
    known = {r["component"] for r in run.queue}
    if any(type(k) is not int or k not in known for k in all_ids) or len(
        set(all_ids)
    ) != len(all_ids):
        raise ValueError("Invalid, repeated or conflicting component numbers")
    return set(keep), set(exclude)


def _export(run, choices, source, destination):
    keep, exclude = _selection(choices, run)
    inferred = np.isin(run.labels, list(keep)) if keep else np.zeros_like(run.observed)
    selected = run.original.copy()
    selected[inferred] = run.proposed[inferred]
    records = [dict(r) for r in run.report["components"]]
    for r in records:
        k = r["component"]
        if r["status"] == "proposed":
            r["decision"] = (
                "keep" if k in keep else "exclude" if k in exclude else "pending"
            )
            if k not in keep:
                r["status"] = "not exported"
    report = dict(
        run.report,
        components=records,
        components_proposed=len(keep),
        vertices_proposed=int(inferred.sum()),
        selection=choices,
    )
    result = Repair(selected, inferred, records)
    return _write_grid(
        source,
        destination,
        result,
        run.observed | inferred,
        run.blocked,
        run.scale,
        report,
    )


def inspect(source, proposals, output, decisions=None):
    """Build a local HTML viewer or apply a decision file to a new directory."""
    source = Path(source).resolve(strict=True)
    proposals = Path(proposals).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if {source, proposals}.intersection(output.resolve().parents):
        raise ValueError("Keep output separate from both inputs")
    run = _read_run(source, proposals)
    if decisions is None:
        if output.suffix.lower() != ".html":
            raise ValueError("Choose a new .html file for the local viewer")
        page = _page(run)
        with output.open("x", encoding="utf-8") as f:
            f.write(page)
        return {"proposals": len(run.queue), "viewer": str(output)}
    choices = json.loads(Path(decisions).read_text(encoding="utf-8"))
    report = _export(run, choices, source, output)
    return {
        "components_kept": report["components_proposed"],
        "vertices_kept": report["vertices_proposed"],
        "grid": str(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original observed tifxyz directory")
    parser.add_argument(
        "proposals", type=Path, help="tifxyz-infill output made with --review"
    )
    parser.add_argument(
        "output",
        type=Path,
        help="new viewer.html, or a new grid directory with --apply",
    )
    parser.add_argument(
        "--apply",
        type=Path,
        metavar="DECISIONS.json",
        help="retain only selected components",
    )
    args = parser.parse_args()
    try:
        summary = inspect(args.source, args.proposals, args.output, args.apply)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

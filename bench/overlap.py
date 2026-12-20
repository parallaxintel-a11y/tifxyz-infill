"""Compare fills with nearby, separately fitted surface grids from the same scroll."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare import interior, load_native, readmesh
from matching import Neighbors, deviations, select, take

from tifxyz_infill import Config, repair, valid_nodes
from tifxyz_infill.core import infer

HERE = Path(__file__).resolve().parent
PRIMARY = ("p500-original", "p500-275")


def reference_fill(xyz):
    expected = interior(xyz)[0] > 0
    out = xyz.copy(order="C")
    assert out.dtype == np.float32
    n = load_native()(out.ctypes.data, *out.shape[:2], 0.0, 2000)
    if n != int(expected.sum()) or not np.array_equal(xyz[~expected], out[~expected]):
        raise ValueError(
            f"VC changed observed samples or fill count ({n} vs {expected.sum()})"
        )
    if not valid_nodes(out[expected]).all():
        raise ValueError("invalid VC output")
    return out


def crops(xyz, sites):
    """Apply the VC routine on each eligible component with its full two-cell margin."""
    baseline = xyz.copy()
    for target, _ in sites.values():
        lo = target.min(axis=0)
        hi = target.max(axis=0)
        cut = tuple(slice(max(0, a - 2), b + 3) for a, b in zip(lo, hi))
        local = target - np.array([r.start for r in cut])
        piece = reference_fill(xyz[cut])
        values = take(piece, local)
        if not valid_nodes(values).all():
            raise ArithmeticError("missing target in the reference crop")
        baseline[tuple(target.T)] = values
    return baseline


def unfiltered(xyz, target):
    """Recompute the candidate before the safety check, for sensitivity analysis only."""
    collar = Config().collar
    lo = target.min(axis=0)
    hi = target.max(axis=0)
    cut = tuple(slice(max(0, a - collar), b + 1 + collar) for a, b in zip(lo, hi))
    local = target - np.array([r.start for r in cut])
    region = xyz[cut].astype(np.float64)
    region[~valid_nodes(region)] = -1.0
    flag = np.zeros(region.shape[:2], bool)
    flag[tuple(local.T)] = True
    values, _ = infer(region, flag, Config())
    return values.astype(xyz.dtype)


def compare(tag, refs, full=False):
    xyz = readmesh(tag)
    local_refs = [r for name, r in refs.items() if name != tag]
    sites, n_all, n_size = select(xyz, local_refs)
    panel = "primary" if tag in PRIMARY else "supplement"
    summary = dict(
        panel=panel,
        mesh=tag,
        holes=n_all,
        within_caps=n_size,
        matched=len(sites),
        proposed=0,
    )
    rows = []
    if not sites:
        return summary, rows
    # Neither method consumes coordinates or any registration from the reference grid.
    baseline = reference_fill(xyz) if full else crops(xyz, sites)
    result = repair(xyz)
    assert len(result.records) == n_all
    for k, (target, other) in sites.items():
        reference = refs[other.source]
        accepted = take(result.inferred, target)
        assert accepted.all() or not accepted.any()
        row = dict(
            panel=panel,
            mesh=tag,
            component=k,
            nodes=len(target),
            reference=other.source,
            ring_offset=round(other.offset, 6),
            ring_fraction=round(other.fraction, 6),
            proposed=int(accepted.all()),
        )
        summary["proposed"] += row["proposed"]
        raw = unfiltered(xyz, target)
        if row["proposed"] and not np.array_equal(raw, take(result.xyz, target)):
            raise ArithmeticError("pre-check and post-check values disagree")
        row["before_checks"] = round(
            float(deviations(raw, reference, other.ij)["patch3"]), 8
        )
        for name, surface in [("vc", baseline), ("local", result.xyz)]:
            if name == "local" and not row["proposed"]:
                continue
            scores = deviations(take(surface, target), reference, other.ij)
            row.update(
                {name + "_" + q: round(float(score), 8) for q, score in scores.items()}
            )
        rows.append(row)
    return summary, rows


def write_rows(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(f for row in rows for f in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run VC on all holes, including large ineligible components",
    )
    args = parser.parse_args()
    refs = {tag: Neighbors(tag, readmesh(tag)) for tag in PRIMARY}
    sources = list(PRIMARY)
    if args.extra:
        bundle = json.loads((HERE / "paired.json").read_text())
        sources.extend(e["id"] for e in bundle)
    overview, results = [], []
    for tag in sources:
        summary, rows = compare(tag, refs, args.full)
        print(tag, summary["holes"], summary["matched"], len(rows), flush=True)
        overview.append(summary)
        results.extend(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "overlap.csv", results)
    write_rows(args.output / "coverage.csv", overview)
    for label in ["primary", "supplement"]:
        rows = [r for r in results if r["panel"] == label and r["proposed"]]
        if not rows:
            continue
        print(label, len(rows), "gaps", sum(r["nodes"] for r in rows), "nodes")
        all_matched = [r for r in results if r["panel"] == label]
        print(
            "All matched gaps before checks, vc and local",
            np.mean(
                [[r["vc_patch3"], r["before_checks"]] for r in all_matched], axis=0
            ),
        )
        for metric in ("patch3", "patch5", "tangent"):
            values = np.array(
                [[r[v + "_" + metric] for v in ("vc", "local")] for r in rows]
            )
            print(
                metric,
                "vc, local",
                values.mean(axis=0),
                "lower local",
                int(sum(values[:, 1] < values[:, 0])),
            )


if __name__ == "__main__":
    main()

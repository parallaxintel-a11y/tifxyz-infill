"""Measure which proposals an inspector would see first, using no CT.

Scores are calculated only from the visible rim and proposal, with the
reference coordinates made available separately for evaluation.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare import bi, eval_geom, readmesh, samples
from scipy import ndimage as nd
from validate import cases

from tifxyz_infill import Config, repair
from tifxyz_infill.core import solve_stencil

HERE = Path(__file__).resolve().parent


def masks():
    y, x = np.indices((61, 61)) - 30
    return [
        ("s5", (abs(x) <= 2) & (abs(y) <= 2)),
        ("long", (abs(x) <= 18) & (abs(y - x * 0.24 - np.sin(x * 0.3) * 3) <= 2.2)),
        ("small_disc", x * x + y * y <= 49),
        (
            "oval",
            ((x * 0.96 + y * 0.28) / 15.0) ** 2 + ((y * 0.96 - x * 0.28) / 6.0) ** 2
            <= 1,
        ),
        ("s19", (abs(x) <= 9) & (abs(y) <= 9)),
        ("arc", (abs(x) <= 17) & (abs(y - 5 * np.cos(0.2 * x)) <= 7.1)),
        ("round", x * x + y * y <= 15**2),
        ("s33", (abs(x) <= 16) & (abs(y) <= 16)),
    ]


def additional(tag):
    patterns = masks()
    for i, _, _, truth in samples(readmesh(tag), 96, 30, 22231):
        for j in range(3):
            label, mask = patterns[(3 * i + j) % len(patterns)]
            yield dict(dataset=tag, crop=i, mask=label), truth, mask


def score(visible, mask):
    result = repair(visible, Config(review=True))
    basic = repair(visible)
    if not np.array_equal(result.xyz, basic.xyz) or not np.array_equal(
        result.inferred, basic.inferred
    ):
        raise ValueError("monitoring altered proposal")
    (record,) = result.records
    if record["status"] != "proposed":
        if result.inferred.any() or "review_rank" in record:
            raise ValueError("withheld patch in review queue")
        return None
    if (
        record["review_rank"] != 1
        or not np.array_equal(result.inferred, mask)
        or not np.array_equal(result.xyz[~mask], visible[~mask])
    ):
        raise ValueError("output changed observed geometry")
    coords = result.xyz[mask].astype(float)
    delta = coords - solve_stencil(visible.astype(float), mask, bi)
    return (
        dict(
            depth=float(nd.distance_transform_edt(mask).max()),
            stretch=max(record["edge_max"], 1 / record["edge_min"]),
            disagreement=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
            sensitivity=record["sensitivity"],
        ),
        coords,
    )


def run(info, truth, mask):
    observed = truth.astype(np.float32)
    observed[mask] = -1
    row = {k: info[k] for k in ("dataset", "crop", "mask")}
    row["area"] = int(mask.sum())
    predicted = score(observed, mask)
    if predicted is None:
        row["proposed"] = 0
        return row
    row["proposed"] = 1
    diagnostics, est = predicted
    actual = eval_geom(truth, est, mask)
    vals = dict(
        **diagnostics,
        p95=actual["p95"],
        normal95=actual["normal95"],
        mean=actual["mean"],
    )
    if not np.isfinite(list(vals.values())).all():
        raise ValueError("nonfinite measurement")
    row.update({k: format(float(v), ".9g") for k, v in vals.items()})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = json.loads((HERE / "datasets.json").read_text())
    columns = "group dataset crop mask area proposed depth stretch disagreement sensitivity p95 normal95 mean".split()
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for group, generator in [("secondary", additional), ("external", cases)]:
            for dataset in data:
                if dataset["group"] != group:
                    continue
                tag = dataset["id"]
                print("Review", group, tag, flush=True)
                for info, truth, mask in generator(tag):
                    writer.writerow(dict(group=group, **run(info, truth, mask)))
                handle.flush()


if __name__ == "__main__":
    main()

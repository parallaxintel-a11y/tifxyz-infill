"""Produce review tables and verify paired comparisons without including scan data."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
from compare import readmesh
from validate import TAGS

from tifxyz_infill import repair, valid_nodes


def pairs(path):
    paired = defaultdict(dict)
    with path.open(newline="") as stream:
        for x in csv.DictReader(stream):
            key = (x["dataset"], int(x["crop"]), x["family"], x["mask"])
            tag = x["method"]
            if tag in paired[key]:
                raise ValueError("duplicate method in a case")
            paired[key][tag] = x
    if not paired or any(set(g) != set(TAGS) for g in paired.values()):
        raise ValueError("incomplete comparison")
    return paired


def mean(group, tag, field):
    return round(fmean(float(y[tag][field]) for y in group), 6)


def geometry(group):
    out = {}
    for tag in TAGS:
        a = [g[tag] for g in group]
        out[tag] = dict(
            mean_per_gap=mean(group, tag, "mean"),
            median_gap=round(median(float(x["mean"]) for x in a), 6),
            mean_by_vertex=round(
                sum(int(x["n"]) * float(x["mean"]) for x in a)
                / sum(int(x["n"]) for x in a),
                6,
            ),
            mean_p95=mean(group, tag, "p95"),
            normal=mean(group, tag, "normal"),
            step_fraction=mean(group, tag, "relative"),
            center_reversals=sum(int(x["folds"]) for x in a),
            median_ms=round(median(float(x["ms"]) for x in a), 5),
            passed=sum(int(x["accepted"]) for x in a),
        )
    return out


def by_dataset(paired, field):
    return {
        k: dict(cases=len(g), **{t: mean(g, t, field) for t in TAGS})
        for k in sorted({key[0] for key in paired})
        for g in [[x for key, x in paired.items() if key[0] == k]]
    }


def natural():
    output = {}
    for label in ["p500-original", "p500-275"]:
        data = readmesh(label)
        ans = repair(data)
        assert not np.any(valid_nodes(data) & ans.inferred)
        assert np.array_equal(
            data[~ans.inferred], ans.xyz[~ans.inferred], equal_nan=True
        )
        output[label] = dict(
            components=len(ans.records),
            nodes=sum(x["nodes"] for x in ans.records),
            proposed=int(ans.inferred.sum()),
            status=dict(Counter(x["status"] for x in ans.records)),
        )
    return output


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("validation", type=Path)
    arg.add_argument("--ct", type=Path)
    arg.add_argument("--output", type=Path, required=True)
    a = arg.parse_args()
    p = pairs(a.validation)
    rows = list(p.values())
    for r in rows:
        if len({x["n"] for x in r.values()}) > 1:
            raise ValueError("unpaired mask")
    keep = [g for g in rows if int(g["adaptive"]["accepted"])]
    summary = dict(
        cases=len(p),
        crops=len(set(k[:2] for k in p)),
        vertices=sum(int(r["vc"]["n"]) for r in rows),
        all_proposals=geometry(rows),
        by_scroll=by_dataset(p, "mean"),
        by_mask_type={
            f: {
                tag: mean([g for k, g in p.items() if k[2] == f], tag, "mean")
                for tag in TAGS
            }
            for f in sorted({k[2] for k in p})
        },
        approved_by_geometry_check=dict(
            cases=len(keep),
            vertices=sum(int(g["adaptive"]["n"]) for g in keep),
            center_reversals=sum(int(g["adaptive"]["folds"]) for g in keep),
            mean_per_gap=mean(keep, "adaptive", "mean"),
        ),
        lower_error_than={
            tag: sum(float(g["adaptive"]["mean"]) < float(g[tag]["mean"]) for g in rows)
            for tag in TAGS
            if tag != "adaptive"
        },
        unmodified_areas=natural(),
    )
    a.output.mkdir(parents=True, exist_ok=True)
    if a.ct:
        d = pairs(a.ct)
        if not set(d).issubset(p):
            raise ValueError("unknown CT sample")
        available = [g for g in d.values() if int(g["vc"]["absent"]) == 0]
        summary["ct"] = dict(
            cases=len(d),
            sites=sum(int(g["vc"]["samples"]) for g in d.values()),
            zero_variance=sum(float(g["vc"]["reference_std"]) == 0 for g in d.values()),
            by_scroll=by_dataset(d, "mae"),
            mean_all={tag: mean(d.values(), tag, "mae") for tag in TAGS},
            complete_volumes_subset={
                "cases": len(available),
                **{tag: mean(available, tag, "mae") for tag in TAGS},
            },
            sources={
                tag: {
                    k: next(g["vc"][k] for i, g in d.items() if i[0] == tag)
                    for k in ("chunks", "absent", "digest")
                }
                for tag in sorted(set(i[0] for i in d))
            },
        )
        with (a.output / "ct.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dataset", "crop", "family", "mask", "reference_std", *TAGS])
            for key, r in d.items():
                w.writerow(
                    [
                        *key,
                        round(float(r["vc"]["reference_std"]), 6),
                        *[round(float(r[t]["mae"]), 6) for t in TAGS],
                    ]
                )
    (a.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    with (a.output / "errors.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "dataset",
                "crop",
                "family",
                "mask",
                "vertices",
                "gate",
                "reversals",
                *TAGS,
            ]
        )
        for key, r in p.items():
            x = r["adaptive"]
            w.writerow(
                [
                    *key,
                    x["n"],
                    x["accepted"],
                    x["folds"],
                    *[round(float(r[t]["mean"]), 6) for t in TAGS],
                ]
            )
    print("Paired masks:", len(p), "Proposed:", len(keep))


if __name__ == "__main__":
    main()

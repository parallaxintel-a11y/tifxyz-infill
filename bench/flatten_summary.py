"""Pair every flattening run with the earlier geometry benchmark, in fixed order."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = ("vc", "biharmonic", "adaptive")
FIELDS = ("mean_edge", "p95_edge", "near_uv", "hidden_uv")


def key(row):
    return tuple(row[k] for k in ("dataset", "crop", "family", "mask"))


def read(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def validate(baseline, results):
    expected = {key(r): r["gate"] for r in baseline}
    if not expected or len(expected) != len(baseline):
        raise ValueError("empty or repeated reference")
    if (
        len(results) != len(expected)
        or {key(r): r["gate"] for r in results} != expected
    ):
        raise ValueError("mismatched keys or decisions")
    for row in results:
        orphaned = int(row["orphaned"])
        if int(row["edges"]) < 1 or orphaned < 0 or row["gate"] not in {"0", "1"}:
            raise ValueError("invalid count or decision")
        for method in (*METHODS, "open"):
            for field in FIELDS:
                if method == "open" and field == "hidden_uv":
                    continue
                value = row[method + "_" + field]
                if orphaned and method == "open":
                    if value != "":
                        raise ValueError("expected empty control")
                elif not value or not math.isfinite(float(value)) or float(value) < 0:
                    raise ValueError("invalid metric")


def pair(baseline, filled, opened):
    index = {(key(r), r["method"]): r for r in filled}
    control = {key(r): r for r in opened}
    if len(filled) != len(index) or len(control) != len(opened):
        raise ValueError("repeated observation")
    if len(index) != len(baseline) * len(METHODS) or len(control) != len(baseline):
        raise ValueError("misaligned results")
    expected = {key(row) for row in baseline}
    if expected != control.keys() or set(index) != {
        (key_, method) for key_ in expected for method in METHODS
    }:
        raise ValueError("mismatched cases")
    for row in baseline:
        ref = key(row)
        lead = index[ref, "vc"]
        here = (lead["row"], lead["col"])
        if any(
            (r["row"], r["col"]) != here
            for r in [control[ref], *(index[ref, m] for m in METHODS[1:])]
        ):
            raise ValueError("mismatched crop locations")
        record = {k: row[k] for k in ("dataset", "crop", "family", "mask", "gate")}
        record["edges"] = index[ref, "vc"]["edges"]
        for method in METHODS:
            r = index[ref, method]
            if r["edges"] != record["edges"] or (
                method == "adaptive" and r["accepted"] != row["gate"]
            ):
                raise ValueError("unaligned edges or altered gating")
            for field in FIELDS:
                record[method + "_" + field] = r[field]
        r = control[ref]
        if (
            r["method"] != "open"
            or r["hidden_uv"] != ""
            or r["edges"] != ("" if int(r["orphaned"]) else record["edges"])
        ):
            raise ValueError("edge set changed")
        record["orphaned"] = r["orphaned"]
        for field in FIELDS[:-1]:
            record["open_" + field] = r[field]
        yield record


def summarize(items):
    def group(title, data, methods):
        if not data:
            return
        line = [title, len(data)]
        line.extend(
            round(mean(float(r[m + "_mean_edge"]) for r in data), 6) for m in methods
        )
        for m in methods:
            if m != "adaptive":
                line.append(
                    sum(
                        float(r["adaptive_mean_edge"]) < float(r[m + "_mean_edge"])
                        for r in data
                    )
                )
        print(*line)

    print(
        "Set, masks, mean edge error for VC, biharmonic and local covariance, wins over VC and biharmonic"
    )
    group("all", items, METHODS)
    group("proposed", [r for r in items if r["gate"] == "1"], METHODS)
    for attr in ("dataset", "family"):
        for tag in sorted({r[attr] for r in items}):
            group(tag, [r for r in items if r[attr] == tag], METHODS)
    subset = [r for r in items if r["open_mean_edge"]]
    print(
        "Reference edges and orphans across all masks",
        sum(int(r["edges"]) for r in items),
        sum(int(r["orphaned"]) for r in items),
    )
    print("Comparable open mesh, masks, open and local covariance, wins over open")
    group("paired", subset, ("open", "adaptive"))
    print("Mean over masks for VC, biharmonic and local covariance")
    for field in FIELDS[1:]:
        print(
            field,
            *(
                round(mean(float(r[m + "_" + field]) for r in items), 6)
                for m in METHODS
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filled", nargs="+", type=Path)
    parser.add_argument("--opened", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    results = HERE.parent / "results"
    baseline = read(results / "errors.csv")
    if not (args.filled or args.opened or args.save):
        data = read(results / "flatten.csv")
    elif args.filled and args.opened and args.save:
        data = list(
            pair(
                baseline,
                [r for p in args.filled for r in read(p)],
                read(args.opened),
            )
        )
    else:
        parser.error("use all three flags to create a paired table")
    validate(baseline, data)
    if args.save:
        with args.save.open("x", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    summarize(data)


if __name__ == "__main__":
    main()

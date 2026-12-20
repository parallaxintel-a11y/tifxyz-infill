"""Summarize the inspection order without pooling the new and old test panels."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

FIELDS = ("area", "depth", "stretch", "disagreement", "sensitivity")


def groupby(rows, keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def concordance(rows, ranking):
    agree = 0.0
    n = 0
    for xs in groupby(rows, ["dataset", "mask"]).values():
        for a, b in combinations(xs, 2):
            d = float(a["p95"]) - float(b["p95"])
            if d == 0:
                continue
            product = d * (float(a[ranking]) - float(b[ranking]))
            n += 1
            agree += 1 if product > 0 else 0.5 if product == 0 else 0
    return {"pairs": n, "agreement": round(agree / n, 6) if n else None}


def counts(rows):
    result = {"count": len(rows)}
    for field in ["p95", "normal95", "mean"]:
        values = [float(row[field]) for row in rows]
        result[field] = {
            "mean": round(mean(values), 6) if values else None,
            "maximum": round(max(values), 6) if values else None,
            "at_least_10": sum(value >= 10 for value in values),
        }
    return result


def split(rows, name, denominator):
    """Tie-breaking follows stable trial order within a mesh."""
    review = []
    rest = []
    worst = best = 0
    for group in groupby(rows, ["dataset"]).values():
        n = (len(group) + denominator - 1) // denominator
        s = sorted(group, key=lambda row: -float(row[name]))
        review.extend(s[:n])
        rest.extend(s[n:])
        # Count every possible tie-breaking outcome at the cutoff.
        threshold = float(s[n - 1][name])
        fixed = [r for r in s if float(r[name]) > threshold]
        tied = [r for r in s if float(r[name]) == threshold]
        available = n - len(fixed)
        fixed_hits = sum(float(r["p95"]) >= 10 for r in fixed)
        hits = sum(float(r["p95"]) >= 10 for r in tied)
        worst += fixed_hits + max(0, available - (len(tied) - hits))
        best += fixed_hits + min(available, hits)
    return {
        "inspect": counts(review),
        "remaining": counts(rest),
        "p95_hits_over_ties": [worst, best],
    }


def stats(records):
    rows = [x for x in records if int(x["proposed"])]
    methods = {}
    for key in (*FIELDS, "p95"):
        methods[key] = {
            "20%": split(rows, key, 5),
            "10%": split(rows, key, 10),
            **concordance(rows, key),
        }
    return {"trials": len(records), "proposed": counts(rows), "by_method": methods}


def summarize(rows):
    result = {}
    for (panel,), group in groupby(rows, ["group"]).items():
        result[panel] = stats(group)
        result[panel]["meshes"] = {
            name: stats(subset)
            for (name,), subset in groupby(group, ["dataset"]).items()
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "--json", action="store_true", help="Include all metrics and per-mesh details"
    )
    args = p.parse_args()
    with args.input.open(newline="") as f:
        result = summarize(list(csv.DictReader(f)))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    for group, r in result.items():
        proposed = r["proposed"]
        high = proposed["p95"]["at_least_10"]
        print(
            group,
            r["trials"],
            "trials,",
            proposed["count"],
            "proposals,",
            high,
            "large errors",
        )
        print(
            "  budget  method           review   hits   tie range    remaining avg p95"
        )
        for budget in ("20%", "10%"):
            for name, row in r["by_method"].items():
                entry = row[budget]
                inspected = entry["inspect"]
                hits = inspected["p95"]["at_least_10"]
                low, top = entry["p95_hits_over_ties"]
                remaining = entry["remaining"]["p95"]["mean"]
                label = "oracle" if name == "p95" else name
                print(
                    f"  {budget:>5}   {label:<16} {inspected['count']:5}   {hits:4}   {low:3}-{top:<3}      {remaining}"
                )


if __name__ == "__main__":
    main()

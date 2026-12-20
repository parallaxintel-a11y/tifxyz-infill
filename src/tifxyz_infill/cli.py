"""Propose geometry for small enclosed gaps in a tifxyz sheet for review."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .core import Config
from .io import process


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="observed tifxyz directory")
    p.add_argument(
        "output", type=Path, nargs="?", help="new directory (omit for a dry run)"
    )
    p.add_argument(
        "--max-nodes",
        type=int,
        default=Config.max_nodes,
        help="largest enclosed component by area",
    )
    p.add_argument(
        "--max-width",
        type=int,
        default=Config.max_width,
        help="longest allowed bounding-box dimension",
    )
    p.add_argument(
        "--review",
        type=int,
        default=0,
        metavar="N",
        help="Rank proposed fills by sensitivity and show the first N for inspection",
    )
    args = p.parse_args()
    if args.review < 0:
        p.error("review count must be nonnegative")
    try:
        cfg = Config(
            max_nodes=args.max_nodes, max_width=args.max_width, review=args.review > 0
        )
        report = process(args.source, args.output, cfg)
    except (OSError, ValueError, ArithmeticError) as problem:
        p.error(str(problem))
    result = {
        k: report[k]
        for k in [
            "shape",
            "vertices_proposed",
            "components_proposed",
            "interior_components",
        ]
    }
    result["outcomes"] = dict(Counter(r["status"] for r in report["components"]))
    result["output"] = str(args.output) if args.output else None
    if args.review:
        ranked = [r for r in report["components"] if "review_rank" in r]
        ranked.sort(key=lambda r: r["review_rank"])
        result["review_first"] = [
            {
                key: r[key]
                for key in ("review_rank", "component", "box", "nodes", "sensitivity")
            }
            for r in ranked[: args.review]
        ]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

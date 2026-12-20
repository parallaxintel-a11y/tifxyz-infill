"""Count long observed edges near candidate gaps on the existing overlap panel."""

import argparse
import csv
import tempfile
from pathlib import Path

from tifxyz_infill.core import Config
from tifxyz_infill.inspector import _patch, _read_run
from tifxyz_infill.io import process

ROOT = Path(__file__).resolve().parents[1]


def measure(source, proposal_dir):
    report = process(source, proposal_dir, Config(review=True))
    if not report["components_proposed"]:
        return dict(
            proposals=0,
            flagged_patches=0,
            flagged_edges_in_patches=0,
            distinct_edges_on_grid=0,
            maximum_flagged_ratio="",
        )
    run = _read_run(source, proposal_dir)
    marked = set()
    flags = 0
    nearby = 0
    worst = 0.0
    for r in run.queue:
        patch = _patch(run, r)
        if not patch["stretches"]:
            continue
        flags += 1
        y, x = patch["origin"]
        w = patch["shape"][1]
        for a, b, ratio in patch["stretches"]:
            endpoints = tuple((y + j // w, x + j % w) for j in (a, b))
            marked.add(endpoints)
            worst = max(worst, ratio)
            nearby += 1
    return dict(
        proposals=len(run.queue),
        flagged_patches=flags,
        flagged_edges_in_patches=nearby,
        distinct_edges_on_grid=len(marked),
        maximum_flagged_ratio=f"{worst:.2f}" if flags else "",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    with (ROOT / "results/coverage.csv").open(encoding="utf-8") as fp:
        panels = list(csv.DictReader(fp))
    with args.output.open("x", encoding="utf-8", newline="") as fp:
        for i, case in enumerate(panels):
            mesh = case["mesh"]
            source = args.data / (mesh + ".tifxyz")
            with tempfile.TemporaryDirectory() as tmp:
                row = dict(
                    panel=case["panel"],
                    mesh=mesh,
                    **measure(source, Path(tmp) / "proposals.tifxyz"),
                )
            if not i:
                writer = csv.DictWriter(fp, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            fp.flush()


if __name__ == "__main__":
    main()

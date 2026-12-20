"""Retrieve only the named geometric grids from the public open-data bucket."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "names",
        nargs="+",
        help="dataset IDs from datasets.json, or overlap-extra for the 24 additional grids",
    )
    p.add_argument("--output", type=Path, default=HERE.parent / "data")
    cfg = p.parse_args()
    datasets = json.loads((HERE / "datasets.json").read_text())
    table = {x["id"]: x for x in datasets}
    queue = []
    for name in cfg.names:
        if name == "overlap-extra":
            extra = json.loads((HERE / "paired.json").read_text())
            queue.extend(extra)
        elif name in table:
            queue.append(table[name])
        else:
            p.error(f"unknown collection {name!r}")
    for entry in queue:
        name = entry["id"]
        if not re.fullmatch("[A-Za-z0-9_-]+", name) or not re.fullmatch(
            r"PHerc[A-Za-z0-9.-]+/segments/[A-Za-z0-9._-]+/mesh/(?:[A-Za-z0-9_.-]+\.tifxyz|intermediate/tifxyz_original)/",
            entry["key"],
        ):
            raise ValueError("unrecognized mesh key")
        folder = cfg.output / (name + ".tifxyz")
        folder.mkdir(parents=True, exist_ok=True)
        print(name, entry["key"], flush=True)
        for f in ("meta.json", "x.tif", "y.tif", "z.tif"):
            target = folder / f
            size = entry["sizes"][f]
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=folder) as td:
                    temp = Path(td) / f
                    with (
                        urllib.request.urlopen(
                            BASE + entry["key"] + f, timeout=80
                        ) as response,
                        temp.open("wb") as out,
                    ):
                        shutil.copyfileobj(response, out)
                    if temp.stat().st_size != size:
                        raise RuntimeError("truncated object " + str(temp))
                    temp.rename(target)
            if target.stat().st_size != size:
                raise RuntimeError("unexpected data size for " + str(target))
            with target.open("rb") as h:
                check = hashlib.sha256()
                for block in iter(lambda: h.read(1 << 20), b""):
                    check.update(block)
                hexd = check.hexdigest()
                if entry.get("sha256", {}).get(f, hexd) != hexd:
                    raise RuntimeError("data changed since benchmark")
                print(hexd, " ", target.name, flush=True)


if __name__ == "__main__":
    main()

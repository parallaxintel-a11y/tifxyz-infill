"""Create a synthetic bent sheet, a ranked proposal folder and a local viewer."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from tifxyz_infill import Config
from tifxyz_infill.inspector import inspect
from tifxyz_infill.io import process


def demo(root):
    root.mkdir(exist_ok=False)
    source = root / "original.tifxyz"
    proposals = root / "proposals.tifxyz"
    source.mkdir()
    r, c = np.indices((112, 138), dtype=np.float64)
    t = (c - 65) / 26 + 0.14 * np.sin(r / 12)
    rho = 80 + 4 * np.sin((c + r) / 8)
    xyz = np.stack([500 + rho * np.sin(t), 200 + r * 3, 410 + rho * np.cos(t)], axis=-1)
    # Four gaps, one adjacent to a deliberately displaced observed node.
    for y, x, h, w in [(27, 32, 7, 10), (27, 92, 3, 4), (71, 30, 2, 2), (78, 95, 5, 3)]:
        gap = ((r - y) / h) ** 2 + ((c - x + 0.22 * (r - y)) / w) ** 2 <= 1.0
        xyz[gap] = -1
    xyz[27, 45, 2] += 18
    for j, axis in enumerate("xyz"):
        tifffile.imwrite(
            source / (axis + ".tif"),
            xyz[..., j].astype(np.float32),
            photometric="minisblack",
            metadata=None,
        )
    meta = dict(format="tifxyz", scale=[1 / 3, 1 / 3], type="seg", uuid="synthetic")
    (source / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    process(source, proposals, Config(review=True))
    page = root / "synthetic.html"
    inspect(source, proposals, page)
    label = (
        page.read_text(encoding="utf-8")
        .replace("<h1>Surface review</h1>", "<h1>Synthetic sheet demo</h1>")
        .replace(
            "Check the original CT before keeping a fill. This view shows geometry only. A gap may be a tear or a different sheet.",
            "Practice on an artificial sheet. One observed vertex was displaced on purpose. On real scrolls, check the CT before keeping any fill.",
        )
        .replace("CT location · voxels", "Synthetic location · voxels")
    )
    page.write_text(label, encoding="utf-8")
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new demo directory")
    print(demo(parser.parse_args().folder))

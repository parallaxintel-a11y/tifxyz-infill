# Tifxyz Infill

Estimate small holes in the 3D surface of a rolled papyrus before flattening it. The program learns how the **observed sheet bends around each gap**, proposes coordinates on a separate grid and marks every estimate for review. It runs on a CPU, needs no trained model and leaves the source directory untouched.

A hole can be a real tear or an unobserved fold. Use the proposals for inspection and flattening. Always check the CT before interpreting material, connectivity or writing across a gap.

## What changed in the test

On five scrolls held out from development, the mean distance to hidden vertices fell from **4.50 to 1.16 voxels per gap** compared with the geometry-only [Volume Cartographer exporter](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/core/src/InpaintSurface.cpp). The new method had lower error on 273 of 278 paired masks, including all 139 geometric masks and 134 of 139 shapes transferred from real holes. Each test hid coordinates before fitting. The comparison includes the ten proposals that the geometric checks withheld.

![Per-scroll error in voxels for three methods over 278 paired trials](results/compare.svg)

| Method | Mean 3D distance | Mean absolute normal error | Median time per mask |
|---|---:|---:|---:|
| Harmonic | 4.714 | 3.944 | 0.93 ms |
| VC exporter with Ceres | 4.500 | 3.967 | 19.26 ms |
| Same window model with isotropic residuals | 2.741 | 2.192 | 3.11 ms |
| Biharmonic | 1.872 | 1.477 | 0.99 ms |
| **Local covariance** | **1.164** | **0.838** | **4.77 ms** |

Errors are in each scan's native voxels. The 278 masks come from 139 nonoverlapping crops. Their 29,624 removed grid points include repeat locations between the two masks on each crop. Weighting every prediction equally gives **2.355** voxels for local covariance and **7.029** for the VC exporter. Timings are illustrative measurements on one Linux CPU. The upstream baseline is the exporter routine used by flattening tools. Interactive GrowPatch uses a separate procedure.

**Does that affect the resampled CT?** On 36 central cells from four volumes with complete chunk coverage, the mean absolute difference from the original surface's CT samples fell from **20.20 to 8.17** on an 8-bit scale. In the full 46-cell check the values were 15.93 and 6.42. The other ten cells came from PHerc. 1667, where eight of twelve requested chunks were absent and eight reference slabs were constant. That volume needs a registration check. The [protocol](docs/benchmark.md) includes both results and exceptions.

**What moves after flattening?** Even points left untouched in 3D can move in the flat map. On the 278 masks above, mean change in the lengths of nearby edges between observed points fell from 0.0723 to 0.0365 native voxel units. Local covariance gave smaller changes than the VC exporter in **266 of 278** comparisons. The [flattening experiment](docs/flatten.md) also covers a biharmonic fill, leaving holes open and cases where the checks missed large displacements.

**What about existing holes?** Two overlapping surface grids give a small check on PHerc. 500 P2. Ten of 149 gaps met the coverage and alignment requirements. The tool withheld one and agreed more closely with the other trace than VC did on eight of the nine proposals. On two additional grids it was closer on just eight of 17. [The overlap study](docs/overlap.md) includes the failed case and reports results before the geometry checks. Both traces can share errors.

## Try the reviewer without a scan

After installing the package with `python -m pip install -e .`, run `python examples/review_demo.py example-review` and open `example-review/synthetic.html`. Rotate the sheet, switch off the proposal and follow the pink edges to an intentionally displaced sample. Save a JSON selection to practice [exporting just the chosen fills](docs/inspector.md). No server or web connection is needed to use the viewer.

## Try it on a public surface

Python 3.10 or newer is required. From this repository in a virtual environment, run the following commands. The download is about 2 MB and contains only the selected surface grid and its metadata.

```sh
python -m pip install -e .
python bench/fetch.py p500-original
tifxyz-infill data/p500-original.tifxyz
tifxyz-infill data/p500-original.tifxyz p500-review.tifxyz
```

The first call reports counts. The second writes a new geometry directory with a fresh bounding box, the source scale and these review files.

| File | Meaning |
|---|---|
| `x.tif`, `y.tif`, `z.tif` | Coordinates, including the proposed vertices for this export |
| `inferred.tif` | 255 where the tool inferred a vertex and 0 elsewhere |
| `infill.json` | One record per enclosed component, including reasons for withholding and local checks |
| `mask.tif` | Original artist mask, if supplied, preserved byte for byte |

On the unmodified PHerc. 500P2 example the tool proposed 4,994 vertices across 93 of 99 enclosed components. Three exceeded the size limits and three failed the geometry checks. A second original segment (`p500-275`) produced 3,585 proposed vertices across 47 of 50 components. Both runs preserved all observed coordinates. The true positions inside these real gaps are unknown.

The tool protects exterior padding, including diagonal contact, and any component touching the artist mask. The default caps are 1,200 vertices and a 72-cell maximum side. For a tighter review set, use `--max-nodes 200 --max-width 24`. Other source-specific channels and metadata remain in the original folder. This is a geometry export. Preserve the original files and the separate proposal mask.

## Which fills should I check first?

```sh
tifxyz-infill data/p500-original.tifxyz --review 5
```

This dry run prints the five proposals most sensitive to missing support. Start with the first box and compare it with the CT. Box coordinates are zero-based grid rows and columns, with exclusive ends. Add a new output directory before `--review` to save all ranks in `infill.json`.

In 600 additional masked trials, the geometry checks let 573 proposals through. Reviewing the first fifth on each mesh would put **80 of the 102 large errors** in front of an inspector in 117 checks. Reviewing the largest holes first found 66. The new order still missed 22 large errors. See the [definition, per-mesh results and reproduction](docs/review.md).

## Choose which gaps to keep

```sh
tifxyz-infill data/p500-original.tifxyz ranked.tifxyz --review 5
tifxyz-review data/p500-original.tifxyz ranked.tifxyz local-review.html
```

Open the page on your computer. Choose **Inspect endpoints** to look up unusually long observed edges in the CT, mark individual gaps and save the decisions. Then substitute your downloaded JSON file for `selection.json` below. The new directory contains only the original grid plus the selected proposals. It retains the separate mask of inferred points.

```sh
tifxyz-review data/p500-original.tifxyz ranked.tifxyz selected.tifxyz --apply selection.json
```

The generated HTML contains local coordinates. Keep it with the source data. [Review guidance and results on 26 grids](docs/inspector.md) explain the edge flags and the limits of this geometry view.

## Python

```python
from tifxyz_infill import repair
from tifxyz_infill.io import load_surface

xyz, protected, scale = load_surface("data/p500-original.tifxyz")
result = repair(xyz, blocked=protected)
assert (result.xyz[result.inferred, 2] > 0).all()
print(result.inferred.sum())
```

The array is rectangular, with the last axis ordered X, Y, Z. The solver uses only the original visible vertices for every component. A second run on its own output is deliberately refused to keep inferred vertices out of the observation set.

## Evidence and use

- [Existing gaps](docs/overlap.md), [all 27 matches](results/overlap.csv) and [coverage on 26 grids](results/coverage.csv)
- [Flattening experiment](docs/flatten.md) and [paired measurements](results/flatten.csv)
- [Inspection order](docs/review.md) and [all 878 sensitivity trials](results/review.csv)
- [Algorithm and checks](docs/method.md)
- [Benchmark, dependencies, limitations and data citation](docs/benchmark.md)
- [All 278 geometry trials](results/errors.csv), [46 CT trials](results/ct.csv) and [numerical summary](results/summary.json)
- [Vesuvius Challenge open problems](https://scrollprize.org/2026_open_problems#meshes-adding-connectivity)

This independent research contribution was developed, tested and documented with OpenAI Codex acting as an AI coding agent. The repository contains original MIT-licensed software and numerical results. The external data are credited in the benchmark notes and remain under their source licenses. No coordinate grids, CT chunks or ink imagery are redistributed.

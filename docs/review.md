# Which proposed holes warrant attention first?

An inspector may have time to check only part of a surface before flattening. The largest holes are easy to find. Smaller gaps in a region that bends unpredictably can also hide big errors. This option ranks existing proposals using only their visible surroundings. It is disabled by default.

## Use

```sh
tifxyz-infill data/p500-original.tifxyz --review 5
```

Without an output directory, the command prints counts and the first five boxes for inspection. With one, it also stores the full ranking in `infill.json`. The option changes the review order only. Existing geometry checks still withhold proposals. A low rank gives no assurance of physical continuity. Inspect the scan before using inferred positions to interpret a sheet.

- `review_rank` starts at 1 for the most sensitive proposal. Exact ties retain the connected-component order. Only proposed components receive ranks.
- `box` is `[row_start, col_start, row_stop, col_stop]` in mesh indices, with the last two indices excluded. Use the component label and `inferred.tif` to distinguish nearby patches.
- `sensitivity` orders the queue within one mesh. It has no probabilistic interpretation or universal threshold.
- The Python equivalent is `repair(xyz, Config(review=True), blocked)`. The returned records stay in their original order. Sort the ones with a rank by `review_rank` to make the queue.

## How it works

The [infill method](method.md) solves a linear system with a shared matrix `H` for the three coordinates. A large patch surrounded by points that provide little constraint has directions in which it can move easily. We probe one of those directions by applying more weight to vertices deep inside the gap.

1. At each unknown vertex measure Euclidean distance in grid cells to the nearest vertex outside the component. Square the distances and normalize this vector to unit Euclidean norm to get `w`.
2. Solve `H z = w` using the same sparse factorization that supplies the XYZ solution. Treat the square root of the Euclidean norm of `z` as the response. It measures compliance to this one load. It can miss other directions.
3. Estimate a local bending scale from the clipped, affine-removed donor windows. For span `s`, scatter matrix `S` before trace normalization, and `m` donors, the scale is `s × sqrt(trace(S) / (m × (s² − 3)))`.
4. Multiply the response and bending scale. Rank proposals from high to low.

Development on PHerc. 9B compared this measure with additional solves after hiding more of the rim, changes of the model and simpler measures of size and curvature. A single extra right-hand side gave a useful ranking and can reuse the factors even on partially supported holes. The score, evaluation budgets and large-error cutoff were fixed before measuring the following four meshes.

## Additional panel

We used four additional released meshes of three scrolls represented in the original study. All four are new to this study. Neighboring wraps and overlapping traces may share geometry. As in the [initial benchmark](benchmark.md), the target is agreement with a released trace. Real gaps have no corresponding ground truth here.

The sampling seed was 22231. Each surface contributed up to 96 nonoverlapping 61 × 61 crops. Each crop received three masks in order, cycling through eight shapes from a 5 × 5 square to a 33 × 33 square, including thin curved gaps. The 600 masks come from 200 crops. Only 573 passed the existing proposal checks. The other 27 had no review rank. In all 600 cases the two settings produced identical float32 output and proposal masks on the test system.

For every proposal, **p95** is the 95th percentile of Euclidean error among hidden vertices. A **large error** means p95 of at least 10 native voxels, about half a typical grid step. This threshold measures geometric disagreement. It has no validated interpretation as a sheet switch.

The inspection budget is one fifth of the proposed fills on each mesh, rounded up. In a simulated review, a hit means that the queue presents a high-error patch within budget. It makes no assumption about whether an inspector would recognize or fix the error. Sorting and diagnostics never use withheld positions. The oracle row alone ranks actual p95 as a reference ceiling.

| Order | Large errors in first 117 | Large errors missed | Mean p95 of the remaining 456 |
|---|---:|---:|---:|
| Largest area | 66 | 36 | 3.552 |
| Greatest depth | 66 | 36 | 3.552 |
| Largest edge stretch or contraction | 57 | 45 | 3.884 |
| RMS disagreement with biharmonic fill | 65 | 37 | 3.280 |
| **Sensitivity** | **80** | **22** | **2.785** |
| Oracle using withheld positions | 96 | 6 | 2.380 |

Ties are resolved in trial order. Even resolving all cutoff ties in favor of the area ranking would give it at most 72 hits. With a smaller budget of one tenth, sensitivity puts 46 large errors in the first 60 checks. Area puts 38 there, with an upper bound of 42 over ties.

| Surface | Trials | Proposed | Reviewed | Large errors | Found by area | Found by sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| PHerc. 139, wrap 28 | 45 | 45 | 9 | 10 | 9 | 9 |
| PHerc. 139, wrap 30 | 51 | 51 | 11 | 13 | 11 | 11 |
| PHerc. 1667, wrap 40 | 288 | 266 | 54 | 57 | 30 | 42 |
| PHerc. 841, 20260221022814 | 216 | 211 | 43 | 22 | 16 | 18 |

Twelve of the fourteen extra hits came from PHerc. 1667. On both PHerc. 139 meshes, area found as many large errors and had a slightly lower mean p95 in the remaining proposals. The worst p95 outside the sensitivity queue was 25.93 voxels. The mean absolute-normal p95 among remaining proposals was 2.61 voxels for sensitivity and 3.29 for area.

Within a mesh, for two crops with the same mask, sensitivity ranked the one with higher p95 first in 78.6% of 7,222 comparable pairs, counting ties in scores as half. A size measure ties on every such pair. Pairs reuse the same observations, and three masks can share one crop. All comparisons here are descriptive.

## Original panel rechecked separately

On the original 278 masks, 268 proposals passed. Checking 56 patches in sensitivity order included all 12 large errors. Ordering by area included 9. The mean p95 of the remaining proposals was 0.97 voxels for sensitivity and 1.33 for area. This panel was already used in the original study. It is reported separately to keep that reuse visible.

## Reproduction

After installing the package as in the [README](../README.md), the numerical summary requires only the checked-in CSV.

```sh
python bench/review_metrics.py results/review.csv
python bench/review_metrics.py results/review.csv --json
```

To regenerate the trials, use the following commands. No CT chunks or native comparison build are needed. The first fetch includes the four additional surfaces. The second supplies the initial test surfaces and transferred mask shapes. The source keys, exact byte counts and SHA-256 digests are in [datasets.json](../bench/datasets.json). See [data credit and licensing](benchmark.md#data-and-credit).

```sh
python bench/fetch.py p139-w28 p139-w30 p1667-w40 p841-15
python bench/fetch.py p1667-w41 p139-w29 p841-14 p306-w74 p500-612 p500-275
mkdir -p runs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/review.py --output runs/review.csv
python bench/review_metrics.py runs/review.csv
```

In the CSV, `secondary` denotes the additional panel and `external` the original one. Rows for withheld patches have blank diagnostic and error columns. Output paths for the trial script must be new. Small numerical differences between sparse solvers and platforms are possible.

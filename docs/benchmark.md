# Paired benchmark and reproduction

## Question

How closely can a geometry-only tool recover withheld coordinates on released meshes? These are reconstruction tests against published traces. They do not establish papyrus continuity, text recovery or the correct shape of an actual tear.

The development set used PHerc. 9B only. A pilot compared window sizes and covariance regularization on 60 masked examples. The released implementation uses 6 by 6 windows with shrinkage 0.00001 as a compromise between error, memory and time. The estimator, geometric checks and sampling procedure were fixed before measuring reconstruction error on the five other scrolls. The CT comparison was a subsequent diagnostic.

## Sampling

The [dataset manifest](../bench/datasets.json) lists exact S3 keys, byte sizes and SHA-256 checks. The benchmark selects up to 44 fully observed 45 × 45 crops per evaluation mesh. A seeded generator (8731) chooses a center uniformly from the remaining eligible centers, then excludes all overlapping crops. Selection ends when the cap is met or the remaining set is empty. Small eligible regions explain the low count on PHerc. 500P2.

Each crop is used twice. One mask cycles through a 5 × 5 square, radius-7 disc, narrow wave-shaped crack, oblique ellipse and 19 × 19 square. The second cycles through eligible **shapes** of real enclosed holes in `p500-275`. The inclusion rule is 12–350 vertices with a maximum side of 21 cells. Only the binary shape is transferred. The paired trials within a crop are correlated.

| Evaluation grid | Scan in µm | Crops | Mean error of adaptive method | VC exporter |
|---|---:|---:|---:|---:|
| PHerc. 139 w029 | 9.362 | 31 | 0.988 | 2.256 |
| PHerc. 1667 w041 | 2.399 | 44 | 0.909 | 5.109 |
| PHerc. 306B w074 | 8.640 | 17 | 3.722 | 7.741 |
| PHerc. 500P2 00612 | 4.317 | 3 | 0.300 | 2.984 |
| PHerc. 841 20260220214732 | 2.403 | 44 | 0.616 | 4.324 |

## Comparison

Before every method call, all hidden XYZ triples are replaced with the same negative sentinel. Error is measured afterwards using float32 predictions and the original trace. The primary endpoint is the unweighted mean over gaps of mean vertex distance in native voxels. The summary also reports vertex-weighted distance, the mean within-gap 95th percentile, distance along a unit reference normal formed by centered differences, and distance relative to local spacing. The reference normal is used for evaluation only.

- `vc` calls the unchanged C++ routine `vc::core::util::inpaintSurfaceHoles` from [Villa at 728f25b](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db). It uses the default inferred grid step and up to 2,000 iterations, including the harmonic initialization added in November. This is the export path. The [interactive tracer](https://github.com/ScrollPrize/villa/pull/2790) is a different system.
- `harmonic` uses the 4-neighbor Laplacian with fixed surrounding vertices.
- `biharmonic` uses the convolution of that Laplacian with itself and two known boundary rings.
- `isotropic` uses the same implementation as the proposed method, replacing the fitted covariance with identity.
- `adaptive` is the default implementation. The primary accuracy summary includes every proposal. When a geometry check withholds a patch, the measurement harness reruns the identical local estimator to record the raw error. The CLI never writes a withheld estimate into the review surface.

The geometric masks averaged **1.595 vs 5.658** voxels for adaptive and VC. The transferred masks averaged **0.734 vs 3.343**. The adaptive method had lower error than biharmonic on 265 of 278 trials. On PHerc. 306B the advantage over biharmonic was smaller, and two difficult crops account for the 47 reversed center normals of the raw adaptive estimates. All 47 fell inside withheld patches. There were no such reversals in the 268 proposals retained for review. A zero count cannot establish global topology.

Five masks had lower error with the VC exporter. Among these, PHerc. 1667 crop 32, mask real-22, passed the checks despite a mean error of 6.76 voxels compared with 3.46 for VC. Inspect every proposed region. See [row-level errors](../results/errors.csv), including the `gate` flag (1 for retained) and the number of reversed local normals.

## Independent CT sampling check

The first five paired crops on each scroll, or all available crops if fewer, were used. For each mask, take the completely hidden quad nearest the mask centroid. Place a 20 × 20 grid on the bilinear patch and compute local normals from the two bilinear derivatives. Sample the registered level-0 CT at offsets −4 through +4 voxels along that normal with trilinear interpolation. Repeat with the original hidden quad. Score the absolute differences between the two 9 × 20 × 20 arrays of raw 8-bit intensities. No CT values enter the geometric solve. This is a small rendering check on one central cell per mask.

| Subset | Cases | Adaptive MAE | Biharmonic MAE | VC MAE |
|---|---:|---:|---:|---:|
| All sampled masks | 46 | 6.42 | 9.08 | 15.93 |
| Four volumes with all requested objects present | 36 | 8.17 | 11.48 | 20.20 |

The second row is a sensitivity check after observing missing data. PHerc. 1667 returned S3 NoSuchKey for 8 of 12 required objects. The Zarr metadata specifies fill value zero. Eight of its ten reference slabs had zero variance. The low errors for this volume should not be used as evidence of texture recovery. The cause of the poor signal is unresolved. Even among complete volumes, results vary. On PHerc. 306B, biharmonic had lower sample error than adaptive (8.81 vs 9.33). [CT results by mask](../results/ct.csv) include reference standard deviations.

## Reproduction

Run the commands in a new environment from the repository root. The core tool requires the three packages in `pyproject.toml`. The benchmark additionally uses a Linux C++17 toolchain, curl, sha256sum, Ceres and OpenCV headers. On Debian the relevant development packages are `g++`, `libceres-dev`, `libopencv-core-dev` and `libopencv-imgproc-dev`. The reference helper downloads two pinned original files from the [MIT-licensed upstream](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/LICENSE), verifies both checksums and builds a local shared library. The public repository excludes those files.

```sh
python -m pip install -e .
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python bench/fetch.py p9b-small p500-original p500-275 p139-w29 p1667-w41 p841-14 p306-w74 p500-612
bash bench/reference.sh
mkdir -p runs
python bench/validate.py --output runs/geometry.csv
python bench/ct_check.py --output runs/ct.csv
python bench/summarize.py runs/geometry.csv --ct runs/ct.csv --output runs/review
python bench/chart.py runs/review
```

The geometry run can be used on its own. Omit `--ct runs/ct.csv` from the summary command. Output CSV paths in the measurement scripts must be new. The CT test reads only required chunks from the public open-data bucket. After the cache is populated, use `--offline` to repeat it locally. The numerical tables use six decimal places. Small differences in Ceres, sparse solvers, libraries and processors can affect the results.

The recorded run used Linux x86-64, AMD EPYC 9V74, GCC 14, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and tifffile 2026.12.12. Timings are wall-clock elapsed for one call per method and gap, including input handling in the adapters, excluding file I/O and metric calculation. Each method is warmed up. The order rotates between trials. Measurement ran on a pinned logical CPU with BLAS and OpenMP thread counts set to one. No speed guarantee is implied.

## Data and credit

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

Thanks to the organizers and tracing teams for the open research meshes and scans. See the [official data documentation](https://scrollprize.org/data), [open bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [volume keys](../bench/volumes.json). The public data are generally CC BY-NC 4.0 unless otherwise specified. This repository's MIT license covers the original software. The research scripts generate masked trials and aggregate measurements locally.

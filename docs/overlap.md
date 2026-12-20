# Comparing real gaps with another surface trace

An estimate can look smooth and still land off the sheet. This check asks how close a proposed point lies to a second trace that covers the location. The gaps already existed in the grids. No vertices were deleted for this experiment.

**Two limitations matter.** Both traces come from PHerc. 500 P2 and may share upstream data or mistakes. A match measures geometric agreement. Physical continuity, the existence of papyrus at a gap and any writing there remain unverified. A trace on an adjacent sheet can also pass a proximity check.

## How much of the data supports this check?

| Target grids | Enclosed gaps | Within size limits | Matched | Proposed | Proposed vertices |
|---|---:|---:|---:|---:|---:|
| 612 and 275, each compared to the other | 149 | 146 | 10 | 9 | 157 |
| 24 additional source grids | 1,256 | 1,256 | 17 | 17 | 73 |

The two main grids are the intermediate `tifxyz_original` versions. A first look at their observed collars showed overlap before any distance to a filled point was computed. For the second panel, 23 identifiers include `inp_hr` and one is marked `front`. Earlier processing can affect their holes. Each was tested against both original traces. Only two of the 24 grids matched, so the supplementary panel says little about the rest. [Coverage by grid](../results/coverage.csv) includes the 22 with no matches.

## Distances in native voxels

Each component contributes one mean. Lower values indicate closer agreement with the comparison geometry.

| Measurement | Grid group | VC exporter | Local covariance | Lower for local |
|---|---|---:|---:|---:|
| 3 × 3 patch | Original pair | 3.664 | 2.797 | 8/9 |
| 5 × 5 patch | Original pair | 3.664 | 2.797 | 8/9 |
| Local tangent plane | Original pair | 3.871 | 3.028 | 8/9 |
| 3 × 3 patch | Supplement | 6.197 | 5.970 | 8/17 |
| 5 × 5 patch | Supplement | 6.197 | 5.970 | 8/17 |
| Local tangent plane | Supplement | 6.690 | 6.477 | 8/17 |

Component 17 on grid 612 got worse, from 8.64 to 9.73 voxels. Component 37 improved from 4.31 to 1.14. Those 85 vertices make up more than half of the primary sample. Giving every vertex equal weight yields 3.65 versus 1.80 on the original pair and 6.06 versus 5.98 in the supplement. In the supplement, **nine of the 17 gaps were closer with VC**. Inspect the CT before trusting either surface at a particular gap.

Component 43 of grid 275 matched the other trace but the tool withheld all 44 vertices. The [measurements](../results/overlap.csv) retain the reference score for that component and leave its local score blank. It has no weight in either paired mean. Recomputing the 3 × 3 score before applying the geometry check yields 21.56 for this rejected candidate versus 19.13 for VC. Across all ten matched primary gaps the pre-check means are 4.67 for local covariance and 5.21 for VC. The `before_checks` column records this diagnostic. The tool writes no rejected vertices. None of these small, spatially clustered samples supports a success rate across scrolls.

## Procedure

1. Find eight-connected enclosed holes, applying the default size limits. For each, take the observed collar within four grid steps, including diagonal steps.
2. Associate each collar vertex with the nearest reference sample in 3D. Fit a least-squares affine map from target indices to reference indices using matches within 18 voxels. Require full rank, both singular values of the linear part between 0.5 and 2, and at least 85% of the whole collar within both 18 voxels in 3D and 1.2 grid steps of the index fit.
3. Require at least 12 nearby matches with a usable central-difference normal covering at least 60% of the collar. The median absolute offset along these normals must be at most 3 voxels. Round the predicted reference indices and require a complete 3 × 3 neighborhood around every one. Where both references qualify, choose the smaller median offset, breaking ties by identifier. Freeze these associations before computing fills.
4. Give each estimator the target surface only. Run the installed tool with its default checks. For the [VC exporter](benchmark.md), use the same two-cell margin as its component solver. Every selected component keeps all neighbors used by the native routine. The `--full` option runs the slower native fill on entire grids, including large components excluded from this check.
5. Measure the shortest distance from each prediction to a closed triangle in the corresponding patch. Average the distances obtained by splitting all quads along each possible diagonal. For sensitivity, extend to 5 × 5 using complete quads only. Separately measure absolute distance to the tangent plane at the common rounded center.

## Reproduce

Use the [benchmark environment and native build](benchmark.md). The first pair is enough to run the main check. The optional additional download is about 45 MB.

```sh
python bench/fetch.py p500-original p500-275
python bench/overlap.py runs/two
python bench/fetch.py overlap-extra
python bench/overlap.py --extra runs/all
diff results/coverage.csv runs/all/coverage.csv
diff results/overlap.csv runs/all/overlap.csv
```

Rounded floating-point scores can vary slightly by platform. Include `--full` on the last Python invocation to check the exporter without cropping.

Credit goes to the Vesuvius Challenge and the tracing teams for the public research data. [Data attribution and license](benchmark.md) apply to both panels. The CSV files contain counts, identifiers and geometric measurements only.

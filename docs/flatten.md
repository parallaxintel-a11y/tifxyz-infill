# How much does a repair disturb its neighbors after flattening?

A repair can leave every observed 3D point untouched and still move the sheet around it when the mesh is flattened. This experiment measures that effect on **pairs of observed points**. The reference for each crop is the flat map made before removing anything.

Local covariance reduced the average change in 2D edge length by **49.5%** relative to the Volume Cartographer (VC) exporter and by **24.6%** relative to a biharmonic fill. The absolute differences are mostly small. Across all masks, the first comparison amounts to 0.036 native voxel units per edge. Large local misses remain.

## Paired edge errors

Each entry averages absolute changes in length within each mask, then averages the masks equally. Lower is better. The last two columns count strict wins by local covariance. VC, biharmonic and local covariance always use the same flattening step.

| Masks | Count | VC | Biharmonic | Local covariance | Wins vs VC | Wins vs biharmonic |
|---|---:|---:|---:|---:|---:|---:|
| **All** | **278** | **0.072314** | **0.048415** | **0.036500** | **266** | **258** |
| Passed geometry checks | 268 | 0.045357 | 0.025376 | 0.012579 | 259 | 252 |
| Geometric mask | 139 | 0.098600 | 0.067379 | 0.052468 | 135 | 127 |
| Transferred hole shape | 139 | 0.046029 | 0.029451 | 0.020531 | 131 | 131 |
| PHerc. 139 | 62 | 0.021897 | 0.022557 | 0.012181 | 56 | 58 |
| PHerc. 1667 | 88 | 0.073612 | 0.038880 | 0.016647 | 85 | 84 |
| PHerc. 306B | 34 | 0.218300 | 0.195080 | 0.207616 | 31 | 27 |
| PHerc. 500P2 | 6 | 0.025100 | 0.003152 | 0.001602 | 6 | 6 |
| PHerc. 841 | 88 | 0.053354 | 0.022587 | 0.009752 | 88 | 83 |

**Where it went wrong.** On PHerc. 306B the biharmonic fill had the best mean even though local covariance won 27 of the 34 comparisons with it. Crop 14 with the large square mask illustrates why. Mean edge change reached 3.74 for local covariance and 3.34 for biharmonic. The geometry checks withheld that proposal. Even among proposals that passed, the average displacement of visible points next to one hole reached 7.30 units on PHerc. 841 (crop 14, large square). A small change in edge length can coexist with substantial movement of a whole neighborhood. Check the CT before using a repair.

## Measurement

We reused the [278 geometry masks on 139 intact crops](benchmark.md#sampling) without changing the estimator or the geometric checks. Each 45 × 45 crop contributes two correlated trials. A transferred mask copies the shape of a real hole onto known geometry. The reference coordinates behind real holes remain unknown. All ten estimates held back by the checks enter the primary comparison. The second table row uses the same 268 cases for all three methods, selected by our own checks.

1. Flatten the intact mesh once per crop. Hide one mask at a time before fitting. Replace only those coordinates, verify that all other coordinates are identical and flatten again.
2. Use unique, undirected triangle edges from the intact mesh. Keep an edge if both endpoints were visible and at least one endpoint was within two grid steps of a missing point, counting diagonal steps. This gives 91,722 edge comparisons per method with repetitions across masks.
3. For each edge take the absolute difference between its new and reference 2D lengths. This score needs no coordinate alignment. Also record the 95th percentile within each mask.
4. For a separate position check, fit a rotation and translation on visible points more than four grid steps from the hole. Use no reflection or rescaling. Measure mean Euclidean displacement on the visible two-step collar and separately on the hidden vertices.

All lengths use the volume's native voxel scale in the flat map. Physical spacing varies between scans. These are crop-level diagnostics. They do not establish the quality of a complete sheet, ink recovery or text recognition.

| Secondary measure, mean over 278 masks | VC | Biharmonic | Local covariance |
|---|---:|---:|---:|
| Within-mask 95th percentile of edge error | 0.205477 | 0.141604 | 0.109415 |
| Displacement of visible collar | 1.038345 | 0.731237 | 0.524415 |
| Displacement of hidden points | 1.509173 | 1.074090 | 0.778356 |

## What if we leave the hole open?

In a separate control, drop every quad that touches a missing point. Keep the same pairs of observed endpoints even if their connecting edge disappeared. On **240 comparable masks** the open mesh averaged 0.253101 units of edge change, compared with 0.041189 for local covariance on those masks. The fill had lower error in all 240 cases. In the other 38 cases, 44 observed vertices in total lost every incident quad. We omitted the open-mesh scores for those cases because we could no longer place every observed vertex. Their rows remain in the [paired table](../results/flatten.csv) with the orphan counts. A real tear may warrant leaving the hole open regardless of the score.

## Solver and reproduction

The Python benchmark calls libigl 2.6.3 directly. It follows Volume Cartographer's [mesh split](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/core/src/SurfaceMeshing.cpp) and [flatboi settings](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/volume-cartographer/libs/flatboi/flatboi.cpp). Every full quad is split southwest to northeast. Initial 2D positions are column and row divided by the respective scale. SLIM runs for 50 iterations with symmetric Dirichlet energy, zero soft penalty and no early stop. We used full resolution and checked for degenerate 3D triangles, nonfinite coordinates and reversed or collapsed 2D faces. None occurred on the evaluated meshes. The packaged flatboi executable uses its own libigl build and may give different numerical results.

Summarize the published table with the Python standard library from the repository root.

```sh
python bench/flatten_summary.py
```

To recompute, follow the [geometry setup](benchmark.md#reproduction) through the data fetch and reference build. Use new filenames for the three outputs. The CT cache is unnecessary.

```sh
python -m pip install libigl==2.6.3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
python -m unittest discover -s tests
python bench/flatten.py --output runs/filled.csv
python bench/flatten.py --leave-open --output runs/open.csv
python bench/flatten_summary.py --filled runs/filled.csv --opened runs/open.csv --save runs/flatten.csv
```

The scripts join the cases by dataset, crop, family and mask, check the locations and edge counts across runs and compare decisions against [the geometry table](../results/errors.csv). The CSV stores eight decimal places of precision. Platform and solver differences can affect the last digits.

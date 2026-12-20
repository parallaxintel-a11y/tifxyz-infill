# Inspect and select individual surface fills

Decide which inferred vertices to carry into a separate flattening experiment. The interactive page uses the actual vertex positions. It contains no CT intensity data. A plausible shape can still cross a tear, ignore a fold or land on the wrong wrap.

## Practice with a synthetic sheet

Start in an installed checkout. Use a fresh directory for every output.

```sh
python examples/review_demo.py example-review
```

Open `example-review/synthetic.html` locally. One observed vertex near the largest gap was displaced deliberately. Select **Inspect endpoints** to locate it. Mark one gap **Keep**, another **Exclude** and leave two **Pending**. Use **Save decisions**. Save or rename the download as `selection.json` in the working directory, then run the following command.

```sh
tifxyz-review example-review/original.tifxyz example-review/proposals.tifxyz \
  example-review/selected.tifxyz --apply selection.json
```

If you kept only the first-ranked fill, the output contains 219 inferred vertices. The remaining three gaps stay open. **Load decisions** restores the saved choices in a fresh copy of the same page.

## Review a real surface

1. Generate a new ranked proposal directory using `tifxyz-infill SOURCE PROPOSALS --review 5`. The number controls the console summary. Every proposal gets a rank.
2. Run `tifxyz-review SOURCE PROPOSALS inspection.html` and open the file locally. The viewer contains a five-cell margin around each proposed gap. Other missing components and protected vertices stay empty.
3. Rotate with a drag or the arrow keys. Compare **Face on** and **Profile** views. Select a vertex to see its zero-based grid position and X, Y, Z in scan voxels. The `[` and `]` keys step through proposed vertices when the mesh has focus. **Focus point** centers the selected sample. **Fit** shows the surrounding geometry again.
4. In the original CT, check continuity on the intended sheet and look for folds, damage or a nearby wrap at the indicated coordinates. Inspect the region in several adjoining slices. The orange grid is estimated. The mint grid comes from the original surface.
5. Mark each reviewed gap and save a JSON file. Nothing is kept by default. Leaving a gap **Pending** has the same effect on geometry as choosing **Exclude**, and the two decisions are recorded separately.
6. Run `tifxyz-review SOURCE PROPOSALS SELECTED --apply selection.json`. Use the exact original and proposal folders that produced the page. Check the retained counts, `inferred.tif` and the decisions in `infill.json` before using the new surface.

No model is fitted during review or export. The program verifies grid consistency, the mask, complete connected components and the run fingerprint. Changed inputs, unknown IDs, duplicate decisions and conflicting choices stop the export. The fingerprint identifies this run. Use trusted local files. A decision file can be edited and is not proof of human review.

The page has no external resources. It embeds coordinates in the HTML, so treat it and the generated geometry as data governed by the source license. Save locally. Do not publish them with software. File size and memory grow with the sum of displayed crop areas. The renderer draws an orthographic mesh for inspection. Occlusion and projection can hide details, especially near an edge-on view.

## Why a pink line can appear beside a good-looking fill

The solver's [geometry checks](method.md) examine edges that touch proposed vertices. A discontinuity between two original samples can pass outside that set. The first-ranked PHerc. 500 P2 example has fill-edge ratios close to one, but an adjacent observed edge is nearly twenty times the usual spacing.

The viewer highlights an observed edge when it exceeds **three times the local median**. It uses only pairs of observed neighbors and estimates the median independently for each grid direction from positive lengths within the displayed patch. Directions with fewer than six positive lengths are skipped. Pink edges remain visible from both sides of the sheet. The flag changes neither the geometry nor the review rank.

The rule was fixed after inspecting two examples on the first surface. It is an inspection aid. The following counts measure how often it fires. There are no labels establishing that any flagged edge is erroneous.

| PHerc. 500 P2 panel | Grids | Proposals | Patches with flags | Edge appearances | Distinct edges within grids |
|---|---:|---:|---:|---:|---:|
| Original pair | 2 | 140 | 6 | 32 | 32 |
| Additional traces | 24 | 1,237 | 32 | 192 | 189 |
| Total | 26 | 1,377 | 38 | 224 | 221 |

The same edge can appear beside several holes. The final column counts a shared edge once on its grid. Two grids can cover the same physical location. One grid had no proposals. A short edge flag list does not guarantee safe geometry.

## Reproduce the counts

Use the [overlap panel](overlap.md) and the same [data license and citation](benchmark.md). The benchmark needs only the Python package and its dependencies. A native VC build is unnecessary.

```sh
python bench/fetch.py p500-original p500-275
python bench/fetch.py overlap-extra
python bench/inspection.py measured.csv
diff results/inspection.csv measured.csv
```

[Per-grid counts](../results/inspection.csv) include the maximum flagged ratio on each grid with a flag.

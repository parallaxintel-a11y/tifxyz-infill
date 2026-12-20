# How the completion works

A regular grid assigns a 3D point to each surface location. A locally flat part is nearly an affine function of its row and column. A curved part may bend strongly in one direction and very little in another. The method estimates which departures from a plane are typical **in the visible neighborhood of this specific hole**.

## Local statistics

1. Find 8-connected invalid components. A point is invalid if its X coordinate equals −1, any coordinate is nonfinite or Z is nonpositive. Treat a vertex excluded by the optional mask as protected. Skip any component touching a protected cell or the outer boundary.
2. Take the component's bounding box and a 12-cell collar clipped to the grid. A donor window must be entirely observed. Start at a window side of 6 and require at least twice the residual dimension in complete windows.
3. For a side `s`, write each window as an `s² × 3` matrix `X` of spatial coordinates. Compute an orthonormal basis `B` perpendicular to the constant, row and column vectors. The residual `R = BᵀX` removes translation and linear tilt.
4. Cap each residual's Frobenius norm at three times the median donor norm when the median is positive above numerical noise. Accumulate `S = Σ RRᵀ` across donors. This pools information across X, Y and Z without preferring a spatial axis.
5. Divide `S` by its mean diagonal and shrink toward the identity with weight `10⁻⁵`. Use identity if the total variation is numerically negligible. Call the result `C`. Each overlapping window contributes the quadratic cost `trace(Xᵀ P X)` with `P = B C⁻¹ Bᵀ`. A bend common in the donor windows is cheaper than an equally strong departure in an unfamiliar direction.

## One sparse solve

For each hole, minimize the sum of these window costs with all observed points fixed. The same sparse matrix applies to all three spatial coordinates. Only the right-hand sides differ.

When every window touching an unknown fits the usable region, each equation uses the same stencil. The coefficient at offset `d` is the sum of `P[i,j]` over pairs of window cells with offset `j − i = d` in grid coordinates. This avoids allocating a dense matrix for each overlapping patch.

Near other holes and padding, assemble only windows entirely inside this hole or its observed surroundings. Omit windows touching other missing components. Require at least two supporting windows per unknown in this path. For insufficient support or a failed solve, retry with a smaller window down to 3. If every size fails, leave the hole unchanged.

## Review checks

All lengths are measured after rounding proposals to the output precision. Compare proposed horizontal and vertical edges with the median observed step in the same direction. Withhold the **entire component** if any new edge lies outside 0.5–1.6 times its reference step. Split each affected quad along the top-right to bottom-left diagonal. Require a cross-product magnitude of at least 0.16 times the product of the two reference steps and cosine similarity of at least 0.15 between its triangle normals. Also require every proposed coordinate to be valid.

These are screening heuristics. A smooth fill can still follow the wrong sheet or bridge a physical tear. A sharp but valid crease may be rejected. The optional CT benchmark is a separate measurement. Inference requires no scans and does not use hidden vertices.

## Format details

The reader follows the [tifxyz format](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/lasagna/tifxyz_format.md) for dense coordinate TIFFs. It expects a single numeric plane per axis and a positive two-value grid scale. A mask must have the grid resolution or integer multiples of it. Values below 255 in the first channel protect the corresponding vertex. Unsupported resolutions raise an error to avoid losing edits. Some compressed TIFF codecs require the optional Python package `imagecodecs`.

Preserve the proposal raster when converting to other formats. In particular, exporting to an ordinary OBJ can lose the distinction between traced and estimated positions.

# M220: Blocked LDL solve

#52. `ldl_solve` ran one kernel (`factor` LDL_SOLVE, as LAPACK's `sytrs`):
a thread per right-hand-side column walks all of L twice, with the
interchanges and D's blocks on the way. M202 spread the columns over many
workgroups, but each column's thread still does O(n^2) work in one
dispatch, so a dispatch takes as long however few its columns. On the
HD 530, one 1024 x 1024 matrix with one column took 286 ms in float32 and
356 ms in float64; one 2048 x 2048 matrix with 16 columns took 1655 ms and
2039 ms, past the runtime's 500 ms warning (and one such run lost the
device; below).

## The blocked solve

From 256 rows up, `ldl_solve` now takes LAPACK's `sytrs2` form
(`ldl_solve_blocked`):

1. `factor` LDL_CONV writes L as a unit lower-triangular matrix, as
   `syconv` ('L', 'C') does: the off-diagonal D entry of each 2 x 2 block
   zeroed, and each later interchange applied to the earlier columns (a
   thread per column; the interchanges are a short loop over the pivots).
   It also writes the rows' order and each row's block kind (1 x 1, or
   first or second row of a 2 x 2).
2. P^T B: the right-hand sides gathered in that order.
3. L Y = P^T B: `tri_solve` (unit lower), the triangular solve by blocks
   that `solve_triangular` uses, in pieces (M202).
4. D Z = Y: `factor` LDL_DIAG, each 1 x 1 and 2 x 2 block with LDL_SOLVE's
   arithmetic (a thread per column).
5. L^T X = Z (L^H for Hermitian factors): `tri_solve` again (unit upper).
6. P X: scattered back to the original order.

No dispatch walks all of L for a column. The factors and pivots are
LDL's as before (`ldl_factor` is unchanged).

`TORCH_VK_LDL_BLOCKED=0` keeps LDL_SOLVE for every size and `=1` takes the
blocked solve for every size, for comparisons.

## Accuracy

The results are not the same bits as LDL_SOLVE's: the triangular solves
add in a different order and multiply by inverses of their diagonal blocks.
Residuals |A X - B|_1 / (|A|_1 |X|_1) / eps for random symmetric and
Hermitian matrices (3 x 5 to 1 x 300, 1 to 40 columns, with many 2 x 2
blocks), worst of each dtype, LDL_SOLVE → blocked:

| dtype | HD 530 | AMD iGPU |
|---|--:|--:|
| float32 | 1.64 → 1.75 | 1.32 → 2.09 |
| float64 | 1.42 → 2.4 | 1.59 → 2.5 |
| complex64 | 2.31 → 5.12 | 2.27 → 6.4 |
| complex128 | 2.5 → 4.44 | 2.37 → 4.26 |

Up to about three times LDL_SOLVE's, and within a few eps: the block inverses' rounding,
as `solve_triangular`'s own.

## Timings

`ldl_solve` from LDL's factors of random symmetric matrices, ms, best of 5
after a warm-up, best of 2 rounds, LDL_SOLVE → blocked:

HD 530:

| B | n | k | float32 | float64 |
|--:|--:|--:|---|---|
| 4096 | 16 | 1 | 7.6 → 13.4 | 17.3 → 20.1 |
| 4096 | 32 | 4 | 27.6 → 56.7 | 60.0 → 143 |
| 1024 | 64 | 1 | 26.3 → 53.7 | 57.8 → 93.6 |
| 1024 | 64 | 16 | 36.5 → 64.9 | 75.3 → 132 |
| 256 | 96 | 8 | 16.3 → 28.0 | 32.2 → 50.8 |
| 64 | 128 | 1 | 9.5 → 9.4 | 16.9 → 15.0 |
| 64 | 128 | 64 | 17.9 → 23.8 | 26.7 → 38.0 |
| 16 | 256 | 1 | 19.8 → 7.1 | 25.5 → 10.4 |
| 16 | 256 | 64 | 25.3 → 18.8 | 34.0 → 29.3 |
| 4 | 512 | 1 | 72.3 → 6.5 | 90.4 → 9.1 |
| 4 | 512 | 256 | 102 → 18.1 | 143 → 47.7 |
| 1 | 1024 | 1 | 286 → 10.3 | 356 → 12.2 |
| 1 | 1024 | 1024 | 408 → 57.7 | 590 → 146 |
| 1 | 2048 | 16 | 1655 → 49.5 | 2039 → 63.1 |

AMD iGPU (up to 512 rows: `ldl_factor`, which each case runs first, is one
dispatch a matrix, and at 1024 rows could approach half a second):

| B | n | k | float32 | float64 |
|--:|--:|--:|---|---|
| 4096 | 16 | 1 | 3.3 → 2.8 | 3.6 → 5.0 |
| 4096 | 32 | 4 | 7.9 → 11.6 | 11.5 → 22.9 |
| 1024 | 64 | 1 | 8.0 → 9.5 | 14.5 → 17.3 |
| 1024 | 64 | 16 | 9.0 → 16.3 | 17.1 → 30.7 |
| 256 | 96 | 8 | 5.9 → 9.4 | 9.5 → 15.4 |
| 64 | 128 | 1 | 3.8 → 3.4 | 6.4 → 8.8 |
| 64 | 128 | 64 | 9.8 → 6.0 | 19.6 → 13.6 |
| 16 | 256 | 1 | 9.6 → 2.9 | 11.2 → 4.4 |
| 16 | 256 | 64 | 13.1 → 5.3 | 18.8 → 8.7 |
| 4 | 512 | 1 | 32.9 → 2.9 | 37.0 → 3.9 |
| 4 | 512 | 256 | 47.0 → 7.1 | 91.7 → 14.1 |

Below 128 rows LDL_SOLVE is faster (up to 2.4 times on the HD 530 and 2
times on the AMD iGPU): the blocked solve's gather, two triangular solves
and scatter are fixed costs that one short kernel does not have. At 128
rows they are about even on both GPUs (the blocked solve ahead with 64
columns, behind with one in float64 on the AMD iGPU), and from 256 rows
up the blocked solve is faster on both: 2.3 to 3.3 times at 256 and 6.5
to 11 times at 512 on the AMD iGPU, 28 times for one 1024 x 1024 matrix
and one column on the HD 530. Hence the threshold of 256 rows.

## A device loss

Timing LDL_SOLVE for one 2048 x 2048 matrix (float32, 16 columns) lost the
HD 530 once; the device recovered, and the same case ran in 1655 ms in the
next round. As with M202's loss, a single dispatch of more than a second is
the likely cause. No more runs of LDL_SOLVE at n >= 1024 were made; the
numbers above for those sizes come from the HD 530 runs before and after
the loss, and the AMD iGPU was timed up to 512 rows only.

## Left for later

`ldl_factor` takes one workgroup per matrix (`factor` LDL, as `sytf2`), so
one large matrix is one long dispatch: one 1024 x 1024 matrix took about
580 ms in float32 and 690 ms in float64 on the HD 530. A blocked
Bunch-Kaufman (`sytrf`) would fix it; logged on #52.

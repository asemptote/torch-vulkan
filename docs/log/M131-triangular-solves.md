# M131: Triangular solves with few right-hand sides

#52, item 2. `solve_triangular`, `lu_solve`, `solve`, `cholesky_solve` and
the rest solve triangular systems by blocks of 64 (M13): for each diagonal
block, its inverse (`factor.slang` TRI_INV), the block's rows times that
inverse (a product), a copy back, and the rows below (or above) updated by a
product. That is four operations per block, 256 for n = 4096, each with the
cost of a dispatch and of PyTorch's dispatcher around it; with one or a few
right-hand sides the arithmetic is negligible and those costs are the time
(on the HD 530 about 0.35 ms per operation).

## The kernel

`shaders/trsv.slang`, for matrices of more than one block and up to 64
right-hand sides (`TORCH_VK_TRSV_COLS`):

1. one dispatch forms the inverses of all the diagonal blocks of all the
   matrices, four blocks to a workgroup;
2. then one dispatch per block j: every workgroup forms x_j = inv_j y_j from
   the block's residual (final after the previous dispatch), workgroup 0
   writes it out, and each workgroup subtracts T[i, block j] x_j from its 64
   residual rows. Every workgroup forms x_j itself (64² products per
   column) rather than waiting for one that did: a step is one dispatch, with
   no synchronisation between workgroups. x_j goes to a second buffer, not
   over y_j, which other workgroups may still be reading; one copy at the end.

Both products stage their operand in shared memory, a 64 x 32 tile at a time
read along its unit stride, so that row-major and column-major matrices are
both read coalesced. A workgroup handles 64 rows and up to 8 columns, with
four threads per row: one column each (two for 8 columns), or with fewer
columns a share of each row's sum. The results equal the general route's up
to the order of the sums: the same block inverses, applied the same way.

**Column-major matrices.** `lu_factor` returns column-major factors (as
LAPACK), and `lu_solve` and `solve_triangular` made each a row-major copy
before solving, a transposing copy of n² entries per call. The kernel reads
either layout, so those copies are gone where it runs (the general route
still makes them).

One block (n ≤ 64) and many matrices stay on the general route: there the
batched products are faster (10000 matrices of 4 x 4 on the HD 530: 4.0 ms
against 11.0), as they are for many columns.

## Measurements

ms, one build, `TORCH_VK_TRSV_COLS=0` (the general route) against the
default. `solve_triangular` of an upper-triangular row-major matrix,
`lu_solve` with `lu_factor`'s factors.

Intel HD 530:

| | general | fused |
|---|--:|--:|
| `solve_triangular`, n = 256, 1 column | 3.56 | 1.38 |
| n = 1024 | 12.4 | 2.65 |
| n = 2048 | 23.3 | 4.78 |
| n = 4096 | 44.8 | 11.9 |
| `lu_solve`, n = 1024, 1 column | 26.9 | 5.37 |
| n = 2048 | 72.8 | 10.4 |
| n = 4096 | 208 | 26.3 |
| `lu_solve`, n = 1024, 64 columns | 33.8 | 16.0 |
| n = 2048, 64 columns | 90.1 | 54.3 |
| `solve_triangular`, 8 matrices of 1024 | 14.6 | 6.59 |
| 4 matrices of 512 | 6.85 | 2.29 |
| 64 matrices of 128 | 4.53 | 4.03 |
| n = 1024, 16 columns | 14.5 | 3.17 |

L40S:

| | general | fused |
|---|--:|--:|
| `solve_triangular`, n = 256, 1 column | 0.278 | 0.170 |
| n = 1024 | 0.974 | 0.277 |
| n = 2048 | 1.79 | 0.408 |
| n = 4096 | 3.34 | 0.672 |
| `lu_solve`, n = 1024, 1 column | 2.01 | 0.856 |
| n = 4096 | 8.59 | 2.48 |
| `lu_solve`, n = 1024, 64 columns | 2.48 | 1.03 |
| n = 4096, 64 columns | 10.8 | 3.69 |
| `solve` (with `lu_factor`), n = 4096 | 31.1 | 26.4 |
| `solve_triangular`, 8 matrices of 1024 | 0.957 | 0.283 |
| n = 4096, 8 columns | 3.90 | 0.803 |
| 64 matrices of 128 | 0.158 | 0.158 |

## Left

- `lu_factor`'s panels are still a dispatch per column (66 per 64-column
  panel), most of its time for n up to a few thousand.
- Row interchanges (`laswp`) run in one workgroup per matrix, a barrier per
  row: about 2 ms of `lu_solve` at n = 4096 on the HD 530.

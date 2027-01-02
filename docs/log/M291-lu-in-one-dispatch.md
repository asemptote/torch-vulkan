# M291: LU of 33 to 64 rows in one dispatch, and solve in the same one

After M231, which profiled the small `lu_factor` and `solve` routes on the
HD 530. There, matrices of 33 to 64 rows took `getrf.slang`'s PANEL (the
whole factorisation on one workgroup a matrix, the panel being the whole
width for at most 64 columns) and SWAP, then for `solve` a second dispatch
(LU_SOLVE). With one workgroup of 256 threads a matrix of at most 64 rows,
most of those threads had nothing to do.

## LANES

`getrf.slang`'s new LANES factors four matrices a workgroup, 64 lanes a
matrix. For each column:

- the pivot by a reduction over the lanes, one row a lane, with the same
  rule as every other LU route (the larger magnitude, then the lower row;
  NaN wins);
- the interchange of the whole row, one column a lane;
- the multipliers, one row a lane, `a[i, j] / pivot`;
- the update of the trailing columns, one column a lane, over the rows
  below.

That is PANEL's arithmetic in PANEL's order, so for matrices with at least
as many rows as columns the factors, pivots and `info` are the same bits as
PANEL and SWAP's. For wider matrices they are not: there PANEL's route
updates the columns past the rows by a block inverse and a product, which
rounds differently from LANES's elimination over the whole width, so wide
matrices keep today's route.

With right-hand sides (`solve`, at most 8 of them), LANES goes on in the
same dispatch with LU_SOLVE's interchanges and substitutions, the same
arithmetic, so `solve`'s results are LU_SOLVE's too.

## Step 0: the factorisation (HD 530)

`lu_factor` of B matrices of n x n, quiet, a fresh process for each route,
alternating, two rounds (ms; the rounds agreed to within 1% except where
two are given):

| dtype | B x n | today | LANES |
|---|---|--:|--:|
| float32 | 64 x 33 | 4.8, 2.5 | 3.5, 3.1 |
| float32 | 256 x 33 | 9.2 | 5.9, 5.4 |
| float32 | 1024 x 33 | 34.3 | 12.9 |
| float32 | 64 x 48 | 4.8 | 4.0, 4.8 |
| float32 | 256 x 48 | 15.1 | 6.5 |
| float32 | 1024 x 48 | 58.4 | 23.2 |
| float32 | 64 x 64 | 6.8 | 3.2 |
| float32 | 256 x 64 | 22.6 | 10.9 |
| float32 | 1024 x 64 | 87.6 | 39.2 |
| float64 | 64 x 33 | 5.3 | 3.3 |
| float64 | 256 x 33 | 12.7 | 5.3, 7.1 |
| float64 | 1024 x 33 | 48.5 | 17.5 |
| float64 | 64 x 48 | 6.5 | 3.9 |
| float64 | 256 x 48 | 21.9 | 8.9 |
| float64 | 1024 x 48 | 85.4 | 32.7 |
| float64 | 64 x 64 | 9.2 | 4.5 |
| float64 | 256 x 64 | 32.9 | 14.9 |
| float64 | 1024 x 64 | 129.4 | 56.0 |

At 1024 of 64 x 64 LANES takes 0.45 of today's time in float32 and 0.43
in float64. (`getrf_small` with subgroup pivots, forced at these sizes,
was no better than today's route: 78 and 170 ms at 1024 x 64.) The only
mixed case is 64 float32 matrices of 33 or 48 rows, so LANES is the
default only for batches of at least 2^12 columns in all (128 matrices of
33 rows, 86 of 48, 64 of 64).

The longest dispatch, LANES alone for 1024 of 64 x 64 with each kernel
waited for: 41 ms in float32, 60 ms in float64. (On lavapipe, which runs
on the CPU, the bit check's largest complex128 batch took 626 ms in one
dispatch, with the runtime's warning.)

## Bits and pivots

56 cases (4 dtypes; 33, 40, 48 and 64 rows; tall, square, wide, one row,
one column; a singular matrix, exact ties, `pivot=False`) factored by
today's route and by LANES forced, on the HD 530 and on lavapipe: pivots
and `info` identical in all 56, and identical to the CPU's pivots; the
factors identical in the 48 cases with at least as many rows as columns,
and different in the 8 wide ones, as above.

## Step 1: the default and the fused solve

LANES is now the default for matrices of 33 to 64 rows, at most as many
columns, in batches of at least 2^12 columns, except on AMD GPUs;
`solve` of such matrices with at most 8 right-hand sides and no
broadcasting between A and B factors and solves in that one dispatch.
`TORCH_VK_LU_LANES=0` takes the route without LANES, `=1` takes LANES for
every matrix of at most 64 rows and columns on any GPU, and
`TORCH_VK_LU_FUSED=0` factors and solves in two dispatches.

`solve` on the HD 530, quiet, as above (ms; both rounds agreed to within
2%):

| dtype | B x n | k | today | LANES, then LU_SOLVE | fused |
|---|---|--:|--:|--:|--:|
| float32 | 256 x 33 | 1 | 9.9 | 5.7 | 5.0 |
| float32 | 1024 x 33 | 1 | 39.1 | 19.0 | 15.2 |
| float32 | 1024 x 33 | 8 | 47.9 | 27.8 | 24.9 |
| float32 | 256 x 64 | 1 | 25.0 | 14.0 | 12.3 |
| float32 | 1024 x 64 | 1 | 96.7 | 51.2 | 44.3 |
| float32 | 1024 x 64 | 8 | 118.9 | 73.3 | 68.0 |
| float64 | 256 x 33 | 1 | 14.5 | 7.7 | 5.9 |
| float64 | 1024 x 33 | 1 | 56.0 | 28.6 | 21.1 |
| float64 | 1024 x 33 | 8 | 68.9 | 41.9 | 39.1 |
| float64 | 256 x 64 | 1 | 36.6 | 20.2 | 16.9 |
| float64 | 1024 x 64 | 1 | 143.8 | 76.8 | 63.1 |
| float64 | 1024 x 64 | 8 | 174.4 | 107.4 | 107.5 |

64 matrices (below the batch bound, the same route for all three): 4 to
12 ms either way.

### Errors

`solve` of 256 matrices of 33, 48 and 64 rows, random with condition
numbers spread over 1 to 10^6, 1 and 8 right-hand sides, the four dtypes,
in M231's form (residuals in long double; forward error in units of
n eps cond, normwise and componentwise backward errors in units of eps).
The default route's results were the same bits as today's route in all
24 cases, so its errors are today's. Largest values over the 24:

| route | forward / (n eps cond) | normwise / eps | componentwise / eps |
|---|--:|--:|--:|
| today's, and the default | 1.81e-2 | 1.64 | 5.48 |
| CPU | 1.35e-2 | 1.87 | 5.05 |

## AMD iGPU (680M)

First a validated lavapipe run of the same build, then one 33 x 33 and
one 64 x 64 matrix with LANES forced, 30 s apart (results right, no
device loss), then the kernels built under validation, then the LU and
solve tests with LANES forced everywhere (511 passed), then a copy check
(62 to 64 GB/s with up to 768 MB held). `lu_factor`, quiet, fresh
process each, alternating, two rounds (ms):

| dtype | B x n | default (`getrf_small`) | LANES |
|---|---|--:|--:|
| float32 | 256 x 33 | 0.69, 0.71 | 0.91, 0.93 |
| float32 | 1024 x 33 | 2.4, 2.1 | 2.5, 2.5 |
| float32 | 1024 x 48 | 3.6, 3.2 | 5.1, 4.9 |
| float32 | 1024 x 64 | 5.8, 5.7 | 20.1, 20.6 |
| float64 | 256 x 33 | 1.28, 1.30 | 1.09, 1.04 |
| float64 | 1024 x 33 | 5.4, 4.8 | 2.9, 3.2 |
| float64 | 1024 x 48 | 7.2, 7.9 | 12.7, 12.7 |
| float64 | 1024 x 64 | 12.5, 11.5 | 47.8, 47.8 |

(64, 256 and 1024 matrices of 33, 48 and 64 rows were timed; the rest
follow the same pattern.) `getrf_small` (M197) is faster on that GPU in
34 of the 36 cases, and `solve` with it too (1024 x 64, k = 1: 8 to 9 ms
in float32 against 21 to 34), so the default there is unchanged. The two
exceptions, float64 with 33 rows and 256 or more matrices, are too narrow
for a rule of their own here.

## Tests

- `test_lu_panel_routes` runs the LU tests again with `TORCH_VK_LU_LANES=0`
  and `=1`.
- `test_lu_lanes_match` factors and solves shapes from 33 to 64 rows
  (square, tall, wide; random, special values, integers, Hadamard) with
  LANES off, on with the solve apart, and on with the fused solve, and
  compares the results bit for bit (the wide shapes' pivots and `info`
  only).
- `test_solve_fused` checks the fused solve against the CPU in every
  floating dtype: results, `info`, a vector right-hand side, `left=False`,
  a broadcast A (which takes the route apart) and the gradients.

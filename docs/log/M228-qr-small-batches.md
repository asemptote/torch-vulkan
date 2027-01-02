# M228: QR of many small matrices in one dispatch

#52 item 3, after M227. `qr` of 1024 matrices of 64 x 64 took 225 ms on
the HD 530 (float32; M226's profile). `geqrf`'s panel route (M180, M181)
is built for tall matrices: a dispatch a column (START, then a STEP per
column), each spread over workgroups a matrix, and a block reflector
product a panel. For a batch of small matrices that is 64 dispatches of a
few workgroups a matrix, each column waiting on the last.

## The kernel (SMALL)

`geqrf.slang`'s SMALL factors matrices of at most 64 rows and 64 columns
whole in one dispatch, unblocked as LAPACK's geqr2. For each column j:

- the reflector (zlarfg, DOT's arithmetic: norms scaled by the largest
  |entry|, a column whose largest entry is subnormal counts as zero, H =
  I), from a lane a row, the sums over the matrix's 64 lanes by a fixed
  tree in shared memory;
- v in shared memory, then a lane a later column c: w_c = conj(tau) v^H
  a[j:, c] and a[j:, c] -= v w_c, each lane walking its own column.

64 lanes a matrix, four matrices a workgroup, about 16 barriers a column.
A dispatch takes at most about 2^26 / (m n^2) matrices (256 of 64 x 64),
as M227's reduction does. `TORCH_VK_QR_SMALL=0` keeps the panels.

The sums run in another order than the panels' (whose partial sums are
per 256-row chunk and per lane group), so the factors differ in the last
bits except where there is nothing to sum (a single row or column).
Accuracy is the same: over float32, float64, complex64 and complex128,
shapes 4 x 4 to 64 x 64, tall and wide, batches of 5, 70 and 300, |A - Q
R| was 0.07 to 1.3 max(m, n) eps |A|, |Q^H Q - I| 0.09 to 1.5 max(m, n)
eps and R's difference from the CPU's (float64) 0.02 to 4.4 max(m, n) eps
|A| by either route, on the HD 530 and on lavapipe (validated). The tests'
tolerances are unchanged.

## Timings

HD 530, `torch.linalg.qr` (reduced), best of 5 (ms), x mode, 1-minute
load under 4, two rounds (ranges):

| dtype | batch | n | panels | SMALL |
|---|--:|--:|--:|--:|
| float32 | 1024 | 64 | 248 to 250 | 165 to 168 |
| float32 | 1024 | 32 | 74 | 37 to 39 |
| float32 | 1024 | 16 | 29 | 13 |
| float32 | 1024 | 8 | 15 | 8 to 10 |
| float32 | 64 | 64 | 16 to 17 | 11 |
| float64 | 1024 | 64 | 473 to 519 | 378 to 402 |
| float64 | 1024 | 32 | 140 to 151 | 95 to 100 |
| float64 | 1024 | 16 | 61 to 62 | 39 |
| float64 | 64 | 64 | 31 to 33 | 25 to 26 |

Single matrices were 3 to 13 ms by either route, within the rounds'
noise.

Traced (each launch waited for), the factorisation itself at 1024 x 64:
float32 152 ms over 64 dispatches → 60 ms over 4, float64 312 over 128 →
93 over 4. What is left of `qr` is mostly forming Q (the reflectors
applied by block products) and copies.

`lstsq` and `svd` of square matrices of these sizes barely change (within
5 to 8% at 1024 x 64): `svd` of 3 to 64 columns (up to 2^15 entries) is
one-sided Jacobi in one kernel (factor's SVD_SMALL, M182), and `lstsq`
goes through the SVD, so QR is a small part of either (traced, `lstsq`
at 1024 x 64 float32: SVD_SMALL 970 ms of 1356, QR 157 → 60). The gain
is where QR is the whole algorithm or most of it: `qr`, `geqrf`, and
`householder_product` and `ormqr` on its output.

A lane past a matrix's rows keeps the row of its load in range (the
column's entry read under `mine`), as a precaution after M227's device loss
on the AMD iGPU (Slang emits the load under a branch, so it did not run);
`test_qr_small` adds batches of 13, 257 and 301 matrices, which leave the
last workgroup partly filled.

AMD iGPU (680M): `every_kernel_builds` under validation and the qr and
`lstsq` tests pass (73 passed, 9 skipped). Its timings, two rounds, are
mixed, and are not yet to be trusted on that GPU (M266, its fast memory):
float32 at 64 x 64 is slower with SMALL (1024 matrices 58 ms against 51;
64 matrices 17 to 20 against 10 to 14), float64 at 64 x 64 faster for 64
matrices (6.3 against 9.5) and within 4% for 1024, and 32 columns or fewer
within a few per cent either way (float64 1024 x 32: 18.3 against 21.5).
A re-time once M266 is settled decides whether SMALL stays on there for
float32.

## Tests

`test_qr_small` (four dtypes; square, tall and wide, single rows and
columns, and 300 matrices of 64 x 64, two dispatches). `test_qr_panel_routes`
runs the QR and lstsq tests again with `TORCH_VK_QR_SMALL=0`; the other
switches there (`TORCH_VK_QR_STEP`, `TORCH_VK_QR_GROUPS`) now reach the
panels only from 65 rows or columns.

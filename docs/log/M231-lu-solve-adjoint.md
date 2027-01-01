# M231: adjoint LU solves of small matrices in one dispatch

#52 item 3, after M230. LU solves of at most 64 rows take one dispatch
(`factor.slang`'s LU_SOLVE, M184), but only for `adjoint=False`.
`lu_solve(adjoint=True)` took the interchanges and each triangle's block
inverse and product: 5 kernels and their copies. That is also the route of
`solve`'s backward (PyTorch computes the gradient of `linalg.solve` with
`lu_solve(..., adjoint=True)`, traced on the HD 530) and of
`solve(left=False)`.

## Routes before

Profiled on the HD 530 for batches of 4 or more matrices:

- `lu_factor`: SMALL up to 16 rows, `getrf_small` from 17 to 32 (#283),
  PANEL and SWAP from 33 to 64. The public calls also check `info` (a
  reduction, a cast and a read by the host).
- `lu_solve`: LU_SOLVE up to 64 rows, except one right-hand side with at
  most 16 rows (the block inverses, M195) and more than two workgroups of
  right-hand sides; the adjoint always by the block inverses.
- `solve` = `lu_factor` + `lu_solve`; `inv` = `lu_factor` + `lu_solve` of the
  identity.

At 48 and 64 rows the adjoint took 3 to 4 times as long as the plain solve
with one right-hand side (float32, 64 rows: 70.4 against 17.5 ms for 1024
matrices). The factorisation is most of `solve` (86.8 of 100 ms there);
`TORCH_VK_LU_SMALL_SG=1` from 33 to 64 rows was 0.90 to 0.96 of PANEL's
time in float32 but 1.3 times in float64, and M228's one-dispatch QR runs at
about PANEL's rate, so no new factorisation kernel was tried.

## The adjoint mode

A = P L U, so A^H X = B is U^H Z = B, L^H W = Z, X = P W. LU_SOLVE with the
UPPER constant (`lu_solve_small_adjoint`) does these on B's columns in shared
memory as the plain mode: U^H's forward substitution (each z_j computed by
every thread of its column, as the plain backward substitution), L^H's
backward substitution (unit diagonal), then the interchanges in reverse, a
thread per column. U^H's and L^H's entries are U's and L's rows, conjugated.
It is taken where the plain solve takes LU_SOLVE (the same rows, right-hand
sides and tiles). `TORCH_VK_LU_SOLVE_ADJOINT=0` keeps the block inverses.

Not the same bits as the block inverses (substitution against inverse and
product). Accuracy against the solve in float64 (complex128) on the CPU from
the same factors, relative error per matrix, 256 random matrices each, on
the HD 530:

| dtype | n, k | before: median, max | after: median, max | CPU, same dtype: median, max |
|---|---|---|---|---|
| float32 | 32, 1 | 4.2e-7, 1.1e-5 | 3.5e-7, 5.7e-6 | 3.0e-7, 5.0e-6 |
| float32 | 64, 1 | 8.7e-7, 1.6e-5 | 6.4e-7, 4.3e-5 | 5.5e-7, 1.4e-5 |
| float32 | 64, 8 | 7.8e-7, 2.4e-6 | 6.3e-7, 1.2e-6 | 5.6e-7, 9.8e-7 |
| float64 | 32, 1 | 1.0e-15, 4.0e-14 | 7.9e-16, 2.0e-14 | (the reference) |
| float64 | 64, 1 | 1.9e-15, 6.1e-14 | 1.6e-15, 3.9e-14 | |
| complex64 | 64, 1 | 1.4e-6, 7.3e-6 | 9.5e-7, 5.8e-6 | 8.4e-7, 2.6e-6 |
| complex128 | 64, 8 | 3.2e-15, 5.2e-15 | 2.6e-15, 4.0e-15 | |

Over the 44 cases that changed route (8 to 64 rows, 1 or 8 right-hand
sides, four dtypes; 16 rows or fewer with one right-hand side keep the block
inverses) the medians came out 0.67 to 1.02 times before's, nearer the
CPU's. The maxima, the worst-conditioned of the 256 matrices, came out 0.37
to 7.5 times before's (7.5: float64, 24 rows, one right-hand side, 5.6e-14
against 7.5e-15), and in float32 and complex64 0.13 to 3.1 times the CPU's
own maxima in the same dtype.

Checked: `test_lu_solve_small` now also compares the adjoint,
`solve(left=False)` and `solve`'s gradients with respect to A and B against
the CPU (four dtypes, 1 to 64 rows, 1 to 40 right-hand sides), and
`test_solve_triangular_routes` reruns the solve tests with
`TORCH_VK_LU_SOLVE_ADJOINT=0`. HD 530: 64 passed (the LU and solve tests of
the three linear-algebra files); lavapipe (validated): 40 passed;
`every_kernel_builds` (validated) passed on the HD 530. AMD iGPU (680M):
validation, tests and timings still to come.

## Timings

HD 530, 1024 matrices, best of 5 (ms), x mode, 1-minute load under 4, two
rounds (ranges), before (`TORCH_VK_LU_SOLVE_ADJOINT=0`) and after:

| op | n | float32 before | after | float64 before | after |
|---|--:|--:|--:|--:|--:|
| `lu_solve(adjoint=True)`, k = 1 | 16 | 3.4 | 3.6 | 4.3 to 5.3 | 4.2 |
| | 32 | 11.5 | 8.9 | 17.5 | 13.9 |
| | 48 | 41.0 | 14.3 | 47.1 | 21.5 |
| | 64 | 70.4 | 19.3 | 86.8 | 29.1 |
| `lu_solve(adjoint=True)`, k = 8 | 16 | 3.4 to 4.4 | 4.8 | 14.0 | 7.7 |
| | 32 | 11.0 | 9.9 | 34.8 | 15.6 |
| | 48 | 39.4 | 25.0 | 72.1 | 40.2 |
| | 64 | 68.3 | 34.2 | 117.8 | 54.4 |
| `solve` forward and backward, k = 1 | 32 | 28.6 | 25.0 | 52.8 | 49.2 |
| | 64 | 174.2 | 122.7 | 247.9 | 190.0 |

(16 rows with one right-hand side keep the block inverses, as the plain
solve, so the same route before and after.) The plain `lu_solve` and
`solve` are unchanged (within 0.5 ms).

## inv: more tiles of right-hand sides

`inv` solves the identity, n right-hand sides, and takes LU_SOLVE only up to
two workgroups of them (16 rows: 16 columns). Allowing up to 16 workgroups
(a measurement switch, not kept) was slower at every size, as M184 found:

| n | float32, 2 | 16 | float64, 2 | 16 |
|--:|--:|--:|--:|--:|
| 24 | 13.1 | 26.4 | 37.2 | 45.0 |
| 32 | 20.7 | 47.1 | 56.9 | 76.3 |
| 48 | 101.7 | 202.7 | 190.3 | 306.9 |
| 64 | 164.3 | 366.9 | 292.0 | 548.3 |

Each workgroup reads all of L and U, so 16 of them read the factors 16 times;
the block inverses read them once. The limit stays two.

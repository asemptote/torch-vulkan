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
product). Errors were measured against the exact solve of the same factors:
A = P L U and the substitutions in long double (64-bit significand, on the
lab's x86 host), 256 random matrices a case, 48 cases (8 to 64 rows, 1 or 8
right-hand sides, four dtypes; 16 rows or fewer with one right-hand side
keep the block inverses, so the same solutions there). Backward errors
in units of the dtype's eps, normwise ||b - A^H x||inf / (||A^H||inf ||x||inf
+ ||b||inf) and componentwise max |r| / (|A^H| |x| + |b|), the largest of
the 256; forward errors ||x - x*|| / ||x*|| in units of n eps cond(A), the
largest of the 256:

| dtype | n, k | normwise, before / after / CPU | componentwise, before / after / CPU | forward / (n eps cond), before / after / CPU |
|---|---|---|---|---|
| float32 | 32, 1 | 2.10 / 0.95 / 0.62 | 5.40 / 2.95 / 2.60 | 0.011 / 0.005 / 0.006 |
| float32 | 64, 8 | 3.42 / 1.51 / 1.34 | 12.25 / 5.42 / 4.31 | 0.003 / 0.002 / 0.002 |
| float64 | 24, 1 | 1.14 / 0.84 / 0.60 | 4.85 / 3.13 / 1.95 | 0.012 / 0.008 / 0.007 |
| float64 | 64, 1 | 3.11 / 0.96 / 0.72 | 10.38 / 3.67 / 2.72 | 0.004 / 0.002 / 0.002 |
| float64 | 64, 8 | 5.20 / 1.29 / 1.77 | 19.07 / 5.78 / 6.45 | 0.003 / 0.002 / 0.002 |
| complex64 | 64, 1 | 4.07 / 1.23 / 1.10 | 11.98 / 4.16 / 2.89 | 0.007 / 0.003 / 0.002 |
| complex128 | 64, 8 | 4.51 / 1.85 / 1.77 | 11.70 / 4.75 / 4.32 | 0.005 / 0.003 / 0.003 |

In every case the substitution's backward errors are at most the block
inverses' (normwise at most 1.85 eps against 5.2, componentwise at most 7.9
against 19.1) and near the CPU's (`getrs`: 1.77 and 6.45), and every forward
error is at most 0.058 n eps cond(A) by either route. The substitution is
backward stable, as expected; products with the inverses are not, and here
came out 1 to 4 times its backward error.

A first comparison, against the CPU's float64 solve, had the largest error
up to 7.5 times before's (float64, 24 rows, one right-hand side). That was
one matrix (74 of the 256, cond(A) = 1.2e3) and a reference with errors of
its own: against the exact solve its forward errors are 8.6e-15 before,
4.0e-14 after and 1.6e-14 by the CPU (0.0013, 0.0062 and 0.0025 n eps
cond(A)), with backward errors 0.38, 0.37 and 0.16 eps (normwise). The block
inverses' error
there is small by chance of direction, not by a better bound; over that
case's 256 matrices the largest forward error in units of n eps cond(A) is
0.012 before and 0.008 after. Nothing in the kernel's order accounts for it:
the interchanges in reverse only move values, and each thread sums its
row's updates in order, one per step of the substitution, with no reduction
across lanes.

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

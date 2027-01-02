# M230: lstsq driver="gels" by QR

#52 item 3, after M228. Every `lstsq` driver ran through the SVD: the
solution from the singular vectors, singular values below rcond dropped.
That is what `gelsy`, `gelsd` and `gelss` return on the CPU (the least-norm
answer, the rank worked out), and it cost an SVD even for `gels`, which
LAPACK answers with one QR and assumes full rank.

## The gels route

`driver="gels"` now takes QR (`lstsq_gels` in `dense.cpp`):

- m >= n: `geqrf`, then Q^H b by `ormqr`, then R x = (Q^H b)[:n] by the
  triangular solve. For m > n the residuals are the squared norms of
  (Q^H b)[n:], per column, as the CPU's.
- m < n: the least-norm solution from the QR of A^H: R^H y = b by the
  triangular solve, then x = Q [y; 0] by `ormqr`. Residuals are empty, as
  the CPU's.
- `rank` and `singular_values` are empty, as the CPU's for `gels`.

All three pieces are this project's kernels (with M228, `geqrf` of many
matrices up to 64 rows is one dispatch).

Without a driver, `lstsq` keeps the SVD route (`gelsy`, the CPU's default).
CUDA's default is `gels`. Switching ours is the one line
`kLstsqDefaultDriver` in `dense.cpp`, left for the maintainer to decide on
the numbers below: the QR route is 3 to 7 times faster, but it answers
rank-deficient systems differently.

Decision: the maintainer kept the default as it is, `gelsy` by the SVD, the
least-norm answer for rank-deficient systems as on the CPU; `gels` by QR is
taken only when asked for.

## Rank-deficient systems

`gels` assumes full rank on either device. HD 530, one matrix of each shape
(8 x 5, 6 x 6, 5 x 8), rank one less than full for the rank-deficient
ones; |x| is the solution's norm and |Ax - b| its residual. `gelsy` gives
the same least-norm answer on vk and the CPU in every case, and on full-rank
systems `gels` equals it on both.

| dtype | system | gelsy (vk = CPU) | gels, vk | gels, CPU |
|---|---|---|---|---|
| float32 | tall | 0.818 | 3.76e6, residual 3.06 | 5.31e6, residual 2.49 |
| float32 | square | 2.43 | 6.64e6, residual 1.49 | 6.03e8, residual 14.9 |
| float32 | wide | 0.325 | NaN | raises (LinAlgError, info 4) |
| float64 | tall | 1.20 | NaN | 2.04e15, residual 2.05 |
| float64 | square | 4.23 | 1.88e15, residual 0.30 | 1.62e15, residual 1.08 |
| float64 | wide | 0.474 | 1.07e16, residual 1.45 | 1.35e16, residual 4.27 |

So `gels` on a rank-deficient system is meaningless on either device: a
huge solution from dividing by a rounding-sized diagonal of R, or, where
that diagonal comes out exactly zero, NaN on vk and an error on the CPU
(LAPACK's triangular solve reports the zero). Raising as the CPU does
would need the diagonal read back to the host, a wait on every call; vk
returns the NaN instead. The SVD route returns the least-norm answer. A
default of `gels` would change those answers for callers who give no
driver, which is why the default stays.

## Residuals of a vector right side

The SVD route squeezed the residuals of a 1-D right side to a scalar where
the CPU keeps one column (shape [1]). That was a bug on main for `gelsy`,
`gelsd` and `gelss` (and for none). Both routes now keep the column, and
`test_lstsq_vector_rhs_shapes` checks every output's shape and values
against the CPU's for all four drivers.

## Checks

`test_lstsq_gels` compares the solution and residuals with the CPU's
`gels` over float32, float64, complex64 and complex128, tall, square, wide,
batched (up to 300 matrices) and vector right sides. HD 530: 48
passed (the lstsq tests of both linear-algebra files); lavapipe
(validated): 46 passed. No shader changed, so `every_kernel_builds`
was not rerun. On the AMD iGPU (680M) the route uses kernels that
already run there (the panel `geqrf`, `ormqr`, the triangular solve); CI
covers the change.

## Timings

HD 530, best of 5 (ms), x mode, 1-minute load under 4. "None" is today's
SVD route; gels alone, and with M228's one-dispatch QR (#354) merged in:

| dtype | batch | m x n | none (SVD) | gels | gels + M228 |
|---|--:|--:|--:|--:|--:|
| float32 | 1 | 64 x 64 | 10 to 16 | 7 to 8 | 7 to 10 |
| float32 | 64 | 64 x 64 | 69 | 17.5 | 12.3 |
| float32 | 1024 | 16 x 16 | 86.6 | 28.9 | 12.3 |
| float32 | 1024 | 32 x 32 | 227 | 71.4 | 37 |
| float32 | 1024 | 64 x 64 | 1160 to 1231 | 244 | 175 |
| float32 | 1024 | 64 x 32 | 256 | 95.5 | 61 |
| float32 | 1 | 300 x 100 | 31 to 37 | 10 to 14 | 11.5 to 13.6 |
| float32 | 1 | 256 x 256 | 68 to 70 | 17 | 17 |
| float64 | 1 | 64 x 64 | 14 to 19 | 8 to 16 | 8 to 16 |
| float64 | 64 | 64 x 64 | 152 | 27.2 | 20.8 |
| float64 | 1024 | 16 x 16 | 221 | 48.5 | 26.5 |
| float64 | 1024 | 32 x 32 | 572 | 121 | 75 |
| float64 | 1024 | 64 x 64 | 2339 | 403 | 308 |
| float64 | 1024 | 64 x 32 | 631 | 165 | 118 |
| float64 | 1 | 300 x 100 | 59 to 74 | 18 | 18 |
| float64 | 1 | 256 x 256 | 165 | 28.7 | 28.7 |

No case's longest dispatch came near the runtime's 500 ms warning.

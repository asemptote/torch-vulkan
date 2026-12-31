# M203: svd and eigh per matrix

#52. A matrix's `svd` or `eigh` could depend on the other matrices in its
batch. Three steps chose one value or route for the whole batch from its
worst matrix:

- **Jacobi SVD** (`factor` SVD_SMALL, SVD_ROUND) skips columns of squared
  norm at most eps^2 |A|_F^2. That |A|_F was the batch's smallest, so one
  zero matrix in a batch turned the test off for every matrix.
- **Bidiagonal SVD** (n >= 32, past the one-kernel Jacobi's sizes of n <= 64
  and m n <= 32768): `polar_orthonormalize` makes the singular
  vectors orthonormal by Newton-Schulz steps until max |X^H X - I| is at most
  64 eps, or by a QR where it is over 1/2. The batch's largest value decided
  both, for every matrix: one rank-deficient matrix sent the whole batch to
  the QR.
- **Divide and conquer** (`stedc`, eigh from n = 64): a merge's eigenvectors
  are two products of half the size, unless a deflation rotation mixed the
  halves, which takes the whole product. One mixed merge anywhere in the
  batch sent every merge of that level to the whole product, which adds in a
  different order.

Found while splitting these ops into pieces of at most one launch (M206):
the pieces of a batch then gave results different from the whole.

## Per matrix

- **Jacobi.** Each matrix's threshold is now its own eps^2 |A|_F^2, summed
  by a workgroup per matrix (`factor` SVD_SMALLS) and read by the kernels
  from a per-matrix array (`FactorParams::smalls`, so the parameters grow
  from 96 to 104 bytes). The old threshold was summed on the GPU, then read
  back to the host for its minimum, so this also removes a host read per
  `svd`.
- **Polar factor.** Each matrix steps until it is orthonormal to 64 eps, then
  takes one step more, or takes the QR on its own (`at::where` per matrix).
  The extra step is new: the error squares at each step, so it brings the
  vectors from 64 eps to rounding. Without it, a full-rank matrix in a batch
  with a rank-deficient one would have lost accuracy. Before, it got the
  QR's (residual about 15 eps on the HD 530); stopping at 64 eps gave 25 to
  30 eps. With the step it gets 12 to 14 eps (below). Its flags (whether
  any matrix steps, steps again, or takes the QR) come back in one read a
  step, as main's one maximum did.
- **stedc.** The halves for every merge, then the whole product for just
  the merges a rotation mixed (`index_select` and `index_copy_`), chosen per
  merge.

## Batch-invariant sums and products

Results were still not the same alone and in a batch, for two reasons in
the generic ops:

- **Sums over a matrix.** `sum` chooses its chunks and lanes from the number
  of outputs (`run_reduce`), so the sum of a matrix's squares came out
  differently with 1 matrix and with 7 (float32, 2000 x 20). The singular
  values of the Jacobi SVD were `abs2(W).sum(1).sqrt()`; they are now summed
  by a workgroup per matrix, L lanes a column (`factor` SVD_NORMS), as is
  the threshold above.
- **Products of one matrix.** `gemm` takes `gemv4` for float32 products of
  at most 8 rows or columns, but only for one matrix. Products in eigh of
  40 x 40 (the reduction's last 8 x 8 update) then went to different kernels
  alone and in a batch. A thread-local guard (`BatchInvariantProducts`) turns
  that route off inside `eigh`, `svd` and `lstsq`.

## Overflow in Jacobi's test

The test of two columns' orthogonality, |w_p^H w_q| / sqrt(|w_p|^2 |w_q|^2),
overflowed in float32 once the squared norms passed about 1e19. That covers
a 2000 x 20 matrix of entries around 1e8, or 30 x 20 of 1e17. The test was
then 0, so no pair was rotated, and U came out far from orthonormal: max
|U^H U - I| / eps was 1.4e6. In float32 it is now |w_p^H w_q| /
(|w_p| |w_q|): 120 eps, and the residual 27 eps, as for other scales.
float64 keeps the one square root: its product overflows only past squared
norms of 1e154, and two roots cost 5% of a float64 `svd` on the HD 530
(choosing between them in the kernel cost 12%: both were computed).
`test_svd_jacobi_large_columns` fails on main and passes here.

## Results

`test_batched_results_independent_of_the_batch` checks each route in four
dtypes: Jacobi in one kernel (30 x 20, 20 x 30, eigh 3 x 3), Jacobi by rounds
(40 x 2), bidiagonalisation (600 x 60), QL (eigh 40) and divide and conquer
(eigh 80). Each batch holds matrices of norm 1e-8 to 1e8, a zero one and a
rank-deficient one, and for eigh one with repeated eigenvalues. Every
matrix's results are bit-identical alone and in the batch, on the HD 530,
the AMD iGPU and lavapipe (with `TORCH_VK_VALIDATE=1`). On main, 13 of the
32 dtype and size cases of the same batches differed on the HD 530.

Accuracy against main, same batches (max over the batch; residual
|A - U S V^H|_2 / |A|_2 / eps and orthogonality max(|U^H U - I|_2,
|V V^H - I|_2) / eps, eigh likewise):

| op | size | dtype | HD 530 residual | HD 530 orth. | AMD residual | AMD orth. |
|--|--|--|--|--|--|--|
| svd | 30 x 20 | float32 | 23.8 → 23.8 | 47.6 → 34.6 | 23.5 → 23.5 | 48.5 → 28.1 |
| svd | 20 x 30 | float32 | 23.5 → 23.5 | 40.8 → 31.8 | 21.8 → 21.8 | 41.9 → 32.1 |
| svd | 2000 x 20 | float32 | 29.6 → 29.6 | 1.43e+06 → 120 | 27.9 → 27.9 | 1.43e+06 → 122 |
| svd | 600 x 60 | float32 | 15.4 → 12.9 | 20.8 → 17.1 | 19.1 → 16.9 | 21.4 → 17 |
| svd | 2 x 2 | float32 | 1.11 → 1.11 | 1.24 → 1.24 | 1.11 → 1.11 | 1.53 → 1.53 |
| eigh | 3 x 3 | float32 | 2.16 → 2.16 | 4.9 → 4.9 | 2.84 → 2.84 | 3.3 → 3.3 |
| eigh | 40 x 40 | float32 | 13.3 → 13.3 | 25.2 → 25.2 | 15.5 → 15.5 | 47.9 → 47.9 |
| eigh | 80 x 80 | float32 | 12.9 → 12.9 | 25.5 → 25.5 | 13.3 → 13.3 | 35 → 35 |
| svd | 30 x 20 | float64 | 24.7 → 24.9 | 38.1 → 38.1 | 26.9 → 26.8 | 32.9 → 32.9 |
| svd | 20 x 30 | float64 | 23.7 → 23.6 | 34.1 → 29.7 | 21.4 → 21.4 | 29.7 → 28.1 |
| svd | 2000 x 20 | float64 | 23.5 → 23.5 | 71.5 → 71.2 | 29.9 → 29.9 | 74.3 → 74.4 |
| svd | 600 x 60 | float64 | 15.9 → 13.8 | 21.1 → 16.9 | 16.8 → 13.2 | 22.3 → 16.7 |
| svd | 2 x 2 | float64 | 1.4 → 1.4 | 1.62 → 1.62 | 1.4 → 1.4 | 1.62 → 1.62 |
| eigh | 3 x 3 | float64 | 3.26 → 3.26 | 4.05 → 4.05 | 3.42 → 3.42 | 3.19 → 3.19 |
| eigh | 40 x 40 | float64 | 14.2 → 14.2 | 26.5 → 26.5 | 14.2 → 14.2 | 26.4 → 26.4 |
| eigh | 80 x 80 | float64 | 13.3 → 13.3 | 23.6 → 23.6 | 12.1 → 12.1 | 22.8 → 22.8 |

(complex64 and complex128 alike.) The 2000 x 20 rows are the overflow
above, in the matrix of norm 1e8; its residual was 0.2 eps before, since
no rotation had changed it. Matrix by matrix, none is less accurate than on
main, including the small-norm ones (1e-8 and 1e-3), by more than rounding
(a factor of 1.5 and 2 eps). The rank-deficient matrices' orthogonality
improved in the 30 x 20 and 20 x 30 cases (41.9 to 26 eps on the AMD iGPU):
their columns below their own eps |A|_F are no longer rotated.

## Timings

Best times, ms, random matrices, after a warm-up; main and this branch
alternating (HD 530: 2 rounds of best of 3; AMD iGPU: the best of 6 over two
runs, since other work shared the GPU). Jacobi in one kernel takes n <= 64
with m n <= 32768; 1100 x 30 is Jacobi by rounds, 96 x 96 the bidiagonal
route; eigh 32 is QL, 64 and 96 divide and conquer.

| op | batch x m x n | dtype | HD 530 main → here | AMD main → here |
|---|---|---|--:|--:|
| svd | 4096 x 32 x 32 | float32 | 1195 → 1196 (0.0%) | 112 → 112 (−0.4%) |
| svd | 4096 x 64 x 64 | float32 | 4897 → 4885 (−0.2%) | 1463 → 1546 (+5.6%) |
| svd | 256 x 96 x 96 | float32 | 1066 → 1088 (+2.1%) | 154 → 154 (+0.4%) |
| svd | 64 x 1100 x 30 | float32 | 242 → 241 (−0.6%) | 55 → 53 (−4.9%) |
| eigh | 4096 x 32 | float32 | 1344 → 1344 (0.0%) | 115 → 118 (+2.5%) |
| eigh | 4096 x 64 | float32 | 3917 → 3922 (+0.1%) | 418 → 429 (+2.7%) |
| eigh | 256 x 96 | float32 | 495 → 494 (−0.2%) | 61 → 61 (+0.2%) |
| svd | 4096 x 32 x 32 | float64 | 2282 → 2260 (−1.0%) | 434 → 428 (−1.6%) |
| svd | 4096 x 64 x 64 | float64 | 9346 → 9270 (−0.8%) | 5189 → 5273 (+1.6%) |
| svd | 256 x 96 x 96 | float64 | 2301 → 2363 (+2.7%) | 583 → 603 (+3.5%) |
| svd | 64 x 1100 x 30 | float64 | 630 → 612 (−2.8%) | 149 → 150 (+0.1%) |
| eigh | 4096 x 32 | float64 | 2654 → 2654 (0.0%) | 339 → 341 (+0.5%) |
| eigh | 4096 x 64 | float64 | 7834 → 7835 (0.0%) | 1269 → 1273 (+0.3%) |
| eigh | 256 x 96 | float64 | 958 → 959 (+0.1%) | 168 → 168 (−0.2%) |

On the HD 530, which nothing else used, every case is within 3% of main.
The bidiagonal route pays 2 to 3.5% on both GPUs for the polar factor's
extra step. The AMD rows with only 3 samples (4096 x 64 and eigh 4096) are
noisy: main itself moved by 4% between runs there, so the +5.6% for the
float32 one-kernel Jacobi at n = 64 is probably noise: it was −0.2% in an
earlier build whose float32 Jacobi was the same.

Small matrices pay for the two per-matrix sums, kernels of their own: at
4096 x 8 x 8, `svd` went from 120 to 125 ms in float32 on the HD 530 (+4%;
float64 325 to 328 ms), and `lstsq` likewise. From n = 16 the difference is
under 1%.

The first per-matrix build cost more: the polar step read its flags back in
three host reads a step (bidiagonal +15% on the AMD iGPU), the merge product
ran on the whole batch whenever any merge was mixed (eigh 96 +5%), and float64
took two square roots in Jacobi's test (+5% on the HD 530).

## What can still differ

- **Split-k.** `gemm` splits k into pieces when a product with k >= 1024
  has few workgroups (`fill_splits`, by occupancy), and the workgroups grow
  with the batch. So in products over 1024 rows or more, a matrix can round
  differently alone and in a batch. Example: the 2000 x 2000 QR that
  completes the left singular vectors of a rank-deficient 2000 x 20 matrix.
  Its U differed in the last bit on the HD 530: 7.5e-9 in float32,
  1.4e-17 in float64. Logged on #52.
- **Fallbacks.** If QL does not converge, eigh redoes the whole batch by
  Jacobi, and svd likewise if the bidiagonal route fails. In pieces (M206)
  that happens per piece. The Jacobi eigenvalue route by half rounds also
  stops when every matrix of the batch has converged; its extra sweeps can
  change a converged matrix's rounding.

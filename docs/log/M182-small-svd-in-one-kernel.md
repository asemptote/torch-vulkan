# M182: Small SVDs with the sweeps in one kernel

#52, item 3. `svd` of matrices with fewer than 32 columns used one-sided
Jacobi (`shaders/factor.slang`'s SVD_ROUND): a dispatch per round of
rotations, a workgroup of 256 threads per column pair (most of them idle
for a few rows), and a read by the host after every sweep to test for
convergence. For n columns that is n - 1 dispatches and a wait per sweep,
whatever the size: on the HD 530 a batch of 4096 matrices of 16 x 16 took
2.8 s. From 32 columns, bidiagonalisation took over, at a few dozen
dispatches per matrix.

## One kernel

SVD_SMALL takes one workgroup per matrix. Each round's column pairs run at
once, L threads per pair (the largest power of two with L x pairs <= 256),
with a barrier between rounds. Up to 8 sweeps run in the kernel. A
matrix whose sweep rotates no pair writes its status and stops, and later
dispatches skip it. The host reads the statuses after each dispatch,
usually once: 40 sweeps at most, as before. The rotations, their order and
the test for convergence are SVD_ROUND's, applied per matrix rather than
for the whole batch: a converged matrix rotates no pair in later sweeps
either. Each thread of a pair forms its rotation, the idle ones from zeros,
since per-lane float64 divisions came out infinite in partly active SIMD
threads on the UHD 620 (see `dot` in `geqrf.slang`).

A dispatch takes as many matrices as fit in about 2^28 column-entry
updates for 8 sweeps, so that it stays well inside the HD 530's watchdog:
4096 matrices of 16 x 16 ran in under 0.3 s as one dispatch.

## Which route

On both GPUs SVD_SMALL also beat bidiagonalisation from 32 to 64 columns
while the matrix was small. On the HD 530 a single 1024 x 64 matrix took
41 ms by Jacobi against 36 by bidiagonalisation (float64: 80 against 51),
while 1024 x 32 and 256 x 64 were faster by Jacobi. Jacobi in one kernel
now takes matrices of 3 to 64 columns and at most 2^15 entries;
bidiagonalisation the larger ones from 32 columns; SVD_ROUND the larger
ones below 32. One-sided Jacobi is also the more accurate of the two for
small singular values.

`TORCH_VK_SVD_SMALL=0` takes SVD_ROUND and bidiagonalisation from 32
columns as before. `test_svd_small_batches` covers batches in several
dispatches. `test_forced_routes[svd_rounds]` reruns the SVD tests with
the switch, and `test_svd_bidiagonal` adds 600 x 60 and 70 x 600, which
still go to bidiagonalisation.

## Two columns

With 2 columns a matrix has one pair, and SVD_SMALL's workgroup per matrix
did not pay: 60000 matrices of 2 x 2 took 145 ms against 118 by rounds on
the HD 530 (float64: 278 against 240), and 14.7 against 12.9 on the AMD
iGPU (float64: 48.8 against 42.1). They stay with SVD_ROUND. (3 x 3 came
out about even on both GPUs: 1085 against 1161 ms and 123 against 130 in
float32, 1415 against 1321 and 211 against 199 in float64.)

## Measurements

`svd(full_matrices=False)`, ms, `TORCH_VK_SVD_SMALL=0` (a dispatch per round
below 32 columns, bidiagonalisation from 32) against the default, the
better of three runs alternating the two.

HD 530 (Linux, Mesa):

| matrices | size | float32, rounds | float32, one kernel | float64, rounds | float64, one kernel |
|--:|--|--:|--:|--:|--:|
| 1 | 8 x 8 | 5.87 | 2.06 | 9.15 | 3.76 |
| 256 | 8 x 8 | 35.9 | 9.33 | 79.4 | 22.4 |
| 4096 | 16 x 16 | 2540 | 318 | 6385 | 856 |
| 1 | 32 x 32 | 14.1 | 3.19 | 18.6 | 5.68 |
| 256 | 32 x 32 | 186 | 56.9 | 412 | 145 |
| 1 | 64 x 64 | 21.7 | 7.59 | 34.7 | 14.1 |
| 64 | 64 x 64 | 132 | 65 | 308 | 150 |
| 1 | 1024 x 32 | 19 | 10.5 | 27.4 | 16.6 |
| 1 | 256 x 64 | 23.1 | 13.4 | 33.4 | 23.1 |

AMD iGPU (Windows):

| matrices | size | float32, rounds | float32, one kernel | float64, rounds | float64, one kernel |
|--:|--|--:|--:|--:|--:|
| 1 | 8 x 8 | 1.97 | 1.86 | 2.51 | 1.96 |
| 256 | 8 x 8 | 5.69 | 4.33 | 18.8 | 11.7 |
| 4096 | 16 x 16 | 131 | 48.5 | 1009 | 186 |
| 1 | 32 x 32 | 28.3 | 6.4 | 39.9 | 5.98 |
| 256 | 32 x 32 | 41.3 | 12.5 | 109 | 41.7 |
| 1 | 64 x 64 | 39.4 | 7 | 48.5 | 9.8 |
| 64 | 64 x 64 | 57.7 | 25.4 | 93.9 | 91.8 |
| 1 | 1024 x 32 | 47.4 | 9.71 | 33.2 | 22.2 |
| 1 | 256 x 64 | 19.3 | 9.86 | 27.6 | 17.8 |

On the HD 530 every case gains, 1.4x to 8x; on the AMD iGPU every case
but 64 matrices of 64 x 64 in float64, about even, gains up to 8x.

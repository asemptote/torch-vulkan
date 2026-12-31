# M206: Factorisations in pieces

#52. M200 ran the LU family and Cholesky in pieces of at most one launch's
matrices (65535, or 2^30 elements), and M201 bounded the LU family's pieces
by their work too, so that no dispatch runs long enough to trip a GPU
watchdog. The other factorisations still took one launch for the whole
batch, and refused more:

- `geqrf`, `qr`, `householder_product` and `ormqr`;
- `eigh` and `eigvalsh`;
- `svd`, `svdvals`, and `lstsq` (gelsd, through `svd`);
- `ldl_factor`.

Past 65535 matrices or 2^30 elements they ran on the CPU, against the
project's rule that work on "vk" tensors runs on the GPU. Below that, one
dispatch could take most of a second at 4096 matrices on the HD 530 (below).

## Pieces

Each op now splits its batch where a launch, or the work bound, takes fewer
matrices than it has (`piece_matrices`), into pieces as equal as can be
(`in_pieces`, as M200's), and runs each piece as a batch of its own.
`geqrf`'s, `qr`'s and `ldl_factor`'s pieces write into slices of the outputs
(`pieces_into`, through the ops' out variants); the others' are gathered
with `cat`:

| op | work a matrix (units of M201's bound) |
|---|---|
| QR family | m min(n, 64) min(m, n, 64), as LU (a panel) |
| `eigh` | n^2 min(n, 64): the tridiagonal reduction takes a matrix in one kernel |
| `svd` | max(m, n) k min(k, 64), k = min(m, n) |
| `ldl_factor` | n^3 / 3: one unblocked kernel a matrix, about a third of LU's time per unit (4096 matrices of 64 x 64 in 412 ms on the HD 530) |

As M201's, twice that for float64 and complex64 and four times for
complex128, against 2^28 units by default, more on faster GPUs (below;
`TORCH_VK_LU_WORK`), and at least 8 matrices a piece. `ormqr` takes the
smaller of `a`'s and `c`'s pieces.
These ops' checks now take any number of matrices (`gpu_matrices_any`), as do
`cholesky_inverse`'s and `lstsq`'s.

## The same bits in pieces

Pieces are batches of their own, so a matrix's results are those it gets in
a smaller batch. For the LU family that was already the whole batch's. For
`svd` and `eigh` it was not: three of their steps chose for the whole batch
from its worst matrix. M203 made them per matrix, and this builds on it.

`test_factorisations_in_pieces_match` runs 70 matrices of each op in four
dtypes, whole and in pieces (pieces of 7 and 8 by `TORCH_VK_LU_WORK=1`, then
of 11 and 12 by `TORCH_VK_DENSE_ELEMENTS` set to 12 of each case's largest
matrices), and compares every output bit for bit. It reaches every route of
these ops: eigh by Jacobi (3 x 3), QL (40) and divide and conquer (80); svd
by Jacobi in one kernel (30 x 20, 20 x 30), Jacobi by rounds (40 x 2) and
bidiagonalisation (90 x 70); `geqrf`, `qr` in three modes,
`householder_product` and `ormqr` both ways (50 x 30, 30 x 50, 300 x 40);
`ldl_factor` (and Hermitian), `ldl_solve` and `lstsq`. All matched on the
HD 530 and the AMD iGPU. Products with k >= 1024 can still split k by
occupancy (M203); none in this test does.

## Timings

Whole ops at 4096 matrices on the HD 530, ms, main and this branch
alternating, best of 2 rounds (each best of 3 after a warm-up):

| dtype | n | eigh | svd | qr | ldl_factor | lstsq |
|---|--:|---|---|---|---|---|
| float32 | 8 | 135 → 135 | 120 → 125 | 74 → 73 | 12.5 → 12.5 | 133 → 138 |
| float32 | 16 | 393 → 393 | 450 → 452 | 132 → 131 | 34.2 → 34.3 | 464 → 465 |
| float32 | 32 | 1348 → 1343 | 1193 → 1195 | 315 → 315 | 109 → 109 | 1217 → 1216 |
| float32 | 64 | 3948 → 3973 | 4930 → 4744 | 883 → 944 | 412 → 439 | 4974 → 4783 |
| float64 | 8 | 256 → 255 | 325 → 328 | 117 → 117 | 16.6 → 16.8 | 349 → 352 |
| float64 | 16 | 788 → 785 | 855 → 854 | 240 → 240 | 44.3 → 44.3 | 897 → 896 |
| float64 | 32 | 2654 → 2654 | 2283 → 2259 | 555 → 555 | 136 → 136 | 2358 → 2335 |
| float64 | 64 | 7841 → 7926 | 9342 → 9328 | 1804 → 1880 | 500 → 527 | 9490 → 9477 |

- **No long dispatches.** On main, the runtime reported three dispatches of
  more than 500 ms (`LONG_DISPATCH_NS`): the tridiagonal reduction of 4096
  matrices of 64 x 64 (570 ms in float32, 1160 ms in float64) and float64
  divide and conquer (637 ms). This branch reported none: those run in
  pieces of 1024 (float32) and 512 (float64) matrices; `ldl_factor` in
  pieces of 2048 and 1536.
- **Cost.** At n = 64, where the work bound splits the batch, `qr` is 4 to
  7% slower and `ldl_factor` 5 to 7% (below). `eigh` is within 1%. `svd`
  at 64 x 64 in float32 came out 4% faster in pieces (not investigated).
- **Below n = 64** nothing is split at 4096 matrices. The +4% of `svd` and
  `lstsq` at n = 8 is M203's per-matrix sums, not pieces.

## A bound for each GPU

With M201's 2^28 units on every GPU, the pieces cost the AMD iGPU 8 to 15%
at 4096 matrices of 64 x 64 (`qr` 177 → 196 ms in float32 and 462 → 498 in
float64, `ldl_factor` 42.6 → 48.9 and 108 → 123), though it runs the whole
batch in under half a second: the bound was set for the slowest GPU here.
Each piece runs about 5 to 7% slower than the same matrices alone, on the
HD 530 too (per 1024 matrices: `ldl_factor` 103 ms alone, 110 in two pieces
of 2048; `qr` 224 and 236); neither gathering the pieces (they write into
the outputs in place) nor the eager queue's bound
(`TORCH_VK_MAX_QUEUED_MS=5000`) is the cause, and we did not find it.

So the units now scale with the GPU (`launch_work`, `work_scale`): 2^28
times its float32 lanes over 96, at least 1. Lanes are its compute units
(M201's and the eager queue's count: `vkt_compute_units`) times 64 on AMD
and 128 on NVIDIA (SMs) and Intel (Xe cores); 96 is the HD 530's 192 lanes
at about half the clock of the GPUs counted. The HD 530 (no count), Mali
GPUs and GPUs of unknown size keep 2^28; the 12-CU AMD iGPU takes 8 times,
which keeps 4096 matrices of 64 x 64 in one piece in every op, as main
does. Float64 and complex128 take at most 8 times: GPUs other than the
HD 530's kind run them at 1/16 to 1/64 of float32's rate. The other dtypes
take at most 64 times. The scale is linear in the count, so a large GPU's
would be big (an L40S's 142 SMs give 189), and no GPU larger than the AMD
iGPU has been checked against the 0.5 s a dispatch: on an NVIDIA GPU the
pieces at the cap, and whether 64 is too much or too little, are still to
be measured on the cluster, with the other NVIDIA checks pending there.
An explicit
`TORCH_VK_LU_WORK` applies as it is on every GPU (the tests set it). The LU
family (M201) and the solves (M202) take the same scale: their pieces give
each matrix the results it gets alone, so only the number of launches
changes.

On the AMD iGPU at the scaled bound, one piece of the largest batch it now
takes whole (ms for the whole op; the runtime reported no dispatch over
500 ms):

| op | float32 | float64 |
|---|---|---|
| `ldl_factor` (one kernel: one dispatch) | 24576 x 64 x 64: 313 | 12288: 392 |
| `qr` | 8192: 433 | 4096: 461 |
| `eigh` | 8192: 974 | 4096: 1303 |

`ldl_factor`'s one dispatch is the longest. Its matrices' kind does not
matter much: random indefinite ones (half their pivots 2 x 2) took 0.6 to
1.2 times as long as positive definite ones (512 matrices of 64 x 64 on the
HD 530: 52.3 → 56.5 ms in float32, 64.8 → 70.6 in float64; on the AMD
iGPU, 3072 in float32: 31.7 → 28.2).

The ops at 4096 matrices on the AMD iGPU against current main (which
splits only `lu_factor`, at n = 64, M201), ms, best of 3 alternated rounds
(each best of 5 after a warm-up):

| dtype | n | `eigh` | `svd` | `qr` | `ldl_factor` | `lstsq` | `lu_factor` |
|---|--:|---|---|---|---|---|---|
| float32 | 8 | 15.8 → 16.7 (+5%) | 7.66 → 7.67 | 8.72 → 8.74 | 2.24 → 1.55 (-31%) | 10.5 → 10.6 | 0.36 → 0.39 (+8%) |
| float32 | 32 | 115 → 115 | 108 → 106 (-2%) | 35.4 → 35.3 | 10.0 → 9.82 (-2%) | 113 → 112 | 4.64 → 4.17 (-10%) |
| float32 | 64 | 442 → 444 | 1507 → 1504 | 177 → 177 | 43.0 → 42.8 | 1515 → 1514 | 18.2 → 18.8 (+3%) |
| float64 | 8 | 53.8 → 53.5 | 56.0 → 55.2 | 34.6 → 34.4 | 2.47 → 2.18 (-12%) | 67.4 → 67.6 | 0.50 → 0.54 (+8%) |
| float64 | 32 | 353 → 352 | 429 → 428 | 77.2 → 77.0 | 16.2 → 16.0 | 442 → 441 | 9.95 → 9.08 (-9%) |
| float64 | 64 | 1254 → 1267 | 5157 → 5152 | 463 → 461 | 107 → 106 | 5209 → 5215 | 45.7 → 44.8 |

- **n = 64:** every op within 1% of main but `lu_factor` in float32 (+3%
  on the best round; its rounds overlap, 18.2 to 20.0 ms on main and 18.8
  to 19.1 here). `lu_factor` now takes 4096 matrices of 64 x 64 in one
  piece rather than four (float32) or eight (float64).
- **n = 8 and 32:** nothing is split on either side, so these run the same
  code; the differences are noise between processes. A recheck at 4096 x
  8 x 8 in float32, six alternated rounds of best of 20: `eigh` 14.9 →
  15.4 ms, `lu_factor` 0.314 → 0.327, `ldl_factor` 1.44 → 1.47, with
  rounds of `eigh` from 14.9 to 28 ms on both sides.
- **The HD 530** keeps 2^28 units, so its pieces and timings are those
  above.

## What does not change

- The LU family's and the solves' routes and results, and Cholesky's
  pieces: M200 to M202 (only how many matrices a launch takes, above).
- Where one launch and the bound take the whole batch, the ops run as before:
  `piece_matrices` returns 0.

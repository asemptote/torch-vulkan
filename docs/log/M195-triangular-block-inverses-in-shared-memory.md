# M195: Triangular block inverses in shared memory

#52, item 3. For batches of small matrices (n of 17 to 64) the launches are
few: 8 or 9 for `lu_factor` and 17 or 18 for `solve`, `inv` and `det`, at
every size. The time is in two kernels instead: the LU panel (`getrf`
PANEL, for 4 or more matrices of more than 16 rows) and the inverses of the
triangular blocks (`factor.slang`'s TRI_INV) that a triangular solve of one
block, at most 64 rows, goes through: each `solve_triangular` with one
right-hand side took 15 times as long as a product over the same matrices
on the AMD iGPU (4096 of 64 x 64, float32: 27 against 1.8 ms) and 6.5 times
on the HD 530 (82 against 12.7 ms). `solve` runs two such solves after the
LU, and `inv` the same with n right-hand sides, so at n = 64 they took
2 to 3 times as long as `lu_factor` (AMD iGPU, float32: 34, 95 and 115 ms
for `lu_factor`, `solve` and `inv`). This note is about the inverses; the
LU panel is unchanged.

## TRI_INV

TRI_INV gives each matrix a workgroup of 256 threads, and thread c forms
column c of the inverse by forward substitution (an upper block U as the
lower J U J, J reversing rows and columns),
x[i][c] = (delta_ic - sum_{m = c}^{i - 1} a[i][m] x[m][c]) / a[i][i],
reading the matrix and the column formed so far from global memory: at
most b of the 256 threads have work, and each step of a column's chain of
b^2 / 2 multiply-adds waits on a global load.

## trinv

`shaders/trinv.slang` does the same arithmetic in the same order, so the
inverses, and every result built on them, are the same bit for bit. What
changes:

- The column being formed lives in shared memory, written to the inverse
  once at the end. Each column keeps only its entries on and below the
  diagonal (the others are zero), so a block takes b (b + 1) / 2 entries,
  and the shared memory is sized per call by a specialisation constant
  (rounded up to 128 entries, so few variants are built).
- A workgroup has 64 threads, and blocks of up to 32 rows share one: 64 /
  bp blocks (bp, b's next power of two), so its threads all have a column.
- Each step loads four terms of the matrix row and of the column ahead of
  their four subtractions, which stay in order. This took a triangular
  solve of 4096 64 x 64 float32 matrices on the AMD iGPU from 20 to 10 ms
  (float64: 35 to 22); eight terms ahead gained no more.

It needs at most 16 KiB of shared memory, which every device has, except
for 64 x 64 blocks in float64 and complex64 (17 KiB) and complex128 blocks
of more than 44 rows; those need the 32 KiB feature, and complex128
64 x 64 (34 KiB) takes TRI_INV. It is used wherever `block_inverse` is:
triangular solves of one block with any number of right-hand sides, the
diagonal blocks of the blocked LU and Cholesky factorisations, and the
blocks of larger solves where M188's single launch for all of them does
not apply (`TORCH_VK_TRSM_FUSED=0`, or float64 and complex dtypes without
32 KiB of shared memory); M188's launch and `trsv` are unchanged.
`TORCH_VK_TRI_INV_SHARED=0` takes TRI_INV always.

### Which sizes

Blocks of up to 32 rows everywhere, larger ones on AMD GPUs only. On the
HD 530 trinv was as fast at 48 rows and slower at 64 (4096 64 x 64 blocks:
82 → 115 ms in float32, 149 → 267 in float64): there a workgroup of 64
threads has a single block, against TRI_INV's 256 threads, and the HD 530
keeps both its shared memory and its global memory's cache in L3, so
shared memory saves little latency. Not yet measured on other GPUs.

## Bit for bit

Against main, on both GPUs: 2872 outputs (float32, float64, complex64,
complex128; batches of 1, 3 and 300; n of 1, 2, 5, 16, 17, 31, 33, 45, 46,
63, 64, 65, 100, 130 and 200; 1, 3 and 80 right-hand sides;
`solve_triangular` in both triangles with and without unit diagonals,
`solve`, `inv`, `lu_factor`, `cholesky`) were identical, bit for bit,
NaNs included (unit-triangular complex64 solves at n = 200 overflow on
both builds alike). `test_block_inverses_in_shared_memory_match_tri_inv`
compares the two routes the same way in fresh processes, and the solve
tests also run with `TORCH_VK_TRI_INV_SHARED=0`.

## Timings

Best of 10 after 3 warm-ups, the two routes alternated by
`TORCH_VK_TRI_INV_SHARED` (TRI_INV → trinv), best of two runs each; random
A + 4I, one right-hand side; ms. `trsm L` is a lower unit-triangular solve,
`trsm U` an upper one.

AMD iGPU:

| dtype | B | n | trsm L | trsm U | solve | inv |
|--|--:|--:|--|--|--|--|
| float32 | 256 | 16 | 0.26 → 0.23 | 0.26 → 0.22 | 0.46 → 0.40 | 0.62 → 0.57 |
| float32 | 256 | 32 | 0.88 → 0.66 | 0.73 → 0.71 | 2.48 → 2.18 | 2.59 → 2.56 |
| float32 | 256 | 48 | 2.14 → 1.42 | 1.57 → 0.82 | 3.68 → 4.21 | 4.98 → 3.96 |
| float32 | 256 | 64 | 4.54 → 1.05 | 2.36 → 1.14 | 7.15 → 5.23 | 8.59 → 6.27 |
| float32 | 4096 | 16 | 1.21 → 0.91 | 1.28 → 0.98 | 4.50 → 3.80 | 8.29 → 7.36 |
| float32 | 4096 | 24 | 3.41 → 3.07 | 3.16 → 2.29 | 10.2 → 8.73 | 13.6 → 11.9 |
| float32 | 4096 | 32 | 5.25 → 4.18 | 4.69 → 3.78 | 16.3 → 14.1 | 20.1 → 18.4 |
| float32 | 4096 | 48 | 10.3 → 5.60 | 11.2 → 5.74 | 42.2 → 32.8 | 57.1 → 47.1 |
| float32 | 4096 | 64 | 26.6 → 9.74 | 27.5 → 11.6 | 95.2 → 61.4 | 115 → 81.2 |
| float64 | 256 | 16 | 0.31 → 0.26 | 0.33 → 0.26 | 0.62 → 0.51 | 1.45 → 1.34 |
| float64 | 256 | 32 | 0.97 → 0.74 | 1.06 → 0.77 | 3.29 → 2.89 | 3.06 → 2.77 |
| float64 | 256 | 48 | 1.96 → 1.60 | 1.67 → 1.46 | 5.29 → 3.80 | 7.62 → 7.04 |
| float64 | 256 | 64 | 5.89 → 1.68 | 5.67 → 1.86 | 15.4 → 7.95 | 19.6 → 11.2 |
| float64 | 4096 | 16 | 1.83 → 1.05 | 2.28 → 1.13 | 6.27 → 4.74 | 18.0 → 16.1 |
| float64 | 4096 | 24 | 3.58 → 2.26 | 4.27 → 2.76 | 17.0 → 13.7 | 30.1 → 26.7 |
| float64 | 4096 | 32 | 7.68 → 5.12 | 6.46 → 5.17 | 28.5 → 22.3 | 42.7 → 37.4 |
| float64 | 4096 | 48 | 12.5 → 8.20 | 14.2 → 9.40 | 62.4 → 53.4 | 115 → 106 |
| float64 | 4096 | 64 | 75.0 → 22.5 | 74.4 → 25.3 | 216 → 115 | 276 → 174 |

(The batches of 256 at n = 24 took 0.5 to 3 ms either way, launch-bound
and noisy.)

HD 530, at the sizes that take trinv there (up to 32 rows; 48 and 64 take
TRI_INV, as before):

| dtype | B | n | trsm L | trsm U | solve | inv |
|--|--:|--:|--|--|--|--|
| float32 | 256 | 16 | 1.68 → 1.33 | 1.83 → 1.31 | 4.86 → 4.65 | 5.07 → 4.79 |
| float32 | 256 | 24 | 2.03 → 1.64 | 2.35 → 1.96 | 7.87 → 7.36 | 8.98 → 8.56 |
| float32 | 256 | 32 | 1.68 → 1.38 | 1.93 → 1.78 | 10.8 → 10.2 | 12.1 → 11.5 |
| float32 | 4096 | 16 | 6.88 → 4.49 | 7.76 → 5.07 | 25.1 → 20.7 | 34.3 → 29.9 |
| float32 | 4096 | 24 | 12.9 → 8.73 | 14.0 → 9.58 | 108 → 99.1 | 127 → 118 |
| float32 | 4096 | 32 | 20.9 → 16.0 | 22.2 → 17.0 | 158 → 149 | 180 → 170 |
| float64 | 256 | 16 | 2.32 → 1.50 | 2.70 → 1.68 | 4.92 → 4.94 | 6.26 → 5.69 |
| float64 | 256 | 24 | 1.67 → 1.21 | 2.17 → 1.66 | 11.2 → 9.81 | 14.8 → 13.5 |
| float64 | 256 | 32 | 2.70 → 2.02 | 3.22 → 2.48 | 15.9 → 14.5 | 20.7 → 19.3 |
| float64 | 4096 | 16 | 11.3 → 5.74 | 13.8 → 6.68 | 48.5 → 36.1 | 86.1 → 73.7 |
| float64 | 4096 | 24 | 22.4 → 12.1 | 25.7 → 14.4 | 160 → 139 | 219 → 198 |
| float64 | 4096 | 32 | 37.3 → 26.5 | 42.0 → 30.6 | 239 → 217 | 319 → 296 |

On the HD 530 most of `solve`'s and `inv`'s time at these sizes is now the
LU panel (4096 of 32 x 32: 109 ms in float32, 153 in float64), which is
where the next change would go.

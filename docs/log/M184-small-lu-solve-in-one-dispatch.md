# M184: Small LU solves in one dispatch

#52, item 3. `lu_solve`, and so `solve`, `inv` and `linalg.lu_solve`,
took three steps for any size: a dispatch for the row interchanges, then
for each triangle a block inverse and a product (M21's route). For a
batch of small matrices each step is a few launches whose work is tiny,
so the launches were most of the time: on the HD 530 one 64 x 64 solve
with one right-hand side took 3.3 ms.

## One dispatch

LU_SOLVE (`shaders/factor.slang`) does all three in one workgroup per
matrix and group of right-hand sides. Each thread holds one entry of B, a
row r and a column, with b = the rows' next power of two threads per
column and 256 / b columns per workgroup; B's columns sit in shared
memory. One thread per column applies the interchanges in order, then
the forward substitution (L unit lower) makes row j final and updates the
rows below it, a barrier per row, and the backward substitution does the
same from the bottom. Every thread of a column computes x_j = y_j / u_jj,
not just row j's: per-lane float64 divisions came out infinite in partly
active SIMD threads on the UHD 620 (as in M182). The factors are read from
global memory, each entry once per workgroup.

## Which route

The block inverses' products win when many right-hand sides share one
factorisation, since each workgroup reads all of L and U for its own
columns. On the HD 530, 256 matrices of 64 x 64 in float32 took 17.2 ms
the old way against 19.4 with 16 right-hand sides (four workgroups per
matrix), and 19.6 against 72.6 with 64. LU_SOLVE takes matrices of at
most 64 rows when their right-hand sides fit in two workgroups (8 for 64
rows, 16 for 32, 32 for 16 and so on), not the adjoint solve (`adjoint=True`
in `linalg.lu_solve`), and at most 65535 matrices,
one workgroup row each: when one matrix broadcasts against more right-hand
side batches than that, the old route takes them
(`test_lu_solve_small_broadcast_batch`), its row interchanges and block
inverses in dispatches of at most 65535 workgroups (they had one
workgroup per matrix, and 70000 was over lavapipe's limit). Nor does it take
one right-hand side with at most 16 rows except on AMD GPUs (see below).
`TORCH_VK_LU_SOLVE_SMALL=0` turns it off.

LU_SOLVE substitutes rather than multiplying by the triangles' inverses,
so its results differ from the old route's in the last bits (both are
backward stable; the tests compare both with the CPU's at the usual
tolerances).

## Timings

Best of three, alternating the old route (`TORCH_VK_LU_SOLVE_SMALL=0`)
and the new; ms. `solve` includes the LU factorisation, which this
changes nothing in, and which is most of its time for 256 matrices of
64 x 64.

HD 530 (Mesa 26.0), `linalg.lu_solve`:

| matrices | size | rhs | float32, before | float32, now | float64, before | float64, now |
|--:|--|--:|--:|--:|--:|--:|
| 1 | 64 x 64 | 1 | 3.25 | 0.79 | 3.76 | 1.42 |
| 256 | 16 x 16 | 1 | 1.85 | 1.35 | 2.27 | 1.65 |
| 256 | 64 x 64 | 1 | 15.3 | 4.67 | 24.1 | 7.30 |
| 256 | 64 x 64 | 8 | 16.5 | 10.3 | 31.8 | 14.7 |
| 4096 | 8 x 8 | 1 | 8.39 | 7.26 | 11.5 | 11.2 |
| 256 | 16 x 16 | 16 | 2.60 | 1.66 | 4.72 | 2.19 |

HD 530, `linalg.solve`:

| matrices | size | rhs | float32, before | float32, now | float64, before | float64, now |
|--:|--|--:|--:|--:|--:|--:|
| 1 | 64 x 64 | 1 | 5.15 | 2.92 | 4.93 | 3.03 |
| 256 | 16 x 16 | 1 | 6.16 | 5.66 | 6.54 | 6.02 |
| 256 | 64 x 64 | 1 | 35.4 | 25.9 | 54.1 | 38.2 |
| 256 | 64 x 64 | 8 | 36.8 | 31.5 | 62.0 | 46.1 |
| 4096 | 8 x 8 | 1 | 28.8 | 28.0 | 40.7 | 40.6 |
| 256 | 16 x 16 | 16 | 5.86 | 4.54 | 8.64 | 6.28 |

AMD iGPU (Windows), `linalg.lu_solve`:

| matrices | size | rhs | float32, before | float32, now | float64, before | float64, now |
|--:|--|--:|--:|--:|--:|--:|
| 1 | 64 x 64 | 1 | 0.66 | 0.35 | 0.74 | 0.33 |
| 256 | 16 x 16 | 1 | 1.35 | 1.05 | 1.30 | 1.17 |
| 256 | 64 x 64 | 1 | 7.33 | 2.62 | 20.0 | 5.90 |
| 256 | 64 x 64 | 8 | 9.25 | 3.54 | 21.5 | 8.92 |
| 4096 | 8 x 8 | 1 | 5.75 | 5.51 | 10.3 | 9.16 |
| 256 | 16 x 16 | 16 | 2.13 | 1.75 | 5.95 | 3.92 |

AMD iGPU, `linalg.solve`:

| matrices | size | rhs | float32, before | float32, now | float64, before | float64, now |
|--:|--|--:|--:|--:|--:|--:|
| 1 | 64 x 64 | 1 | 0.80 | 0.50 | 1.03 | 0.68 |
| 256 | 16 x 16 | 1 | 0.97 | 0.86 | 2.04 | 1.57 |
| 256 | 64 x 64 | 1 | 11.7 | 5.37 | 21.4 | 10.9 |
| 256 | 64 x 64 | 8 | 13.0 | 8.39 | 26.6 | 15.6 |
| 4096 | 8 x 8 | 1 | 6.46 | 6.23 | 11.6 | 11.0 |
| 256 | 16 x 16 | 16 | 2.21 | 2.13 | 5.15 | 3.82 |

Every case gains on both GPUs: `lu_solve` by up to 4.1x on the HD 530
and 3.4x on the AMD iGPU, most for 64 x 64; 4096 matrices of 8 x 8
gain least, since there a dispatch was already spread over many
matrices.

L40S and H100 timings are pending.

## Against M195's block inverses

M195 (`trinv.slang`) made the old route's block inverses up to 3.3x
faster and left their results unchanged, bit for bit. LU_SOLVE changes the
rounding, so it is kept only where it stays clearly faster. Measured on top
of M195, best of 10 after 3 warm-ups, the two routes alternated (M195's →
LU_SOLVE), best of two runs each; random A + 4I; ms.

AMD iGPU:

| dtype | B | n | `solve`, k = 1 | k = 8 | `lu_solve`, k = 1 | k = 8 |
|--|--:|--:|--|--|--|--|
| float32 | 256 | 32 | 2.24 → 1.52 | 2.19 → 1.53 | 1.06 → 0.71 | 1.32 → 0.70 |
| float32 | 256 | 64 | 5.58 → 4.00 | 6.25 → 4.90 | 2.36 → 1.00 | 2.86 → 1.69 |
| float32 | 4096 | 16 | 3.83 → 3.10 | 7.31 → 3.30 | 2.82 → 2.21 | 4.73 → 2.45 |
| float32 | 4096 | 32 | 13.9 → 11.4 | 16.3 → 11.0 | 8.09 → 4.84 | 10.9 → 5.35 |
| float32 | 4096 | 64 | 60.7 → 41.8 | 69.1 → 51.4 | 32.7 → 11.3 | 41.0 → 20.9 |
| float64 | 256 | 64 | 9.35 → 6.83 | 10.5 → 7.05 | 5.09 → 1.31 | 7.73 → 3.22 |
| float64 | 4096 | 16 | 4.66 → 4.26 | 15.6 → 4.46 | 3.96 → 2.97 | 15.3 → 3.22 |
| float64 | 4096 | 32 | 22.1 → 18.5 | 33.3 → 20.3 | 11.5 → 6.71 | 22.8 → 8.09 |
| float64 | 4096 | 64 | 115 → 75.5 | 158 → 105 | 64.7 → 18.6 | 108 → 47.6 |

HD 530:

| dtype | B | n | `solve`, k = 1 | k = 8 | `lu_solve`, k = 1 | k = 8 |
|--|--:|--:|--|--|--|--|
| float32 | 256 | 32 | 9.99 → 8.93 | 11.4 → 9.86 | 4.17 → 2.85 | 5.02 → 3.55 |
| float32 | 256 | 64 | 35.1 → 25.8 | 36.4 → 31.3 | 15.5 → 5.31 | 16.9 → 10.8 |
| float32 | 4096 | 16 | 20.5 → 21.4 | 28.6 → 24.4 | 14.8 → 14.8 | 22.9 → 17.6 |
| float32 | 4096 | 32 | 149 → 135 | 162 → 147 | 47.6 → 30.2 | 60.3 → 42.4 |
| float32 | 4096 | 64 | 529 → 399 | 549 → 488 | 212 → 67.6 | 232 → 156 |
| float64 | 256 | 16 | 4.43 → 4.81 | 5.60 → 4.76 | 1.52 → 2.24 | 3.87 → 2.66 |
| float64 | 256 | 64 | 53.9 → 38.3 | 61.7 → 46.0 | 24.1 → 7.22 | 31.8 → 15.2 |
| float64 | 4096 | 16 | 36.0 → 43.1 | 71.7 → 48.1 | 17.4 → 23.4 | 53.0 → 28.4 |
| float64 | 4096 | 32 | 217 → 196 | 286 → 210 | 71.6 → 47.3 | 140 → 60.7 |
| float64 | 4096 | 64 | 835 → 599 | 957 → 721 | 356 → 105 | 477 → 227 |

(n = 24 and 48 fall between their neighbours; `inv`, with n right-hand
sides, mostly takes the block inverses either way, and was unchanged
except at n = 16, where 32 columns fit LU_SOLVE's two workgroups: 5.54 →
3.20 ms in float32 and 16.3 → 4.96 in float64 on the AMD iGPU, 29.9 →
29.5 and 73.6 → 51.9 on the HD 530.)

LU_SOLVE is faster in every case but one: a single right-hand side with
at most 16 rows on the HD 530, where it was as fast in float32 and slower
in float64 (4096 of 16 x 16: 17.4 → 23.4 ms). So that case keeps the
block inverses except on AMD GPUs, where LU_SOLVE was faster there too.

## Next

The LU factorisation is now most of a small `solve`: 23 ms of the 26 for
256 matrices of 64 x 64 in float32 on the HD 530. Factoring each small
matrix in one workgroup, as here, is the next step.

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
(`test_lu_solve_small_broadcast_batch`).
`TORCH_VK_LU_SOLVE_SMALL=0` turns it off.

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

## Next

The LU factorisation is now most of a small `solve`: 23 ms of the 26 for
256 matrices of 64 x 64 in float32 on the HD 530. Factoring each small
matrix in one workgroup, as here, is the next step.

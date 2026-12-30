# M196: Small LU factorisations up to 64 x 64 on AMD GPUs

#52, item 3. M185's SMALL (`getrf.slang`: the whole factorisation in one
dispatch, several matrices to a workgroup, rows in registers) takes
matrices of at most 16 rows and columns, and of at most 64 only when there
are fewer than 4 of them: for 4 or more of 48 or 64 columns PANEL was up to
2.2x faster on the HD 530. On the AMD iGPU SMALL was faster at every size
M185 tried, and after M195 the LU panel is most of a batched `solve`'s time
there (4096 of 64 x 64, float32: `lu_factor` 34 of `solve`'s 61 ms).

So on AMD GPUs (vendor 0x1002) SMALL now takes every matrix of at most
64 rows and columns, whatever the batch; other GPUs are unchanged. SMALL
picks the same pivots as PANEL and does the same arithmetic (M185), and the
results are the same bit for bit: against main, the 2872 outputs of M195's
check (`lu_factor`, `solve`, `inv`, `solve_triangular`, `cholesky`; four
dtypes; batches of 1, 3 and 300; n from 1 to 200) were identical.
`TORCH_VK_LU_SMALL=0` still takes the panels.

## Timings

AMD iGPU, best of 10 after 3 warm-ups, PANEL (`TORCH_VK_LU_SMALL=0`) →
SMALL, alternated, best of two runs each; random A + 4I, one right-hand
side; ms.

| dtype | B | n | lu_factor | solve | inv | det |
|--|--:|--:|--|--|--|--|
| float32 | 4 | 24 | 0.20 → 0.21 | 0.28 → 0.27 | 0.30 → 0.30 | 0.27 → 0.27 |
| float32 | 4 | 32 | 0.22 → 0.22 | 0.32 → 0.31 | 0.36 → 0.36 | 0.29 → 0.29 |
| float32 | 4 | 48 | 0.33 → 0.27 | 0.46 → 0.41 | 0.51 → 0.46 | 0.39 → 0.34 |
| float32 | 4 | 64 | 0.42 → 0.32 | 0.62 → 0.52 | 0.68 → 0.59 | 0.49 → 0.39 |
| float32 | 256 | 24 | 0.48 → 0.35 | 0.77 → 0.64 | 1.01 → 0.87 | 0.57 → 0.44 |
| float32 | 256 | 32 | 0.65 → 0.44 | 1.12 → 0.90 | 1.57 → 1.26 | 0.87 → 0.62 |
| float32 | 256 | 48 | 1.77 → 1.32 | 2.48 → 2.47 | 3.34 → 3.03 | 1.57 → 1.30 |
| float32 | 256 | 64 | 2.68 → 1.66 | 4.32 → 3.49 | 5.46 → 4.65 | 2.69 → 1.77 |
| float32 | 4096 | 24 | 5.27 → 2.89 | 8.76 → 6.31 | 11.7 → 9.41 | 5.11 → 3.22 |
| float32 | 4096 | 32 | 10.8 → 6.25 | 14.1 → 10.4 | 18.1 → 15.2 | 8.29 → 5.10 |
| float32 | 4096 | 48 | 18.0 → 14.6 | 32.3 → 29.5 | 46.7 → 43.7 | 18.3 → 16.2 |
| float32 | 4096 | 64 | 34.1 → 21.8 | 61.1 → 49.2 | 81.0 → 70.7 | 35.4 → 23.5 |
| float64 | 4 | 24 | 0.22 → 0.22 | 0.32 → 0.32 | 0.36 → 0.36 | 0.28 → 0.28 |
| float64 | 4 | 32 | 0.24 → 0.24 | 0.39 → 0.39 | 0.43 → 0.43 | 0.31 → 0.31 |
| float64 | 4 | 48 | 0.36 → 0.31 | 0.56 → 0.51 | 0.65 → 0.60 | 0.42 → 0.37 |
| float64 | 4 | 64 | 0.50 → 0.39 | 0.82 → 0.71 | 0.93 → 0.81 | 0.60 → 0.46 |
| float64 | 256 | 24 | 0.72 → 0.54 | 1.16 → 0.98 | 2.06 → 1.88 | 0.89 → 0.71 |
| float64 | 256 | 32 | 1.15 → 0.74 | 2.00 → 1.51 | 2.83 → 2.58 | 1.30 → 1.01 |
| float64 | 256 | 48 | 3.68 → 3.88 | 4.73 → 3.96 | 7.03 → 7.13 | 2.36 → 2.50 |
| float64 | 256 | 64 | 6.02 → 3.88 | 7.77 → 7.25 | 11.9 → 10.7 | 4.98 → 4.74 |
| float64 | 4096 | 24 | 10.2 → 6.89 | 13.6 → 10.8 | 27.0 → 24.0 | 9.45 → 6.18 |
| float64 | 4096 | 32 | 13.6 → 8.58 | 22.7 → 18.1 | 36.9 → 32.5 | 14.7 → 10.3 |
| float64 | 4096 | 48 | 32.9 → 35.4 | 54.8 → 57.4 | 107 → 110 | 33.4 → 36.1 |
| float64 | 4096 | 64 | 64.2 → 59.0 | 115 → 111 | 174 → 169 | 67.1 → 62.2 |

Complex dtypes, B = 4096, `lu_factor`: complex64 6.05
→ 3.67 (n = 24), 13.1 → 7.47 (32), 24.2 → 23.9 (48), 77.5 → 38.2 (64);
complex128 20.0 → 11.3, 34.7 → 20.1, 75.7 → 69.3, 145 → 118.

48 columns are SMALL's worst case: like 64 they take 4 threads per row of
16 entries each (the columns' next power of two), a quarter of them
padding. There, in batches of 256 and 4096, float64 and complex64 were up
to 8% slower in some of the four ops, float32 and complex128 faster; one rule for every
size and dtype keeps the route simple, and 48 is not worth a gap.

On the HD 530 nothing changes: PANEL stays faster there for 4 or more
matrices of 48 or 64 columns (M185), and a faster LU for these sizes on
that GPU would be a different kernel.

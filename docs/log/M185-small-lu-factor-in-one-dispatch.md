# M185: Small LU factorisations in one dispatch

#52, item 3. A small `lu_factor` (and so `solve`, `inv`, `det`, ...) was
already two dispatches: PANEL (M133), the whole panel on one workgroup of
256 threads per matrix reading and writing global memory at each column,
then SWAP for the interchanges. For batches of small matrices that is
256 threads on a matrix of 64 entries or fewer, most of them idle, and a
trip through global memory and a full barrier per column: on the HD 530,
4096 matrices of 8 x 8 took 22 ms.

## One dispatch, several matrices per workgroup

SMALL (`shaders/getrf.slang`) gives each row a few threads, L, which hold
its entries in registers, C each (L C = the columns' next power of two),
and puts as many matrices in a workgroup as fit: 256 / (np L), np being
the rows' next power of two. At each column the thread holding a row's
entry of that column posts it and the row's pivot candidate to shared
memory, a tree over each matrix's np rows picks the pivot, the pivot
row goes through shared memory, and every row below it is eliminated
across the whole width, as LAPACK's getf2. Rows stay where they are, with
their positions in registers as in PANEL, and go to the rows of their
final positions when written back, so there is no SWAP. The pivots, the
tie-break (the lowest position) and the arithmetic are PANEL's, so the
pivots match LAPACK's.

C is a specialisation constant, so that the registers are only as many
as needed. Fewer threads per matrix and more matrices per workgroup were
faster on both GPUs, so C is 8 (or the width, if smaller), and more only
where 256 threads need it: 16 for 64 x 64. A version with 4 threads per
row at every size (C = 16 throughout) was slower than PANEL for 32
columns on the HD 530.

## Which route

On the HD 530, C = 16 is slower than PANEL for 4 or more matrices of
48 or 64 columns (64 matrices of 64 x 64: 13.2 ms against 6.4; 256: 50
against 23), though faster for a single one, and from 17 to 32 columns it
was faster or slower by up to 1.5x depending on the dtype and batch. On
the AMD iGPU SMALL was faster at every size tried (256 of 64 x 64: 3.2
against 4.7 ms). SMALL takes matrices of at most 16 rows and columns,
and of at most 64 when there are fewer than 4 (where PANEL's 256 threads
had only one matrix's work in either case); the panels take the rest.
`TORCH_VK_LU_SMALL=0` turns it off.

## Timings

`linalg.lu_factor`, best of three, alternating the panels
(`TORCH_VK_LU_SMALL=0`) and SMALL; ms, read back by the pivots.

| matrices | size | HD 530 f32 | HD 530 f64 | AMD iGPU f32 | AMD iGPU f64 |
|--:|--|--|--|--|--|
| 1 | 64 x 64 | 2.36 → 2.18 | 2.94 → 2.43 | 0.43 → 0.34 | 0.51 → 0.40 |
| 3 | 64 x 64 | 2.40 → 2.20 | 2.95 → 2.46 | 0.47 → 0.36 | 0.54 → 0.41 |
| 2 | 32 x 32 | 0.90 → 1.07 | 1.19 → 1.12 | 0.25 → 0.25 | 0.27 → 0.27 |
| 1 | 16 x 16 | 0.61 → 0.66 | 0.78 → 0.69 | 0.20 → 0.20 | 0.21 → 0.20 |
| 16 | 16 x 16 | 0.99 → 0.71 | 1.23 → 0.73 | 0.23 → 0.23 | 0.24 → 0.24 |
| 256 | 16 x 16 | 5.47 → 2.12 | 5.67 → 3.64 | 0.71 → 0.60 | 0.82 → 0.61 |
| 1024 | 16 x 16 | 12.1 → 2.41 | 16.9 → 5.67 | 2.13 → 1.72 | 2.98 → 2.15 |
| 256 | 8 x 8 | 1.58 → 0.28 | 2.17 → 0.41 | 0.43 → 0.40 | 0.50 → 0.39 |
| 4096 | 8 x 8 | 21.7 → 1.48 | 30.5 → 4.06 | 4.33 → 3.26 | 5.32 → 3.44 |
| 4096 | 4 x 4 | 10.4 → 0.62 | 14.6 → 0.78 | 2.17 → 1.51 | 2.69 → 1.60 |

On the HD 530 batches of small matrices gain 1.4x to 17x; on the AMD iGPU,
where PANEL was already quick, up to 1.7x. A single 16 x 16 or two
32 x 32 in float32 on the HD 530 are within 20% either way.

L40S and H100 timings are pending.

## Next

For 4 or more matrices of 17 to 64 columns the panels stay. Holding a
64 x 64 matrix in shared memory rather than registers would need 32 KiB
in float64 (64 in complex128), more than some GPUs give a workgroup.

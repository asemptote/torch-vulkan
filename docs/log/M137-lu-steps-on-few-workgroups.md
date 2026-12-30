# M137: LU STEPs on few workgroups

#52. Panels too tall for PANEL (M133) take a dispatch per column: START,
then a STEP per column (`shaders/getrf.slang`). A STEP ran a workgroup per
32 rows, and every one of those workgroups reduced every workgroup's
candidate for the pivot. On the HD 530 a STEP's time grew with the rows,
whatever the panel's width: a 16384-row panel took 0.94 ms a column at 8
columns and 0.99 ms at 64, so it was not the elimination's memory traffic
but the number of workgroups, each with its two reductions.

## Chunks

START and STEP now take `chunks` chunks of 32 rows per workgroup, on at most
`lu_groups()` workgroups per matrix. A thread keeps its lane of a row in each
chunk in turn: the pivot is reduced once per workgroup as before, then each
chunk's row is eliminated and lane 0 keeps the best candidate for the next
column over its chunks, and the workgroup reduces those 32 candidates once.
The pivots, `info` and the factors are unchanged (each comparison is the
same total order: larger |a|, then the lower position, NaN first), and the
tests that check LAPACK's pivots pass with one, two, three or seven
workgroups.

How many is best differed. On the HD 530 it was about 8 workgroups in all,
whatever the batch: a 4096 x 64 panel took 15.3 ms on 128 workgroups and
6.0 ms on 8, and four 1024 x 1024 matrices were fastest at 2 each. On the
AMD iGPU (12 compute units) one 2048 x 2048 matrix was fastest at 8 to 16
(144 ms on 64, 91 ms on 16), but tall panels lost a little and a batch of
16 tall panels lost a lot (30.5 ms unlimited, 42.7 ms at 16 each, 58 ms at
1). So the limit is the device's compute units, at least 16, for fewer than
4 matrices and none for more where the count is known; where it is not
(the HD 530 reports none) it is 8 shared by the batch, at least 1 each.
`TORCH_VK_LU_GROUPS=n` sets n per matrix. The L40S and the other large GPUs
keep a workgroup per 32 rows up to their unit count's worth (4544 rows on
the L40S); they were not measured.

## Measurements

`lu_factor`, ms, the limit off (`TORCH_VK_LU_GROUPS=1000000`, the old
workgroup per 32 rows) against the default.

Intel HD 530, the better of two runs alternating the two:

| matrices | size | float32, before | float32, default | float64, before | float64, default |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 5.02 | 4.62 | 5.98 | 3.97 |
| 1 | 4096 x 64 | 15.3 | 5.96 | 19.2 | 9.24 |
| 1 | 16384 x 64 | 62.3 | 19.7 | 79.5 | 32.2 |
| 1 | 512 x 512 | 18.8 | 17 | 26.2 | 24.2 |
| 1 | 1024 x 1024 | 57.9 | 45.1 | 96.8 | 81.8 |
| 1 | 2048 x 2048 | 240 | 175 | 485 | 409 |
| 16 | 4096 x 64 | 221 | 76.2 | 284 | 129 |
| 4 | 1024 x 1024 | 168 | 107 | 315 | 244 |
| 2 | 1024 x 1024 | 94.2 | 64.6 | 170 | 135 |

AMD integrated GPU (Radeon Graphics, Windows), the same:

| matrices | size | float32, before | float32, default | float64, before | float64, default |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 0.968 | 1.02 | 1.58 | 1.6 |
| 1 | 4096 x 64 | 3.03 | 2.99 | 5.66 | 5.33 |
| 1 | 16384 x 64 | 9.31 | 10.2 | 21.4 | 22.7 |
| 1 | 512 x 512 | 8.35 | 8.37 | 10.7 | 10.5 |
| 1 | 1024 x 1024 | 25.5 | 25.7 | 40.5 | 36.7 |
| 1 | 2048 x 2048 | 145 | 90.8 | 304 | 197 |
| 16 | 4096 x 64 | 30.4 | 30.3 | 67.1 | 67.2 |
| 4 | 1024 x 1024 | 87 | 87 | 181 | 182 |
| 2 | 1024 x 1024 | 46.4 | 43 | 95.8 | 73.8 |

The HD 530 gains everywhere, up to 3.2 times on tall panels and 1.3 to 1.6
times on square matrices. On the AMD iGPU one or two large square matrices
gain 1.1 to 1.6 times; a single tall panel of 16384 rows is up to 10% slower
(about 1 ms), and batches of four or more are unchanged.

## Tried: several pivots per dispatch

The note to M133 proposed making two to four pivot decisions in a dispatch,
every workgroup computing the next columns of every row itself. With few
workgroups that redundant work is small, so it was tried (an op `STEPS`):
the first pivot from the candidates, each later one from a scan of every
row's next column after the earlier steps, the pivot rows in shared memory,
and the multipliers and pivot rows written by the next dispatch (other
workgroups still read them in this one). It gave LAPACK's pivots exactly,
but on the HD 530 it was slower than a STEP per column: each scan reads a
cache line of every row in every workgroup, about 280 µs a scan at 16384
rows (45 µs at 1024), more than the dispatch it saves. Without pivoting
(no scans) four steps a dispatch were 2.4 times faster, so the dispatches
themselves do cost; a cheaper way to the later pivots would be needed.

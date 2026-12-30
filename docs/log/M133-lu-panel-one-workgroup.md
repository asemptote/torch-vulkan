# M133: Short LU panels on one workgroup

#52, item 1. `lu_factor` factors each 64-column panel with a dispatch per
column (M30, `shaders/getrf.slang`): START, 64 STEPs and SWAP, because each
column's pivot is a maximum over every row of the panel and the panel's rows
are spread over many workgroups. For short panels those 66 dispatches are
most of the time: on the HD 530 a dispatch with its barrier costs tens of
microseconds, and a 128 x 128 matrix (two panels) took 9 ms.

## PANEL

A new op, `GETRF_PANEL`, runs the same STEPs in a loop on one workgroup per
matrix, with workgroup barriers where the dispatches were. The workgroup
keeps STEP's layout (32 rows at a time, 8 lanes along each row) and takes
the panel's rows in up to 8 chunks of 32, so panels of up to 256 rows. Row
positions (where LAPACK's interchanges would have put each row) live in
shared memory instead of the double-buffered global array, and the pivot is
the best of the workgroup's candidates, compared as STEP compares them
(largest |a| as izamax measures it, then the lowest position, NaN first).
So the pivots, `info` and the factors are the column-per-dispatch route's,
and LAPACK's. SWAP then applies the panel's interchanges as before.

Every thread reads its rows' entries in the pivot column before the pivot
search, because lane 0 of each row overwrites that entry with the
multiplier: within one workgroup, a lane that read it later would read the
multiplier.

## When

One workgroup per matrix is less parallel than STEP's workgroup per 32
rows. On the HD 530 a single matrix's panels of more than 128 rows were
faster with the dispatches (n = 512: 18.7 against 20.6 ms with PANEL for
every panel of up to 256 rows), and batches of matrices fill the GPU
either way. So PANEL takes panels of at most 128 rows, or 256 with four or
more matrices (`TORCH_VK_LU_PANEL_ROWS=n` lowers the limit; 0 turns PANEL
off).

## Measurements

Intel HD 530, `lu_factor`, ms, `TORCH_VK_LU_PANEL_ROWS=0` against the
default:

| matrices | n | float32, before | float32, PANEL | float64, before | float64, PANEL |
|--:|--:|--:|--:|--:|--:|
| 1 | 64 | 2.99 | 2.10 | 3.28 | 3.60 |
| 1 | 128 | 9.33 | 3.63 | 5.85 | 5.40 |
| 1 | 256 | 7.73 | 6.92 | 9.95 | 10.2 |
| 1 | 1024 | 60.2 | 60.3 | 101 | 102 |
| 100 | 64 | 15.8 | 9.49 | 20.7 | 13.6 |
| 64 | 128 | 34.5 | 19.8 | 49.9 | 33.4 |
| 16 | 256 | 34.4 | 19.0 | 52.7 | 35.1 |
| 1000 | 32 | 32.7 | 27.1 | 43.6 | 37.8 |
| 10000 | 8 | 65.2 | 51.9 | 89.8 | 72.9 |

AMD integrated GPU (Radeon Graphics, Windows), the same, the better of
two runs alternating the two routes:

| matrices | n | float32, before | float32, PANEL | float64, before | float64, PANEL |
|--:|--:|--:|--:|--:|--:|
| 1 | 64 | 0.415 | 0.418 | 0.472 | 0.506 |
| 1 | 128 | 1.07 | 1.15 | 1.37 | 1.48 |
| 1 | 256 | 3.13 | 3.11 | 3.67 | 3.81 |
| 1 | 1024 | 25.3 | 25.4 | 35.9 | 36.6 |
| 100 | 64 | 3.04 | 1.33 | 5.62 | 2.15 |
| 64 | 128 | 11.4 | 12.6 | 23.8 | 22.5 |
| 16 | 256 | 19.9 | 12.6 | 23.6 | 16.3 |
| 1000 | 32 | 4.57 | 2.11 | 6.60 | 4.72 |
| 10000 | 8 | 4.85 | 3.04 | 5.97 | 5.37 |

The AMD GPU's dispatches are cheap, so a single small matrix gains nothing
there and its 128-row panel is up to 8% slower on one workgroup; 64
float32 matrices of 128 are 10% slower, where 256 workgroups per STEP fill
this GPU better than 64. Batches of short panels are 1.4 to 2.6 times
faster on both GPUs. A per-device limit could recover the AMD cases; it is
not worth a second switch while they are under 0.1 ms or 10%.

## Left

Tall panels still take a dispatch per column: 64 pivot decisions per panel,
each a maximum over every row, and on the L40S the dispatches are about 19
of `lu_factor`'s 24 ms at n = 4096. Partial pivoting fixes those 64
decisions in order (tournament pivoting would change the pivots from
LAPACK's). A STEP could make two or four decisions instead of one if every
workgroup computed the next columns of every row itself (a few columns of
reads per workgroup, about 2 MB of L2 reads per dispatch at n = 4096),
halving or quartering the dispatches.

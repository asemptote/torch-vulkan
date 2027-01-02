# M226: eig's reduction by columns, its sums spread over workgroups

#52, after M225. With the multishift QR and early deflation (M224, M225),
M222's Hessenberg reduction by columns became a large part of `eig`'s time:
traced at 1024 rows, 52% (float32) and 41% (float64) on the AMD iGPU and
46% and 33% on the HD 530, most of it RIGHT (75 to 88%).

## Where the reduction's time went

Each column step k is three dispatches: REFLECT (the reflector, a
workgroup a matrix), LEFT (H <- P^H H, a thread a column) and RIGHT
(H <- H P and Z <- Z P, a thread a row of H or Z). At 1024 rows RIGHT is
2n = 2048 threads, 8 workgroups, each thread walking its own row: the
reads of a warp are n elements apart. LEFT is n - k threads, 1 to 4
workgroups. On the AMD iGPU RIGHT moved about 8 MB a call in 2.35 ms
(float32), about 3.6 GB/s: the steps are short of parallelism, not of
bandwidth. A blocked reduction (`gehrd`'s panels and products) would cut
the bytes moved, but the bytes are not what costs.

## The spread kernels

LEFT_SPREAD and RIGHT_SPREAD (`eig.slang`, ops 11 and 12) do LEFT's and
RIGHT's arithmetic with each sum spread over lanes of a workgroup:

- LEFT_SPREAD: a workgroup takes 16 columns; 16 lanes a column, each
  summing every 16th row of v^H H[:, j]; the 16 partial sums added by a
  tree in shared memory; the same lanes then update the column.
  (n - k - 1) / 16 workgroups a step.
- RIGHT_SPREAD: a workgroup takes 8 rows of H or Z; 32 lanes a row, each
  summing every 32nd column of H[i, :] v, so a warp's reads are
  consecutive; a tree over the 32; the same lanes update the row.
  2n / 8 workgroups a step.

No sum crosses workgroups and each tree's order is fixed, so a result does
not depend on how workgroups are scheduled: two processes give the same
bits (`test_eig_spread_repeatable`). The order differs from LEFT's and
RIGHT's one-thread sums, so the two routes round differently; whole and
pieces agree by either (`test_factorisations_in_pieces_match`).
`TORCH_VK_EIG_SPREAD=0` keeps M222's kernels; by default the spread ones
wherever the reduction is by columns (from 256 rows), as eig was faster
with them at every size measured (256 to 1024 rows) on both GPUs.

The lane counts matter little: 2, 4, 8 or 16 lanes a column for
LEFT_SPREAD and 16, 32 or 64 a row for RIGHT_SPREAD changed the reduction
by under 10% at 1024 rows on either GPU (traced), except 2 lanes a column
(slower on both), so 16 and 32.

## Timings

AMD iGPU, traced (each launch waited for, after a warm-up eig), the
reduction's kernels (REFLECT + LEFT + RIGHT, ms), M222's → spread:

| n | float32 | float64 |
|--:|---|---|
| 512 | 634 → 211 (3.0x) | 746 → 261 (2.9x) |
| 1024 | 3060 → 836 (3.7x) | 6841 → 1514 (4.5x) |

eig's traced total at 1024 rows: 5881 → 3744 ms (float32), 16597 → 11197
(float64); the reduction is now 22% and 14% of it.

`eig`, one matrix, ms, best of 3 after a warm-up (2 at 1024), two rounds,
the machine otherwise idle (quiet mode), M222's → spread:

| B | n | float32 | float64 |
|--:|--:|---|---|
| 1 | 256 | 638 → 523, 654 → 535 | 1398 → 1282, 1405 → 1307 |
| 4 | 256 | 771 → 655, 755 → 640 | 1651 → 1533, 1648 → 1534 |
| 1 | 384 | 1738 → 1523, 1752 → 1527 | 3724 → 3456, 3732 → 3459 |
| 1 | 512 | 1118 → 684, 1111 → 652 | 2874 → 2285, 2905 → 2313 |
| 1 | 1024 | 4541 → 2633, 4560 → 2559 | 13974 → 9522, 13953 → 9520 |

(384 rows is still the single-shift QR, hence slower than 512.)

HD 530, the same runs (the lab machine's one-minute load under 4 before
each, recorded; 0.3 to 2.6):

| n | float32 | float64 |
|--:|---|---|
| 512 | 2472 → 1242 (2.0x) | 2823 → 1743 (1.6x) |
| 1024 | 10547 → 5197 (2.0x) | 11053 → 6996 (1.6x) |

eig's traced total at 1024 rows: 22217 → 17604 ms (float32), 34205 →
31156 (float64); the reduction is now 30% and 22% of it. On the HD 530
RIGHT_SPREAD is 2.9 and 2.1 times RIGHT, but LEFT_SPREAD is slower than
LEFT at 1024 rows (1476 against 929 ms, float32; 1914 against 1345,
float64), though faster at 512 (381 against 521 ms, float32), and
REFLECT, unchanged, takes longer after the spread kernels (577 against 375
ms at 1024, float32): the two patterns leave the shared cache in
different states. Fewer lanes a column did not bring LEFT_SPREAD back to
LEFT's time.

| B | n | float32 | float64 |
|--:|--:|---|---|
| 1 | 256 | 526 → 503, 526 → 483 | 1139 → 1092, 1125 → 1101 |
| 4 | 256 | 983 → 743, 973 → 739 | 3206 → 2745, 3143 → 2866 |
| 1 | 384 | 1252 → 1185, 1236 → 1186 | 2810 → 2607, 2772 → 2597 |
| 1 | 512 | 2217 → 1802, 2498 → 1833 | 4628 → 3882, 4601 → 4250 |
| 1 | 1024 | 13626 → 6085, 13637 → 6085 | 23856 → 17415, 23799 → 17334 |

## Longest dispatches

The spread kernels' longest dispatch at 1024 rows is under 1 ms (float32)
and 2.3 ms (float64) on the AMD iGPU (RIGHT's was 5.6 and 11 ms), and
5.7 and 11 ms on the HD 530 (RIGHT's 25 and 33 ms).
eig's longest is still M223's back substitution (38 and 58 ms on the AMD
iGPU at 1024 rows, 56 and 83 ms on the HD 530, where a float64 product
also takes 84 ms). The runtime's 500 ms warning did not appear.

## Accuracy

Against the CPU (eigenvalues to the nearest CPU one, and |A V - V W|, over
|A| n eps; random matrices), M222's → spread, AMD iGPU:

| n | float32 | float64 |
|--:|---|---|
| 512 | 8.64, 1.03 → 8.99, 1.08 | 0.89, 0.092 → 0.88, 0.104 |
| 1024 | 10.5, 1.03 → 10.5, 1.02 | 0.74, 0.070 → 0.69, 0.069 |

HD 530, spread, 512 rows: float32 4.88 and 0.61, float64 3.09 and 0.35
(M225's 4.9 and 0.57, 2.9 and 0.35). Tests: `test_eig or pieces` 64
passed on the HD 530 and the AMD iGPU, 62 of `test_eig` on lavapipe with
validation.

## Left for later

- A blocked reduction (`gehrd`: `lahr2` panels and products): not taken
  for now, with the reduction at 14 to 30% of eig's time at 1024 rows.
- LEFT_SPREAD on the HD 530 at 1024 rows, slower than LEFT there.

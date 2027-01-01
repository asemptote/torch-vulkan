# M224: eig's QR iteration by chains of shifts

#52, after M222 and M223. With the reduction by columns and the
eigenvectors by blocks of rows, eig's time at 512 rows and more is its QR
iteration: single Wilkinson shifts, a sweep of Givens rotations at a time,
on one workgroup a matrix (`eig.slang`'s QR, 8 sweeps a dispatch and the
host's check after each). Each rotation updates two rows and two columns
of H and Z, O(n) on one workgroup with two barriers, and there are about
n^2 of them: 26 s of eig's 30 s at 1024 rows in float32 on the HD 530.

## Chains of small bulges

The multishift QR (Braman, Byers and Mathias; LAPACK's `zlaqr5`) with
2 x 2 rotations, one matrix at a time, from the host:

- **SCAN** (one lane) deflates from the bottom, as QR does, and finds the
  bottom unreduced block [l, hi]; the host reads it once a pass.
- **Shifts:** the eigenvalues of the block's trailing m x m, by QR on a copy
  (4 m sweeps a dispatch), largest first, as `zlaqr0` sorts them. After
  six passes without deflation, ad hoc shifts (a diagonal entry plus 3/4
  of its subdiagonal's size).
- **CHASE** (one workgroup) moves a chain of m single-shift bulges, two
  rows apart, down a window of 4 m + 4 rows. At each time step every
  bulge's rotation runs at once: bulges two rows apart touch disjoint rows
  and columns, and a rotation's left and right parts commute with the
  others', so this is the same similarity as m sweeps one after another
  (in exact arithmetic), with three barriers a step instead of two a
  rotation. The rotations update only the window and are accumulated into
  U.
- **APPLY** (over workgroups) applies U to the rest: H's rows of the
  window right of it (U^H R), its columns above it (A U), and Z's columns
  (Z U), a workgroup a tile of 16 (complex128: 8) columns or rows held in
  shared memory, a lane 8 (complex128: 2) outputs. The tile is sized for
  the largest window, 132 rows at 32 shifts: 16.5 KiB, so eig's kernel
  (with QR's and CHASE's arrays) needs about 20 KiB of shared memory.
  Devices with less than 32 KiB take a variant with half the tile (8 and 4
  columns; 8.25 KiB), within the 16 KiB every Vulkan device has.
- Blocks under 48 rows take QR's single shifts, as before.

So the O(n) part of each rotation moves to APPLY's products over the whole
GPU, and no dispatch grows with n beyond APPLY's tiles: CHASE's is a
window's, the shifts' QR an m x m block's.

Shifts: m = min(32, N / 4, max(N / 16, 4)), even, for a block of N rows
(`TORCH_VK_EIG_SHIFTS` lowers the cap; 32 at most, for the tile). The results are not the single-shift
QR's bits (other shifts, other rotations); they agree with the CPU's to
the same accuracy (below).

## Which route

The multishift QR takes one matrix at a time (its windows and passes are
each matrix's own), where the single-shift QR takes a whole batch at once.
HD 530, ms, the routes alternating (one round; f5303ec):

| B x n | float32 single → multi | float64 single → multi |
|---|---|---|
| 1 x 128 | 158 → 308 | 306 → 501 |
| 1 x 192 | 265 → 514 | 632 → 725 |
| 1 x 256 | 531 → 690 | 1144 → 1074 |
| 4 x 256 | 1175 → 2549 | 2889 → 4277 |
| 1 x 384 | 1243 → 1121 | 2720 → 2449 |
| 4 x 384 | 2912 → 4382 | 6905 → 8662 |
| 4 x 512 | 11104 → 8212 | 21005 → 19298 |

The choice is by size alone, so that a matrix's results are those it gets
alone (M206): the multishift QR from 512 rows. At 384 rows it is 10%
faster for one matrix but 25 to 50% slower for four. `TORCH_VK_EIG_MULTISHIFT`
forces either route.

## Timings

`eig`, one matrix, HD 530, ms, single shifts → chains, the routes
alternating:

| n | float32 | float64 |
|--:|---|---|
| 512 | 3329 → 2351 | 6336 → 4890 |
| 1024 | 26024 → 14405 | 45158 → 30322 |

(float32 at f5303ec's predecessor a5a64c7, the same float32 kernels;
float64 at f5303ec. An earlier APPLY with a lane 8 outputs in float64 too
took 8781 and 45562 ms: more registers than the HD 530's float64 can hold
well.)

Each kernel's longest dispatch at 1024 rows (each launch waited for): APPLY
13 ms (float32) and 19 ms (float64), CHASE 7 and 5 ms, QR (the shifts'
block and the small blocks' sweeps) 55 and 70 ms. eig's longest is still
M223's back substitution, 68 and 94 ms. The runtime's 500 ms warning did
not appear.

AMD iGPU (the tile within its 32 KiB of shared memory), the same runs,
two rounds, the machine otherwise idle (no builds; its CPU 0 to 17% busy):

| n | float32 | float64 |
|--:|---|---|
| 512 | 3893 → 1301, 3875 → 1286 | 7847 → 2801, 7827 → 2712 |
| 1024 | 27765 → 6625, 27655 → 6422 | 90438 → 17191, 90520 → 17194 |

Three times as fast at 512 rows, four to five times at 1024: the AMD
iGPU's single-shift sweeps are slower than the HD 530's in float64 (one
workgroup a matrix), its APPLY faster. Longest dispatches at 1024 rows
there: APPLY 0.7 and 4.1 ms, CHASE 3.7 and 6.0 ms, QR 86 and 113 ms (eig's
longest there), the back substitution 43 and 61 ms.

Accuracy against the CPU (eigenvalues to the nearest CPU one, and
|A V - V W|, over |A| n eps; random matrices): about the same by either
route, e.g. at 512 rows in float32 6.8 and 0.88 by chains against 5.7 and
0.66 by single shifts, in float64 3.9 and 0.46 against 2.9 and 0.42.

## Where the time goes

At 1024 rows (each launch waited for, which adds host time) APPLY takes
about a third of eig's time in float32 and half in float64, the reduction
by columns (M222's RIGHT) a quarter, CHASE a seventh. A pass deflates
little without early deflation: at 512 rows, about four passes of 32
shifts for each 30 or so eigenvalues, so about seven shifts an eigenvalue.

## Left for later

- Aggressive early deflation (`zlaqr3`), the next item: a pass's
  converged eigenvalues found in a window at the bottom, so fewer passes
  (and windows) each.
- APPLY at a better share of the GPU's throughput (about 22 GFLOP/s
  before its lanes took several outputs each).
- A blocked Hessenberg reduction (`gehrd`), now a quarter of the time at
  1024 rows.
- The multishift QR for batches (the passes of several matrices at once).

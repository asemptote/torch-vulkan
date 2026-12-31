# M221: Blocked ldl_factor

#52. `ldl_factor` ran one kernel (`factor` LDL, as LAPACK's `sytf2`): one
workgroup a matrix walks all its columns, Bunch-Kaufman pivoting and the
rank-1 or rank-2 update of the trailing matrix at each step. A matrix's
O(n^3) work is one workgroup's, in one dispatch: one 1024 x 1024 matrix took
about 580 ms in float32 and 690 ms in float64 on the HD 530, past the
runtime's 500 ms warning, and one 2048 x 2048 matrix would take several
seconds. M220 made the solve blocked; this does the factorisation.

## The blocked factorisation

From 256 rows up, `ldl_factor` now takes LAPACK's `sytrf` form, lower
(`ldl_factor_blocked`), a panel of 32 columns at a time:

1. `factor` LDL_PANEL factors the panel's columns, one workgroup a matrix,
   as `lasyf` does. Each column is first brought up to date against the
   panel's earlier columns (the trailing matrix's updates are delayed), then
   its pivot is chosen by LDL's rule: the largest off-diagonal magnitude in
   the column (a parallel search, the first of equal maxima as LDL's scan)
   and, where needed, in column imax (also brought up to date). The
   interchanges are applied to the matrix as LDL applies them and to the
   panel's working copies. The panel keeps its columns twice, unscaled (X,
   L times D) and scaled (L), as `lasyf`'s W and A.
2. The trailing matrix (rows and columns past the panel) less X L^T (X L^H
   for Hermitian factors), by the matrix products (`baddbmm`), its lower
   triangle only, in strips of columns (below).

A 2 x 2 pivot at a panel's last column cannot be finished inside the panel,
since its second column belongs to the next. As `lasyf` returns kb = nb - 1
there, the panel leaves that column up to date in the matrix with its pivot
not yet chosen, and the next panel starts one column early.

The factors are written as LDL's (`LD` lower, the pivots in LAPACK's form),
so `ldl_solve` and the CPU read them as before. `TORCH_VK_LDL_BLOCKED`,
M220's switch, now covers both: `=0` keeps LDL and LDL_SOLVE for every size
and `=1` takes the blocked factorisation and solve for every size.

## Pivots

The pivots follow LDL's rule on the same values, but each value is the sum
of the same terms added in another order (the panel's delayed updates, then
the products). Where two candidates' magnitudes tie to the last bits, or
the |a_kk| >= alpha |a_rk| test is that close, the blocked route can pick
another pivot than LDL. Both are valid Bunch-Kaufman factorisations of the
matrix: the same relationship LAPACK's `sytrf` has to `sytf2`. The CPU
reference (`torch.linalg.ldl_factor` on the CPU) calls `sytrf`, which is
blocked itself above its block size (64 in reference LAPACK and OpenBLAS),
so for large matrices the blocked route groups its additions more as the
CPU does than LDL did.

On matrices without such near ties the pivots are the CPU's: in 48 cases
(every dtype, symmetric and Hermitian, 3 x 5 to 1 x 300, many 2 x 2 blocks
and panel edges) with the blocked route forced, every pivot equalled the
CPU's on both GPUs. The new test (`test_ldl_factor_blocked`) checks the
same on 8 matrices of 300 rows, one of them singular (info as the CPU's),
with a 2 x 2 pivot over a panel's edge.

## Accuracy

Residuals |A X - B| / (|A| |X| n eps) (max norms) through `ldl_solve` on
the CPU from the factors, worst of each dtype over those 48 cases, LDL →
blocked:

| dtype | HD 530 | AMD iGPU |
|---|--:|--:|
| float32 | 0.21 → 0.23 | 0.28 → 0.35 |
| float64 | 0.34 → 0.22 | 0.28 → 0.30 |
| complex64 | 0.73 → 0.90 | 0.84 → 1.02 |
| complex128 | 0.87 → 0.73 | 0.89 → 1.09 |

The same size of error either way, about one n eps. (The right-hand sides
are not seeded, so the worst case moves a little from run to run. The AMD
iGPU's column is of this branch's last commit, with the strips.)

## The trailing update

The update first took the whole trailing square (one `baddbmm`, the upper
triangle computed and thrown away). On the HD 530 that product was 30 to
62% of the factorisation's time (1024 rows, float32, to 2048 rows,
float64). Taking the lower triangle in strips of columns, each with the
rows from its first down (m / 128 strips, 1 to 8), does 1/2 + 1/(2 strips)
of the square's work, still with the existing products and no new kernel:
on the HD 530 one 2048 x 2048 matrix went from 576 to 439 ms in float64
and 297 to 261 ms in float32, four 1024 x 1024 matrices from 287 to 229 ms
in float64.

## Timings

`ldl_factor_ex` on random symmetric matrices, ms, best of 5 after a
warm-up (3 from 1024 rows), best of 2 rounds, LDL → blocked. The HD 530's
run is of this branch's last commit; the AMD iGPU's, of an earlier one
with the same kernels but the trailing update as one square (below). LDL was not
run from 1024 rows: on the HD 530 it takes 580 ms and more there (above),
and on the AMD iGPU an estimate from 512 rows (56 ms, times 8) gives about
450 ms, near the 500 ms limit for one dispatch.

HD 530:

| B | n | float32 | float64 |
|--:|--:|---|---|
| 256 | 64 | 28.3 → 36.5 | 34.5 → 47.5 |
| 1 | 128 | 4.23 → 3.11 | 4.83 → 3.86 |
| 16 | 128 | 8.52 → 6.86 | 10.7 → 9.15 |
| 256 | 128 | 118 → 88.8 | 153 → 122 |
| 1 | 256 | 16.3 → 5.66 | 18.8 → 7.65 |
| 16 | 256 | 44.5 → 20.5 | 54.0 → 31.7 |
| 64 | 256 | 170 → 75.4 | 225 → 118 |
| 1 | 512 | 94.1 → 16.6 | 115 → 23.3 |
| 8 | 512 | 140 → 44.4 | 182 → 77.5 |
| 1 | 1024 | - → 61.8 | - → 93.5 |
| 4 | 1024 | - → 134 | - → 228 |
| 1 | 2048 | - → 259 | - → 440 |

AMD iGPU (before the strips; the rerun with them is pending, below):

| B | n | float32 | float64 |
|--:|--:|---|---|
| 256 | 64 | 3.82 → 6.14 | 7.44 → 8.73 |
| 1 | 128 | 2.21 → 1.12 | 2.65 → 1.47 |
| 16 | 128 | 3.17 → 2.05 | 5.07 → 3.21 |
| 256 | 128 | 38.3 → 32.6 | 62.5 → 76.6 |
| 1 | 256 | 8.63 → 2.92 | 10.4 → 3.48 |
| 16 | 256 | 19.4 → 10.8 | 24.9 → 17.3 |
| 64 | 256 | 90.4 → 71.3 | 105 → 98.9 |
| 1 | 512 | 56.1 → 8.16 | 63.4 → 11.4 |
| 8 | 512 | 88.6 → 25.4 | 111 → 45.2 |
| 1 | 1024 | - → 29.6 | - → 46.6 |
| 4 | 1024 | - → 63.2 | - → 144 |
| 1 | 2048 | - → 132 | - → 318 |

At 64 rows LDL is faster on both GPUs (up to 1.6 times): a panel's
dispatches and products are fixed costs against LDL's one kernel. At 128
rows the blocked route is ahead in most cases but behind for 256 matrices
in float64 on the AMD iGPU (76.6 against 62.5 ms). From 256 rows it is
faster for every batch on both GPUs: 1.06 to 3.0 times at 256 rows and 2.3
to 6.9 times at 512. Hence the threshold of 256 rows, M220's, with no rule
for the batch size: the one switch serves both.

No dispatch in the runs above took more than 500 ms (no runtime warning).

## A void run on the AMD iGPU

One AMD iGPU run is void and none of its numbers are used here. Its build
was meant to be this branch but was not: two trees shared one cargo target
directory, and cargo, seeing this tree's sources older than the other
tree's last build, kept the other tree's compiled code (the "build" took 6 s,
against 6 minutes for a real one). The run, with `TORCH_VK_LDL_BLOCKED=1`,
so took LDL's single kernel at 1024 rows, which had been ruled out by
estimate: four 1024 x 1024 matrices in one dispatch took 676 ms in float32,
and the device was lost (it recovered); later series took 751 to 1171 ms.
Since then each tree builds in its own target directory, each build is
checked to be the tree's own before any run, and every result records its
build's commit and time. With the GPU cleared, the AMD iGPU's tests,
residuals (above) and full suite ran on this branch's last commit, its
route checked first (100 rows on LDL's kernel, 300 on the panels). Its
timings with the strips are still to come: the machine's CPU was busy
with a virus scanner, which made timings there unreliable.

## Left for later

- The panel is one workgroup a matrix, so a large batch of mid-sized
  matrices (256 of 128 rows) gains little or loses: the panels' many small
  dispatches against LDL's one. A panel spread over workgroups would help
  there.
- The panel width (32) is one value for every GPU and size; not tuned.

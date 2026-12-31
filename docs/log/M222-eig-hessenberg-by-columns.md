# M222: eig's Hessenberg reduction by columns, and eig in pieces

#52. A survey of the linear algebra ops' longest kernels (one 256 x 256
matrix, HD 530, each launch waited for) found one op left with a matrix's
O(n^3) work on one workgroup in one dispatch: `eig` and `eigvals`
(`eig.slang`, M14). Their Hessenberg reduction (HESSENBERG) took 21 ms at
128 rows and 91 ms (float32) and 120 ms (float64) at 256. Every other op's
longest kernel at 256 rows was at most 18 ms. At four to eight times per
doubling, 512 rows would take about 0.4 to 1 s in one dispatch, and 1024
rows seconds. `eig` was also not in M206's pieces, so a large batch of
small matrices was one long dispatch too.

## The reduction by columns

From 256 rows the reduction takes LAPACK's `gehd2` steps, column k at a
time, each step a dispatch over workgroups (x: a block, y: the matrix):

1. REFLECT: the reflector of column k (`zlarfg`), a workgroup a matrix,
   writing v, tau and column k (and Z = I at k = 0);
2. LEFT: H <- P^H H on columns k+1.., a thread a column;
3. RIGHT: H <- H P and Z <- Z P, a thread a row of H or Z.

Each thread does the arithmetic HESSENBERG's thread for that column or row
did, in the same order, so the two routes give the same bits (a test checks
eig's and eigvals' results by both routes at 40 and 130 rows). No dispatch
takes more than O(n^2) work over at least n / 256 workgroups.
`TORCH_VK_EIG_COLUMNS=0` keeps one kernel for every size and `=1` takes the
columns for every size.

## Unit columns in a kernel

The eigenvectors were scaled to unit norm and their largest component made
real by `sum`, `argmax` and `gather` over the batch. `sum`'s chunks depend
on the number of outputs, so a matrix's vectors could round differently
alone and in a batch (M203). NORMALISE does it in a kernel, a thread a
column, each matrix's sums its own.

## Real eigenvectors of repeated eigenvalues

For a real matrix, a real eigenvalue's vector is the real part of the
complex one (`real_eig_pairs`, as `dgeev` returns real vectors). Where the
eigenvalue is repeated, the complex vector is any vector of its eigenspace
with its largest component real, and its real part, still an eigenvector,
is shorter: the new test's near-repeated case (an eigenvalue 0.5 three
times, float64) gave columns of norm below 1. This predates the columns
(the routes give the same bits). The vectors are now scaled to unit norm
again after the real parts are taken (NORMALISE once more).

## Pieces

`eig` and `eigvals` now take any number of matrices (`gpu_matrices_any`) in
M206's pieces, by launch and by work: their longest dispatch is
HESSENBERG's (about 10/3 n^3 complex multiply-adds a matrix) in one kernel
and the eigenvectors' back substitution (VECTORS, n^3 / 6) by columns, four
units a complex step. Products are batch-invariant (`BatchInvariantProducts`),
so whole and pieces give the same bits (M206's test, with eig at 24 and 130
rows, and at 130 by columns).

## Timings

HD 530, ms, best of 3 after a warm-up, best of 2 rounds, one kernel → by
columns (each forced; one kernel only up to 256 rows, the 0.5 s rule;
an earlier commit of this branch, before the second NORMALISE):

`eigvals`:

| B | n | float32 | float64 |
|--:|--:|---|---|
| 256 | 32 | 208 → 208 | 1199 → 1203 |
| 64 | 64 | 242 → 243 | 1233 → 1213 |
| 16 | 128 | 435 → 394 | 1416 → 1487 |
| 1 | 128 | 123 → 145 | 248 → 253 |
| 4 | 256 | 775 → 967 | 2750 → 3237 |
| 1 | 256 | 524 → 515 | 1127 → 1105 |
| 1 | 512 | - → 3344 | - → 6234 |
| 1 | 1024 | - → 28306 | - → 42699 |

`eig`:

| B | n | float32 | float64 |
|--:|--:|---|---|
| 256 | 32 | 214 → 214 | 1221 → 1221 |
| 64 | 64 | 245 → 246 | 1255 → 1231 |
| 16 | 128 | 383 → 398 | 1462 → 1512 |
| 1 | 128 | 111 → 109 | 268 → 287 |
| 4 | 256 | 779 → 960 | 2821 → 3289 |
| 1 | 256 | 516 → 490 | 1180 → 1166 |
| 1 | 512 | - → 3382 | - → 6435 |

The reduction is a small part of eig's time: the shifted QR iteration
(one workgroup a matrix, 8 sweeps a dispatch and a check by the host after
each) takes most of it at every size. So the columns change little in
speed: about even for one matrix, 18 to 25% slower for four of 256 rows (a
workgroup a matrix kept four busy; the columns' many small dispatches cost
more). Hence the threshold of 256 rows, where one kernel's 91 to 120 ms is
still well within 0.5 s, rather than 128. What the columns give is the
larger sizes: 512 and 1024 rows ran with no dispatch near 0.5 s (no runtime
warning).

`eig` at 1024 rows was not run: its eigenvectors' back substitution
(VECTORS, a thread a column, each O(n^2) alone) took 81 ms (float32) and
149 ms (float64) in one dispatch at 512 rows, and grows about six times to
1024 (the lanes past the first 256 columns each take four columns),
near or past 0.5 s. The QR dispatch took 39 and 68 ms at 512 (about four
times that at 1024).

## Left for later

- VECTORS by blocks of rows, so that its dispatch is bounded at 1024 rows
  and more (the next item; proposed separately).
- The QR iteration: one workgroup a matrix, about 28 s for one 1024 x 1024
  matrix in float32. A multishift QR with small bulges and aggressive early
  deflation (LAPACK's `hqr`'s successors) would spread it; logged on #52.
- A blocked reduction (`gehrd`: `lahr2` panels and products) would be
  faster than `gehd2`'s columns for large matrices; logged on #52.

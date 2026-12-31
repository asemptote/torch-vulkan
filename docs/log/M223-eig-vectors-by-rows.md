# M223: eig's eigenvectors by blocks of rows

#52, after M222. With the Hessenberg reduction by columns, `eig`'s longest
dispatch at 512 rows and more was its eigenvectors' back substitution
(VECTORS): a thread a column, each thread solving its column of the
triangular Schur factor alone, O(n^2) a column and O(n^3) a matrix in one
dispatch. It took 81 ms (float32) and 149 ms (float64) at 512 rows on the
HD 530, and was estimated at 0.5 to 0.9 s at 1024, so `eig` at 1024 rows
was not run in M222.

## Blocks of rows

VECTOR_ROWS solves the same columns a block of rows at a time, from the
bottom up: one dispatch a block, a thread a column over workgroups. Row u
of column k needs only rows u + 1 to k of that column: earlier in the same
block, by the same thread, or in lower blocks. So the blocks run in order,
a dispatch each, and each thread keeps its own column. Each entry is the same sum in the same order
as VECTORS (the same smallest pivot too), so both give the same bits; the
route test checks this at 130 rows with both routes forced.

A block is clamp(2^17 / n, 32, 256) rows: 256 rows up to 512, 128 at 1024,
32 from 4096. Each thread does at most rows x n complex multiply-adds in a
block (2^17 between 512 and 4096 rows), and a block about rows x n^2 / 2 in
all, so about 2^16 n a dispatch, linear in n: 64 M at 1024 rows, against
VECTORS' n^3 / 6 (179 M) in one.

VECTOR_ROWS runs whenever the reduction runs by columns (from 256 rows, or
`TORCH_VK_EIG_COLUMNS=1`); below that, one kernel as before. Indices past
the matrix are clamped for loads and only the stores are skipped, as in
M222's kernels (lavapipe).

## Pieces

M206's pieces count eig's work by its longest dispatch. That is now
4 max(r n^2 / 2, 24 n^2) units by columns, r the block's rows (the second
term the QR iteration's 8 sweeps), instead of VECTORS' n^3 / 6. M206's
test runs eig at 130 rows by columns, so with VECTOR_ROWS too, and whole
and pieces still give the same bits.

## Timings

HD 530, ms, best of 3 after a warm-up, by columns (M222's build with
VECTORS → this one with VECTOR_ROWS):

`eig`:

| B | n | float32 | float64 |
|--:|--:|---|---|
| 1 | 256 | 490 → 483 | 1166 → 1165 |
| 4 | 256 | 960 → 965 | 3289 → 3274 |
| 1 | 512 | 3382 → 3362 | 6435 → 6389 |
| 1 | 1024 | - → 30382 | - → 48989 |

Below 256 rows nothing changes (one kernel). At 1024 rows, each launch
waited for (`TORCH_VK_TRACE=1`, which adds host time), the two longest
dispatches were both the QR iteration's: 126 and 117 ms (float32), 176 and
168 ms (float64). No back-substitution block came close, and the runtime's
500 ms warning did not appear.

`eig` at 1024 rows is about 2 s (float32) to 6 s (float64) more than
`eigvals` (M222: 28306 and 42699 ms): the back substitution's 8 blocks
and the product with the Schur vectors. The QR iteration is still most of
the time, and the next item.

## Left for later

- The QR iteration (one workgroup a matrix, 8 sweeps a dispatch): about
  28 s for one 1024 x 1024 matrix in float32, and its dispatch the longest
  left at 1024 rows (176 ms in float64), growing as n^2.
- A blocked reduction (`gehrd`), logged on #52.

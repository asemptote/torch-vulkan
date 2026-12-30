# M201: The LU family's launches bounded by their work

M200 runs the LU family in pieces of at most one launch's matrices (65535).
One launch can still be one long dispatch. On the HD 530, 65535 matrices of
40 x 40 took 2.7 s in one dispatch of `getrf` PANEL in float32, and 5.6 s in
complex64. `solve` and `inv` also had dispatches of 0.5 to 1.6 s
(`factor`'s solves and block inverses, and in complex64 `gemmsg`
products). M59's stream bounds
the work in a submission, but cannot split a dispatch. Linux's i915 cancels
work after 20 s, and Windows resets a GPU whose work runs past 2 s (its
default TDR), so the same batch on a Windows Intel iGPU could lose the
device.

## The bound

Each piece is now also of at most 2^28 units of work, by an estimate of the
largest single dispatch of a matrix:

- `lu_factor`: SMALL, `getrf_small` and PANEL take a matrix, or a panel of
  at most 64 columns, in one dispatch: m min(n, 64) min(m, n, 64)
  multiply-adds.
- `lu_solve` (and `solve`, `inv`, ...): LU_SOLVE, or a 64 x 64 block's
  inverse and its products: n min(n, 64) (min(n, 64) + min(k, 64)) for k
  right-hand sides.

A unit counts twice for float64 and complex64, and four times for
complex128 (8 and 16 bytes an element). PANEL took 0.6 to 1 ns a unit on
the HD 530 (40 x 40, float32 and complex64, 35000 and 65535 matrices), so a
piece's dispatches take under 0.3 s there. The bound is never below 8
matrices, and M200's `in_pieces` makes pieces differ in size by at most
one, so each piece has at least 4. 4 is the batch at which the LU routes change
(M185, M197), so each piece takes the routes of the whole batch, and each
matrix's results are unchanged.

The bound is a constant, not a rate measured on each GPU: it is set for
the slowest GPU we test, and it costs faster GPUs little (below). Batches
below 2^28 units are not split: 4096 matrices of 40 x 40 in float32
(2.6 x 10^8 units), or up to 1024 matrices of 64 x 64 in float32.
`TORCH_VK_LU_WORK=n` sets the bound (`0`: none but the launch's).

## HD 530

65535 matrices of 40 x 40, `TORCH_VK_LU_WORK=0` → the bound, ms for the
whole op. With the bound, no dispatch took 0.5 s (the stream's report, M59).
Before it, the reports were:

| dtype | longest dispatches without the bound |
|--|--|
| float32 | `getrf` 2695 ms, `factor` 544 ms |
| complex64 | `getrf` 5648 ms, `factor` 560 to 1557 ms, `gemmsg` 572 and 676 ms |

| dtype | lu_factor | solve | inv | det |
|--|--|--|--|--|
| float32 | 3175 → 3088 | 3570 → 3549 | 5028 → 4814 | 2962 → 2970 |
| complex64 | 6429 → 6326 | 6934 → 7007 | 15694 → 15368 | 6162 → 4069 |

These are single runs, so the totals are no slower. The outputs were the
same bit for bit.

## AMD iGPU

The cases that the bound splits, `TORCH_VK_LU_WORK=0` → the bound: best of
10 after 3 warm-ups, the median of three alternated runs, ms.

| dtype | B | n | lu_factor | solve | inv |
|--|--:|--:|--|--|--|
| float32 | 4096 | 64 | 21.0 → 21.8 | 30.8 → 29.7 | 68.3 → 69.3 |
| float32 | 2048 | 100 | 75.6 → 82.5 | 115 → 128 | 152 → 168 |
| float32 | 1024 | 200 | 240 → 233 | 294 → 294 | 380 → 377 |
| float64 | 4096 | 40 | 27.5 → 27.5 | 34.9 → 35.2 | 91.8 → 93.9 |
| float64 | 4096 | 64 | 60.4 → 60.7 | 74.7 → 77.1 | 170 → 173 |
| complex64 | 4096 | 64 | 37.6 → 39.1 | 51.6 → 54.6 | 180 → 185 |
| complex128 | 4096 | 40 | 52.1 → 51.0 | 73.1 → 73.1 | 279 → 281 |
| complex128 | 4096 | 64 | 123 → 126 | 160 → 169 | 585 → 627 |

Most are within 5%. The largest cost is 10%, float32 at 100 x 100 with
2048 matrices (four pieces of 512, each with its own panels and trailing
updates). Against M200's build, the 96 outputs of `lu_factor`, `solve`,
`inv` and `det` (four dtypes, 8 to 200 rows, batches of 1024 to 4096) were
the same bit for bit.

`test_lu_family_split_by_work`: 4096 matrices of 64 x 64 (four pieces) against
batches of 512, byte for byte.

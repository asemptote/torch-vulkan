# M186: cummax and cummin as a segmented scan

#53, item 3 ("cummax/cummin can use the existing 3-phase scan ... instead
of one thread per row"). `cummax` and `cummin` ran on `rowscan.slang`, one
thread per row, each thread over its row in order. Rows are scanned in
parallel, but a row is not: one row of 2^20 elements took 125 ms on an
integrated AMD Radeon and 357 ms on the HD 530, against 8 ms for the
same row's `cumsum`. With many rows each thread reads its own row, so
neighbouring threads read addresses n apart: 4096 rows of 256 took 14.6
ms on the AMD iGPU. `cummax` also runs inside `indexing.cpp` and
`sparse.cpp`, over whole flattened tensors.

## The scan

`cumbest.slang` takes the [rows, n] input as one sequence of rows x n
elements, each row a segment. The state is (value, index, a segment start
seen); for blocks A then B, B's state scanned from its own first element,
the result is B if B holds a segment start, B if B's value is NaN, or
neither is NaN and B's value is >= A's (<= for cummin), and A otherwise.
That is associative, so the usual tiled scan applies:

1. TILE: each workgroup scans 1024 elements, 4 per thread, then the 256
   threads' states (Hillis-Steele, in shared memory), and writes the
   tile's state and whether it holds a segment start;
2. the tiles' states are scanned the same way, in place, their flags as
   segment starts (and so on: 2^31 elements are 3 levels);
3. CARRY: each tile combines its elements before its first segment start
   with the previous tile's scanned state.

Reads and writes are consecutive in every phase. No atomics, except a
workgroup-local minimum for a tile's first segment start. No waiting on
other workgroups.

## A fix on the way

PyTorch's CPU kernel takes an element when it is NaN, or when neither it
nor the running value is NaN and it is >= the running value. So a later
NaN replaces an earlier one, with its index. `rowscan.slang` kept the
first NaN: `cummax` of [1, nan, 2, nan, 3] gave indices [0, 1, 1, 1, 1],
not the CPU's [0, 1, 1, 3, 3]. The values agreed, which is all the one-NaN
test checked. Both kernels now use the CPU's rule, and
`test_cummax_cummin_scan` has many NaNs per row.

## Which route

Rows of 8 or more take the scan, shorter ones `rowscan`. For 262144 rows of
4 the scan was faster on the AMD iGPU (0.84 against 1.45 ms) but slower on
the HD 530 (3.4 against 2.5), where a thread per row of 4 reads 16
consecutive bytes. `TORCH_VK_CUMBEST=0` takes `rowscan` for every shape.

## Timings

`cummax` along the last dim, ms, best of three, alternating the two
routes, read back by an index:

| rows | n | HD 530 f32 | HD 530 i64 | AMD iGPU f32 | AMD iGPU i64 |
|--:|--:|--|--|--|--|
| 1 | 65536 | 22.3 → 0.40 | 23.9 → 0.44 | 11.9 → 3.33 | 11.5 → 3.07 |
| 1 | 2^20 | 357 → 5.33 | 389 → 6.43 | 125 → 18.0 | 127 → 20.2 |
| 16 | 65536 | 27.7 → 4.15 | 30.3 → 5.27 | 14.1 → 5.59 | 19.5 → 5.74 |
| 4096 | 256 | 9.01 → 3.40 | 11.1 → 4.25 | 14.6 → 0.88 | 12.0 → 1.09 |
| 4096 | 32 | 0.73 → 0.54 | 0.78 → 0.64 | 0.49 → 0.25 | 0.72 → 0.29 |
| 65536 | 16 | 5.78 → 3.67 | 5.83 → 4.35 | 5.65 → 0.83 | 6.75 → 1.07 |
| 262144 | 4 | 2.49 (kept) | 3.31 (kept) | 1.45 (kept) | 2.19 (kept) |

The AMD iGPU's single rows (3.3 ms for 65536) are slower than the HD
530's; much of that is fixed cost there, as the same row's `cumsum` took
1.7 ms.

L40S and H100 timings are pending.

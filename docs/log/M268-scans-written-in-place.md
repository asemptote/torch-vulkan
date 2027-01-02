# M268: scans written in place, along any dim

Part of #161, whose list had "argreduce and scans: 16-bit inputs widened to
float32 first". A first measurement (HD 530 and Radeon 680M, launches listed
with `TORCH_VK_TRACE`) found that this was no longer so for most of them:

- `argmax`, `argmin`, and `max`/`min` along a dim read float16 and bfloat16
  as they are (`argreduce_bf16` alone, no copy).
- `cumsum` and `cumprod` read them as they are too (`scan_bf16`, #161's
  earlier change), but scanned into a float32 buffer [rows, n] with the
  scanned dim innermost, then copied that into the output: a rounding copy,
  and for a dim that isn't the innermost a transposing one. float32 inputs
  had the same copy.
- Only `cummax` and `cummin` of 16-bit inputs were widened: `cumbest.slang`
  had no 16-bit variants.

The copies took 13-17% of a last-dim `cumsum` of 16-bit rows of 4096-16384
on the HD 530 (about 40% on the 680M), and 43-82% of a `cumsum` along dim 0.
There the scan itself was slow too: `scan.slang` gives each column to a
workgroup and reads it with a stride of the row length. A [2048, 4096]
`cumsum(0)` took 58 ms on the HD 530 and 47 ms on the 680M, for 8 M
elements.

## Change

All three keep today's bits, with the arithmetic in the same order:

1. **A column scan** (`colscan.slang`) for `cumsum` and `cumprod` along a
   dim that isn't the innermost of a contiguous tensor, taken as [outer, n,
   inner]. A workgroup takes 16 adjacent columns (8 for 8-byte accumulators,
   so its shared memory stays at Vulkan's least, 16 KB) of one 1024-element
   chunk, and adjacent threads take adjacent columns, so reads and writes are
   contiguous. It repeats `scan.slang`'s order for each column: segments of 4
   elements scanned serially from the identity, the Hillis-Steele scan of the
   256 segment totals (at step s, value t becomes combine(value t - s, value
   t)), each element combined with the prefix of its segment, and chunks
   after the first with the chunk totals scanned by `scan.slang`. It writes
   the output in its own layout and dtype (16-bit results rounded once, as
   the copy did). With more than one chunk a first pass writes only the
   chunk totals; the second recomputes the chunk and adds the scanned
   totals. Segments past the end of the data are skipped, since no earlier
   value depends on them.
2. **Last-dim scans write the output** (`scan.slang`'s FINAL): from PHASE 0
   when a row is one chunk, else from PHASE 1, which now rounds every chunk
   into the output (the first as it is). No float32 buffer copy.
3. **16-bit `cumbest.slang`** variants for `cummax` and `cummin` of rows of 8
   or more: values read and written as 16 bits and compared in float32. The
   values chosen are inputs, so the results are the float32 route's between
   its two casts. Rows shorter than 8 (`rowscan.slang`) are still widened.

Outputs that aren't contiguous, overlap the input (in-place `cumsum_`) or
take another dtype, and non-contiguous inputs scanned along an inner dim,
take the buffered route as before. `TORCH_VK_SCAN_DIRECT=0` takes it always.

Keeping each thread's 64 serial-scan values in registers, rather than
reading its segments again for the outputs, was 1.5x slower on the HD 530
(9.2 against 6.1 ms at [4096, 1024]), so the column scan reads them again.

## Measurements

Best of two rounds of five repeats each, `TORCH_VK_SCAN_DIRECT=0` against the
default, quiet GPUs.

HD 530:

| case | dtype | before | after |
|---|---|---|---|
| `cumsum(0)`, [4096, 1024] | bf16 / f16 / f32 | 25.3 / 25.2 / 26.7 ms | 6.06 / 6.56 / 5.96 ms |
| `cumsum(0)`, [2048, 4096] | bf16 / f16 / f32 | 57.8 / 58.4 / 57.7 ms | 13.4 / 14.4 / 12.5 ms |
| `cumsum(1)`, [64, 16384] | bf16 / f16 / f32 | 1.25 / 1.26 / 1.38 ms | 1.15 / 1.16 / 1.34 ms |
| `cumprod(1)`, [64, 4096] | bf16 / f16 / f32 | 0.39 / 0.40 / 0.40 ms | 0.35 / 0.36 / 0.35 ms |
| `cummax(1)`, [64, 4096] | bf16 / f16 | 0.89 / 0.87 ms | 0.74 / 0.76 ms |

Radeon 680M:

| case | dtype | before | after |
|---|---|---|---|
| `cumsum(0)`, [4096, 1024] | bf16 / f16 / f32 | 7.24 / 7.27 / 9.59 ms | 1.89 / 1.69 / 1.82 ms |
| `cumsum(0)`, [2048, 4096] | bf16 / f16 / f32 | 46.8 / 48.1 / 70.0 ms | 2.13 / 2.17 / 3.27 ms |
| `cumsum(1)`, [64, 16384] | bf16 / f16 / f32 | 0.64 / 0.48 / 0.42 ms | 0.26 / 0.24 / 0.29 ms |
| `cumsum(1)`, [64, 4096] | f16 / f32 | 0.118 / 0.118 ms | 0.082 / 0.085 ms |
| `cumprod(1)`, [64, 4096] | bf16 / f16 / f32 | 0.124 / 0.124 / 0.133 ms | 0.083 / 0.086 / 0.110 ms |
| `cummax(1)`, [64, 4096] | bf16 / f16 | 0.38 / 0.39 ms | 0.24 / 0.23 ms |

(The run's first, bfloat16, rows of 4096-16384 were slower before than the
same float16 rows, so the bf16 column there overstates the gain. The GPU
copied 8 MB at 58-65 GB/s into 768 MB held, M266's probe, before the run.)

Along dim 0 the column scan is 4-5x faster on both GPUs at [4096, 1024], and
22x on the 680M at [2048, 4096], where the transposing copy alone had taken
38 ms. On the HD 530 it stays at about 4x: it does the same Hillis-Steele
work per element as `scan.slang`'s rows, with a barrier per step, and at
about 0.65 G elements/s runs near that row scan's rate (a [64, 16384]
`cumsum(1)`: 0.9 G elements/s). A faster scan there would need another order
of operations, so other bits.

## Tests

`test_direct_scans_give_the_buffered_routes_bits` (`test_reductions.py`):
`cumsum` and `cumprod` of every dtype the device has, along every dim of 14
shapes (dims of length 1, several chunks, partial chunks, fewer columns than
a workgroup's), contiguous and non-contiguous inputs, into contiguous and
non-contiguous outputs, in place, and into float64; `cummax` and `cummin` of
the floats with ties, NaNs and infinities, contiguous and transposed: the
same digests with `TORCH_VK_SCAN_DIRECT=0` and by default. Two more check the
launches: a scan along the last dim or another is its kernel alone, and a
16-bit `cummax` has no casts.

Passed on llvmpipe under `TORCH_VK_VALIDATE=1` (`test_reductions.py` and
`test_sorting.py`'s scans), on the HD 530 (`test_reductions.py` whole, 166;
`test_sorting.py`'s scans, 68) and on the 680M (the same files: 166 and 68 passed).

# argmax over a column (M72)

Found while measuring M68: on the AMD integrated GPU, `argmax(0)` of a
4096 × 4096 float32 tensor took 51 ms, against 1.5 ms for `sum(0)` and 3.4 ms
for `argmax(1)`; `max(0)` likewise (63 ms). On the L40S it was 0.31 ms
against 0.08 for the last dim.

## Cause

`reduce.slang` has a per-thread mode for strided reduced dims with many
adjacent outputs (column sums): one thread per (output, chunk), adjacent
threads on adjacent outputs, so every load of a warp or wavefront is one
contiguous row segment. `argreduce.slang`, behind `max`/`min` along a dim
and `argmax`/`argmin`, used its per-thread mode only for many outputs of at
most 32 elements. A column argmax took one workgroup per column, whose 256
lanes each read one element 4096 values apart: every load a separate memory
transaction.

## Change

`run_argreduce` chooses the per-thread mode, and its number of chunks, as
`run_reduce` does, and `argreduce.slang`'s per-thread path gives adjacent
threads adjacent outputs, writing the chunks' partials as `[n_out,
nchunks]` for the next pass. Each thread walks its chunk in index order and
the next pass compares (value, index) pairs, so ties and NaN still resolve
to the first index, as on the CPU.

## Measured

AMD integrated GPU (Windows), shared with other work, float32, best of
three runs of 10 calls (ms):

| shape | op | before | after |
|---|---|--:|--:|
| 4096 × 4096 | `argmax(0)` | 50.6 | 1.81 |
| 4096 × 4096 | `max(0)` | 62.7 | 1.62 |
| 1024 × 4096 | `argmax(0)` | 3.52 | 0.63 |
| 4096 × 256 | `argmax(0)` | 0.46 | 0.14 |
| 64 × 65536 | `argmax(0)` | 2.18 | 0.40 |
| 8 × 2^20 | `argmax(0)` | 1.31 | 1.12 |

`sum(0)` of the same tensors takes 1.50, 0.52, 0.13, 0.36 and 0.85 ms.

## Tests

`test_column_argmax_per_thread_mode` (`test_reductions.py`): float32, int32,
float16 and bfloat16, columns split into 4 to 78 chunks, with ties and NaN,
the same values and indices as the CPU for `max`, `min`, `argmax` and
`argmin`.

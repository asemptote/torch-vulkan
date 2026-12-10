# Row-wise index_add (M65)

Issue #167. In the model benchmarks on the L40S (M63), TorchBench's `dlrm`
took 473 ms on vk against 1 ms on CUDA, the one extreme outlier. It runs
fully on vk; the time was in `nn.EmbeddingBag`, eight tables of them.

## Cause

`_embedding_bag` (`_kernels.py`) sums each bag's rows with
`index_add(0, offset2bag, rows)`. `index_add` and `index_reduce` go through
`accumulate` (`indexing.cpp`), which works per element: an offset for every
element of the source, a stable sort of those offsets (so that equal
destinations are combined in index order, as the CPU's loop), then
`segreduce`, one thread per run of equal offsets. For DLRM's shapes, about
100,000 looked-up rows of 64 values, that is a sort of 6.6 million 64-bit
keys per table. Timed on an AMD integrated GPU (Windows), with tables of
100,000 rows instead of 1,000,000:

| step | ms |
|---|--:|
| searchsorted (offset2bag) | 0.2 |
| index_select (the rows) | 2.5 |
| index_add (the sums) | 269 |
| one `EmbeddingBag` forward | 284 |

## Fix

`accumulate_rows`: when the source's slices along `dim` are whole contiguous
rows of the destination (`dim` the first dimension of a contiguous `out`
that has more than one element per row), the sort is of the index's own
entries, one key per row, and `segreduce` runs in its row mode (already
used by `sum_rows_by_key`, embedding's backward): one thread per (run,
column). The order of the combination is unchanged, so results are
bit-identical to before and to the CPU. Everything else (other dimensions,
strided outputs, 8- and 16-bit and complex types, rows of one element)
keeps the element-wise route.

On the same GPU: `index_add` 269 → 2.5 ms, one `EmbeddingBag` forward
284 → 8.3 ms, all eight of DLRM's tables 2.27 s → 62 ms. The dense
backward of `EmbeddingBag` (`gw.index_add(0, indices, g)`) takes the same
route.

## Tests

`test_sorting.py::test_index_add_rows`: `index_add` and `index_reduce`
(amax, without self) of 3,000 rows into 7, for float32, float64 and int64,
along the first dimension and along a dimension after size-1 ones (both the
row route) and into a transposed tensor (the element-wise route), each
exactly equal to the CPU's.

## dlrm on the L40S

TorchBench's `dlrm` (inference, batch 2048, the #128 harness, latency
only), before (M63) and after:

| precision | CUDA ms | vk ms before | vk ms after | vk / CUDA after |
|---|--:|--:|--:|--:|
| float32 | 1.00 | 473 | 9.25 | 9.2 |
| bfloat16 | 0.68 | 475 | 8.34 | 12.2 |

It is now within the range of the other models (M63: within about 11x of
CUDA).

# 16-bit accumulation and embedding's backward (M170)

Issue #75. Accumulation into repeated destinations (index_add,
index_reduce, index_put_ with accumulate, scatter_add, scatter_reduce,
put_ with accumulate) runs on `segreduce.slang`, which had float32,
float64 and integer instances only. For float16 and bfloat16 there were
two problems.

- **Widened copies.** The element route copied the whole destination
  storage and the values to float32, accumulated, and copied the
  destination back.
- **The slow route for whole rows.** The rows route, which sorts one key
  per row rather than one per element (#167), required a float32 or
  float64 destination. So a 16-bit index_add of 100,000 rows of 256 took
  the element route and its sort of 25.6 million offsets: 259 ms against
  5.5 ms in float32.

`embedding_dense_backward` took float32 and float64 only, so a 16-bit
gradient went through `half_via_float`: a float32 copy of grad_output,
the float32 kernel, and a narrowing copy of the whole weight gradient
(vocabulary x dim).

## Change

`segreduce.slang` gains `f16` and `bf16` instances. They read dst and
vals as 16-bit tensors through `_store16.slang`'s loads, fold each run in
float32 registers in the same order as the float32 kernel, and round once
with its store. One thread folds each run and writes each destination
once, so the result has the bits of the float32 kernel on widened copies,
rounded. That is what the 16-bit ops gave before.

`indexing.cpp`'s `seg_label` names the instance: `accum_label`'s, or the
16-bit ones where the device has 16-bit storage. The element route
(`accumulate`), both rows routes (`accumulate_rows`) and `sum_rows_by_key`
use it. `embedding_dense_backward` now takes 16-bit grad_output directly,
including `padding_idx` and `scale_grad_by_freq`.

One difference from the widened route: destination elements the op does
not touch keep their bits. The widened route rewrote the whole storage
through a float32 copy, which turned bfloat16 NaN payloads into the
canonical NaN. The CPU leaves them alone, as this change does.

## Tests

`test_16bit_accumulation_in_one_kernel` (float16, bfloat16) covers nine
accumulating ops: scatter_add, scatter_reduce (sum, prod, amax, mean),
index_add (element and rows routes), index_reduce mean, and index_put_
with accumulate. It checks two things for each:

- the bits are those of the float32 op on widened copies, rounded;
- the op takes no more launches than the float32 op.

`test_16bit_embedding_backward` checks the weight gradient's bits against
the float32 gradient rounded, its launches against float32's, and its
values against the CPU's, with and without `padding_idx` and
`scale_grad_by_freq`.

## Measured

AMD integrated GPU (Radeon, Windows), ms per call, launches in brackets;
main and this change alternated, three runs each.

| op | dtype | main | this change |
|---|---|--:|--:|
| embedding 30000 x 512, ids 32 x 256, forward + backward | float32 | 3.78, 3.79, 3.80 (26) | 3.92, 3.79, 3.83 (26) |
| | bfloat16 | 5.63, 5.47, 5.55 (28) | 3.21, 3.13, 3.11 (26) |
| | float16 | 5.53, 5.50, 5.51 (28) | 3.14, 3.13, 3.12 (26) |
| index_add of 100,000 rows of 256 into 1000 | float32 | 5.45, 5.52, 5.46 (37) | 5.44, 5.45, 5.44 (37) |
| | bfloat16 | 259.4, 259.5, 259.6 (43) | 3.05, 3.05, 3.02 (37) |
| | float16 | 258.0, 257.8, 257.8 (43) | 3.13, 3.13, 3.16 (37) |

The 16-bit embedding backward is about 43% faster and now faster than
float32's, since it moves half the bytes. The 16-bit index_add of whole
rows is about 85 times faster, and also faster than float32's.

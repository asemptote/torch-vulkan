# Reductions fused after element-wise ops (M152)

Issue #28, after M151 (`backend="vk"`, which fuses runs of element-wise
ops). Normalisations and losses end their element-wise runs with a
reduction over the last dims: RMSNorm's `x.pow(2).mean(-1, keepdim=True)`,
the backward's row sums of `grad * x`, a softmax's `amax`. With M151 the
run before the reduction writes its last value to memory and the reduction
reads it back.

## Change

When a run's next node is `sum.dim_IntList`, `mean.dim` or `amax` of one of
the run's values, over its innermost dims and in its dtype, the run and the
reduction become one call of `torch_vulkan::fused_reduce` (`csrc/fusion.cpp`,
`shaders/fused_reduce.slang`), which returns the run's outputs (values used
elsewhere) and the reduced tensor.

- **The kernel.** `fused.slang`'s program interpreter moved to
  `_fused.slang` (`fused_setup`, `fused_element`), shared by both kernels.
  In `fused_reduce.slang` each workgroup of 64 threads takes one row of
  `len` elements at a time: its threads run the program on the row's
  elements, storing any outputs as `fused_elementwise` would, and combine
  the reduced register in float32; a tree in shared memory finishes the
  row, and the result is rounded once to the dtype. Kinds: sum, mean (sum /
  len), maximum (NaN propagates, as `amax`).
- **A run of one op fuses too** when a reduction follows (`x.pow(2)` and
  its mean), since that saves writing and reading the squares.
- **What stays separate.** Reductions over other dims, with a `dtype`
  argument, of a value not made by the run, or with fewer than 32 rows
  (one workgroup per row would leave most of the GPU idle; the eager
  reduction splits rows across workgroups).
- **Broadcast inputs.** M151's vector inputs (one dim of the run's shape)
  are generalised to any contiguous tensor whose non-1 dims are one
  adjacent block of the run's dims, so a per-row value of shape (B, T, 1)
  in a (B, T, C) run is an input, as RMSNorm's backward needs.

## Measurements

AMD Radeon integrated GPU (Windows), RMSNorm as Hugging Face's LLaMA
writes it (`x * rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w`), x of
4096 × 4096, the fastest of 5 blocks of 20 calls, ms:

| | eager | M151 (element-wise only) | with reductions |
|---|--:|--:|--:|
| float32 forward | 8.10 | 6.93 | 5.02 |
| float32 forward and backward | 34.7 | 27.8 | 23.8 |
| bfloat16 forward | 5.18 | 6.00 | 4.88 |
| bfloat16 forward and backward | 20.6 | 21.3 | 19.3 |

The forward is now three kernels instead of six (eagerly) or four (M151):
the squares and their mean; `+ eps` and `rsqrt` on the (4096, 1) values;
the two products. In bfloat16 M151 alone was slower than eager: the
interpreter's register traffic costs more than the memory it saves when
the values are 2 bytes.

## Limits

- The ops after a reduction (RMSNorm's `+ eps`, `rsqrt`) are a run of
  their own over the reduced shape, and the products that use the result
  are another: a whole normalisation is not one kernel. Doing that means a
  kernel that reduces a row, then runs a second program over the same row
  with the reduced value as an input.
- One reduction per run: a run that reduces two values
  (layer norm's mean and variance) fuses only the first.
- Rows are one workgroup each, so very long rows with few of them stay with
  the eager reduction.

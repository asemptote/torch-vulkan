# 16-bit matrix products on gemmsg (M128)

Issues #75 and #51. float16 and bfloat16 matrix products run on
cooperative matrices where the GPU has them (gemmcm, NVIDIA and recent AMD
discrete GPUs), and on `gemm4s` on Arm. Everywhere else they ran as the
float32 product of widened copies. That meant a widening copy of each
operand (and of `addmm`'s bias), `gemmsg_f32`, and a narrowing copy of the
result: 4 or 5 launches per product. A launch trace of one bfloat16
training step of a small transformer on an AMD integrated GPU found 15
products and 60 such copies, about half of the step's extra launches
against float32.

## Change

`gemmsg.slang` gains `f16` and `bf16` instances. They read A, B and the
bias through `_store16.slang`'s loads into the same float32 registers and
shared memory, and round the result once with its store. The products and
sums are the float32 kernel's, in the same order. So the result has the
bits of the widened route it replaces, which the tests check bit for bit.

`gemm_whole` tries `gemmsg16` after `gemmcm` and `gemm4s` for 16-bit
products. It applies where the device runs `gemmsg` for float32 (not Arm)
with the same subgroup size, and has 16-bit storage for the dtype.
Products that `gemmsg` would split along k keep the widened route, because
the split's workspace holds float32 partial sums. Those are products with
few output tiles and long k, such as large weight gradients.

## Tests

`test_subgroup_gemm_16bit` (float16 and bfloat16) runs where 16-bit
products take this route. It checks that each product is one launch and has
the bits of the float32 product of widened copies. The products cover edge
sizes up to k = 1004, `x @ W.t()` with and without a bias, a column-major A,
batches, `addmm` with `alpha` and `beta`, a strided view, and sums past
float16's range.

## Measured

AMD integrated GPU (Radeon, Windows), ms per call. "Route" is the previous
widened route; three runs each, alternating.

| product (m x k x n) | dtype | 16-bit kernel | route |
|---|---|--:|--:|
| 2048 x 1024 x 1024 | bfloat16 | 6.70, 6.72, 7.05 | 8.04, 7.66, 8.54 |
| | float16 | 7.50, 7.68, 7.43 | 7.80, 8.04, 7.37 |
| 1024 x 1024 x 1024 | bfloat16 | 3.35, 3.24, 3.24 | 3.93, 3.67, 3.71 |
| | float16 | 3.58, 3.60, 3.57 | 3.64, 3.64, 3.74 |
| 4096 x 512 x 512 | bfloat16 | 2.89, 2.89, 2.87 | 3.34, 3.24, 3.21 |
| | float16 | 3.31, 3.35, 3.33 | 3.24, 3.28, 3.26 |

bfloat16 products are 10 to 15% faster. float16 ones are level at these
sizes, within 3% either way. Its exact software widening
(`f32_from_f16_bits`, for denormals) costs about what the saved copies
did. Smaller products, where the copies' launches weigh more, gained 15 to
25% in both dtypes (for example 128 x 512 x 384: 0.25 to 0.28 ms against
0.34).

A training step of a two-layer transformer encoder (d = 256, 16 x 128
tokens, AdamW), median of five pairs of steps:

| dtype | main | this change |
|---|--:|--:|
| float32 | 64.4 ms, 481 launches | 61.1 ms, 481 launches |
| bfloat16 | 75.0 ms, 673 launches | 66.5 ms, 612 launches |
| float16 | 78.9 ms, 673 launches | 70.1 ms, 612 launches |

A second run of main's build was disturbed (bfloat16 158 ms) and is left
out; the change's two runs agreed within 1 ms.

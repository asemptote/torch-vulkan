# Branch-free float16 rounding in fused attention (M95)

Issue #144. The fused attention kernel (`shaders/attention.slang`, M54)
holds its output in float32 accumulators `acc[4][NK]` and rounds each value
to the output type when it stores it. bfloat16's rounding is a few integer
operations. float16's (`_half.slang`'s `f16_bits_rne`) has several
branches: infinity and NaN, overflow, normal and subnormal results. #144
found that at head dims 128 and 256 float16 ran several times slower than
bfloat16 on the H100, though the two kernels differ only in how they widen
and round. The likely cause is that the longer, branching code keeps the
compiler from unrolling the loops that index the accumulators, so they
live in local memory. Forcing the unroll fixed head dim 128, but at 256 it
slowed every dtype, so head dim 256 keeps its loops. float16's widening was
made branch-free earlier; this change does the same for its rounding.

## Change

`f16_bits_rne_sel` in `attention.slang` computes all three candidate
results and selects one, with no branches:

- infinity, NaN, and values of 65520 and above: 0x7c00 or 0x7e00;
- subnormal results: |f| + 0.5 in float32, whose addition rounds to
  nearest even at 2^-24 (float16's last subnormal bit), minus 0.5's bits;
- normal results: the bits rebiased from float32's exponent to float16's,
  plus a rounding bias of 0xfff and the last kept bit, shifted down.

This is Fabian Giesen's `float_to_half_fast3_rtne` with selects in place
of its branches. Checked against NumPy's float16 conversion on 20 million
random float32 values, every float32 from 2^-25 to 2^17 in steps of 7
(both signs), and the boundary values: it matches everywhere, NaN included.
A float32 subnormal input flushed to zero by the GPU still gives the right
result, because such values round to float16 zero anyway.

Only attention uses it, and only at head dims above 128, where the small
loops stay loops. Up to 128 they are unrolled, and there the selects were
slower than the branches on the L40S: float16 causal at head dim 128 went
from 1.93 to 2.00 ms in two runs. `_half.slang`'s version stays as it is
for the other kernels, where nothing showed it to be slow.

Unrolling at head dim 256 as well (`UNROLL` up to 256) was 4 % (float16)
to 18 % (float32 causal) faster than this on the L40S. #144 measured it as
2.4× slower on the H100, so it is left off until the H100 can be measured
again.

## Tests

`test_fused_float16_rounding` (head dims 64 and 256: both roundings) uses q = 0, so every
weight is 1/2 and each output is (v0 + v1) / 2: exact in float32, then
rounded. It compares the bits with PyTorch's rounding over subnormal,
normal and near-overflow values, ties included. The attention tests pass on
the L40S: 76 passed.

## Measured

Forward ms, 1 × 16 heads × 2048 × 2048 (causal: grouped-query 32/8 heads),
main against this branch.

L40S (the final build: the new rounding at head dim 256 only):

| head dim | | float16 old | float16 new | bfloat16 |
|---|---|--:|--:|--:|
| 64 | | 0.94 | 0.93 | 0.91 |
| 128 | | 1.77 | 1.77 | 1.68 |
| 128 | causal | 1.96 | 1.98 | 1.87 |
| 256 | | 3.61 | 3.24 | 3.06 |
| 256 | causal | 3.99 | 3.64 | 3.53 |

float32 and bfloat16 do not change. The H100 run was still queued when this
was written.

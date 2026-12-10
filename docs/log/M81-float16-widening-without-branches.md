# Float16 widening without branches (M81)

Issues #75 and #161. M79 found that float16 attention on the H100 was
slower than bfloat16 partly because its float16 → float32 decode used
branches. The same decode, `f32_from_f16_bits` in `_half.slang`, is used
by every kernel that reads float16 through `_store16.slang`'s `load16`:
element-wise, reductions, batch norm, the convolution helpers. It is also
used by `cast.slang`. A training profile on the L40S pointed the same way:
float16 batch norm took about twice as long as bfloat16 for the same
number of launches, in both directions.

## Change

`f32_from_f16_bits` now computes the normal and subnormal results and
picks one with `select`, as M79 did for attention:

- normal: the exponent is rebiased by 112, or by 224 for e = 31, so
  infinities and NaN keep their payload;
- subnormal: m · 2^-24, which is an exact normal float32.

The values are unchanged. A numpy port of the new code matches numpy's
float16 → float32 for all 65,536 bit patterns.

The rounding in the other direction, `f16_bits_rne`, keeps its branches. A
select-based version gave the same bits for all 2^32 float32 inputs, but
on the L40S it made float16 `exp` 6 % slower and helped nothing, so it was
not kept.

## Tests

`test_every_float16_widens_as_the_cpu` (`test_elementwise.py`) runs every
float16 bit pattern through the cast kernel and through a 16-bit
element-wise kernel (`x * 0.5`). Both must match the CPU bit for bit, NaN
staying NaN. On the L40S, the full suite passes with this branch: 2348 passed,
23 skipped. An earlier run that also included the select-based rounding
passed as well.

## Measured

L40S, two builds of the same tree differing only in this change, run
alternately twice; best of five batches of 20 calls (ms):

| float16 op | before | after |
|---|--:|--:|
| batch_norm, training forward, 32 × 96 × 56 × 56 | 0.217 | 0.105 |
| batch_norm backward, same | 0.196 | 0.137 |
| hardtanh, same | 0.043 | 0.042 |
| add, same | 0.045 | 0.044 |
| sum over (0, 2, 3), same | 0.041 | 0.040 |
| exp, 4096² | 0.078 | 0.077 |
| float16 → float32, 4096² | 0.068 | 0.067 |

Batch norm's kernels loop over each channel's values, and they gain most.
Streaming element-wise kernels are memory-bound and hardly change.
bfloat16 is unaffected.

Training steps of torchvision models in float16 (forward and backward, no
optimiser, 224 × 224), best of the two runs (ms):

| model | before | after |
|---|--:|--:|
| resnet18 b32 | 38.69 | 36.74 |
| resnext50_32x4d b16 | 52.28 | 50.50 |
| mobilenet_v2 b32 | 50.51 | 43.82 |

mobilenet_v2 has 52 batch norms and is 13 % faster; resnet18 and
resnext50 are 3–5 % faster. float32 steps are unchanged.

## Still open

Float16 batch norm backward is still about twice bfloat16's 0.067 ms. The
remaining difference is not in the decode; it stays under #75.

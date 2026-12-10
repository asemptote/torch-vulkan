# Strided depthwise input gradients in one pass (M96)

Issue #161, under convolution. The input's gradient of a convolution is a
transposed convolution of the output's gradient. With a stride, that runs
by phases (M46). The weight is rearranged into s^dims phase kernels, the
gradient padded, and one grouped convolution computes every phase. A copy
then interleaves the phases into the result. A depthwise convolution has
one channel per group, so the phases' convolution has s^dims output
channels per group, and the interleaving copy moves the whole input-sized
result a second time. MobileNet-V2's stride-2 depthwise layers took 4–6
times as long for this gradient as for their forward: 1.43 ms against 0.31
for 96 channels at 112 × 112, batch 32, float32 on the L40S. That came to
seven launches.

## Change

`depthwise_input_grad` (`convolution.cpp`) runs a new mode of
`shaders/dwconv.slang` (MODE 3, `input_grad`) for strided depthwise
convolutions (one input channel per group, any channel multiplier, 1–3
dims). Each invocation computes one element of the input's gradient by
gathering the outputs whose windows reach it:

  gx[n, c, i] = sum over m, and taps t with i + pd − t dl = o st, of
  w[c M + m, t] gy[n, c M + m, o]

This is one launch, and it writes each result once. It sums in float32 for
16-bit types and rounds once, as the other modes do.

Without dilation, the taps that reach i along a dim are k0, k0 + st, …,
with k0 = (i + pd) mod st, from outputs o0, o0 − 1, …. That needs one
division per dim, not one per tap, and it halved the time again (0.70 ms
to 0.38 ms for the layer above). With dilation, each tap is checked.

Stride-1 depthwise gradients already ran in two launches at about the
forward's speed, and keep that route. `TORCH_VK_DW_INPUT_GRAD=0` turns this
one off, for comparisons.

## Tests

`test_conv_depthwise_strided_input_grad` covers:

- 1-D, 2-D and 3-D;
- channel multipliers 1 to 3;
- strides 2 and 3, and (2, 1);
- padding 0 to 2;
- kernels 3 to 5;
- dilation 2.

float32 is compared with the CPU in both gradients; float16 and bfloat16
must be within one rounding of float64. On the L40S the full suite passes:
2583 passed, 26 skipped.

## Measured

L40S, one build, `TORCH_VK_DW_INPUT_GRAD=0` against the default,
alternately. MobileNet-V2's stride-2 depthwise layers, batch 32, input's
gradient, ms:

| layer | float32 old | float32 new | bfloat16 old | bfloat16 new |
|---|--:|--:|--:|--:|
| 96 ch, 112² | 1.433 | 0.378 | 0.828 | 0.370 |
| 144 ch, 56² | 0.415 | 0.161 | 0.299 | 0.154 |
| 192 ch, 28² | 0.178 | 0.070 | 0.177 | 0.072 |
| 576 ch, 14² | 0.166 | 0.060 | 0.166 | 0.061 |

mobilenet_v2 training step, batch 32, mean of two runs, ms:

| dtype | old | new |
|---|--:|--:|
| float32 | 32.75 | 31.30 |
| bfloat16 | 21.56 | 20.87 |
| float16 | 23.22 | 22.44 |

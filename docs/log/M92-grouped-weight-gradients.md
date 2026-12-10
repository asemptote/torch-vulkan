# Grouped and depthwise weight gradients summed directly (M92)

Issue #161. A per-shape profile of the training steps on the L40S showed:

- ResNeXt-50's grouped 3 × 3 convolutions (32 groups of 4–32 channels)
  took 6 times as long in the backward as in the forward. 128 channels at
  56 × 56, batch 16, took 1.42 ms for the weight gradient in float32, against
  0.26 ms for the forward.
- MobileNetV2's depthwise weight gradients were the second-largest item
  after its 1 × 1 convolutions.

The grouped route built im2col columns and ran a batched product
[Cog, N L] @ [N L, Cg K] per group: for 4 channels per group, products of
4 × 36 outputs over 50176 positions, whose tiles are mostly empty. The
depthwise route (dwconv.slang MODE 1) ran one 64-lane workgroup per (tap,
channel) over the whole batch: 288 workgroups for 32 channels. It also
took three divisions per element to find each position.

## Change

dwconv.slang has a new mode, MODE 2, for 2-D convolutions with any number
of input channels per group. One workgroup per (tap, weight row
e = oc Cg + j, piece of the batch) sums gy[n, oc, o] x[n, (oc / Cog) Cg + j,
i(o, t)] over its samples and positions. Each lane steps (oh, ow) by a fixed
amount with one wrap check, with no divisions. There are enough pieces of
the batch for at least 2048 workgroups. The pieces' sums go to a scratch
tensor in A (float32 for 16-bit types), and the host sums them over the
pieces and rounds once. The free last lane of the push constants' padding
vector carries the number of pieces.

`conv_grouped_weight_grad` takes 2-D floating-point convolutions with at
least 2 groups and up to 8 input and output channels per group. That
includes depthwise ones, which it takes before MODE 1. The limit comes
from measurements. With 16 channels per group the direct sums were slower
than the product: 0.51 against 0.33 ms for 512 channels at 28², stride 2.
With 32 they were 2.9 times as slow. `TORCH_VK_GW_DIRECT` sets the limit,
for experiments.

## Tests

`test_conv_grouped_weight_grad` checks the weight gradient against the CPU
in float64, in float32, bfloat16 and float16. It covers:

- 4 and 8 channels per group;
- depthwise convolutions with a channel multiplier of 2;
- stride, padding and dilation;
- one sample, and batches split unevenly into pieces.

The existing convolution tests also cover grouped and depthwise gradients.

## Measured

L40S, main against this branch, weight gradients (ms):

| layer | float32 | bfloat16 |
|---|--:|--:|
| ResNeXt 128 ch, 56², 32 groups, b16 | 1.420 → 0.250 | 1.310 → 0.246 |
| ResNeXt 256 ch, 56², stride 2 | 0.740 → 0.368 | 0.567 → 0.296 |
| ResNeXt 256 ch, 28² | 0.585 → 0.275 | 0.540 → 0.258 |
| MobileNetV2 depthwise 32 ch, 112², b32 | 0.787 → 0.176 | 0.650 → 0.153 |
| MobileNetV2 depthwise 96 ch, 112², stride 2 | 0.348 → 0.308 | 0.284 → 0.149 |
| MobileNetV2 depthwise 144 ch, 56² | 0.335 → 0.204 | 0.317 → 0.169 |
| MobileNetV2 depthwise 384 ch, 14² | 0.141 → 0.079 | 0.143 → 0.088 |

Training steps (forward and backward, 224 × 224), means of two runs (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnext50_32x4d b16 | 59.68 → 55.01 | 35.66 → 31.44 | 38.28 → 34.05 |
| mobilenet_v2 b32 | 39.42 → 37.75 | 28.31 → 26.38 | 31.86 → 29.87 |

ResNeXt-50 is 8–12 % faster, MobileNetV2 4–7 %. ResNet-18 has no grouped
convolutions and is unchanged. The full suite passes on the L40S (2516
passed, 26 skipped). Other GPUs were not measured.

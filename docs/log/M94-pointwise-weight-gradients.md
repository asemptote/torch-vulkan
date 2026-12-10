# Pointwise weight gradients from g and x in place (M94)

Issue #161, under convolution. The weight's gradient of an ungrouped
convolution is one product, g as [Co, N L] by the input's patches as
[N L, C K]. For a 1 × 1 convolution with stride 1 and no padding, the
patches are x itself, but both operands had to be copied into those
layouts first: g from [N, Co, L] and x from [N, C, L] (a transposing
copy). For MobileNet-V2's early layers, with few channels and many
positions, the copies were most of the time. At batch 32 on the L40S, the
16 → 96 channel layer at 112 × 112 took 1.65 ms in float32.

## Change

`pointwise_weight_grad` (`convolution.cpp`) computes
sum_n g[n] [Co, L] @ x[n]^T [L, C] as one `bmm` that reads g and x in place
(x transposed by its strides; the products take strided operands), then sums
the [N, Co, C] result over the batch. This writes N partial results of the
weight's size, so it is used only while they are at most half the size of g
and x together (2 Co C ≤ L (C + Co)). Past that, at ResNeXt-50's 14 × 14 and
7 × 7 stages, the partial results cost more than the copies saved: up to
2× slower at 7 × 7.

Float32 and float64 only: in 16-bit, each sample's product would be
rounded to 16 bits before the sum, where the single product accumulates the
whole sum in float32 and rounds once.

`TORCH_VK_POINTWISE_GW=0` turns it off, for comparisons.

## Tests

`test_conv_pointwise_weight_grad` (1-D, 2-D and 3-D, contiguous and
non-contiguous inputs, against the CPU) and
`test_conv_pointwise_weight_grad_float64`.

## Measured

L40S, one build with the route off and on, alternately, float32, ms:

| layer (batch) | old | new |
|---|--:|--:|
| 16 → 96 at 112² (32) | 1.655 | 0.62 |
| 144 → 24 at 56² (32) | 0.566 | 0.182 |
| 192 → 32 at 28² (32) | 0.198 | 0.118 |
| 384 → 64 at 14² (32) | 0.120 | 0.071 |
| 64 → 128 at 56² (16) | 0.249 | 0.148 |
| 256 → 128 at 56² (16) | 0.520 | 0.336 |
| 256 → 256 at 28² (16) | 0.218 | 0.163 |
| 1024 → 2048 at 7² (16) | 0.241 | 0.509, so not taken |

Training steps in float32, mean of two runs each, ms:

| model | old | new |
|---|--:|--:|
| mobilenet_v2 b32 | 37.97 | 34.49 |
| resnext50_32x4d b16 | 58.62 | 57.80 |
| resnet18 b32 | 42.19 | 42.25 |

ResNet-18's only 1 × 1 convolutions have stride 2 (its shortcuts). On the
L40S the full suite passes: 2539 passed, 26 skipped.

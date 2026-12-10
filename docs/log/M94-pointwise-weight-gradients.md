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

In 16-bit, a `bmm` and a sum would round each sample's product to 16 bits
before the sum, where the single product accumulates the whole sum in
float32 and rounds once. So 16-bit takes `coop_bmm_sum` (`linalg.cpp`),
only where 16-bit products run on cooperative matrices. It runs
`gemmcm.slang`'s split-k pass with the batch as more pieces: workgroup
z = i · splits + s sums sample i's k piece s and writes its float32 sums
to the workspace. `splitk.slang` then adds all N · splits of them in a
fixed order and rounds once. The sum is as accurate as the single
product's, and the run-to-run results are the same. Elsewhere 16-bit keeps
the old route.

`TORCH_VK_POINTWISE_GW=0` turns it off, for comparisons.

## Tests

- `test_conv_pointwise_weight_grad`: 1-D, 2-D and 3-D, contiguous and
  non-contiguous inputs, against the CPU.
- `test_conv_pointwise_weight_grad_16bit`: float16 and bfloat16 against
  float64, within one rounding. Shapes with and without split k, and one
  that is not aligned for 16-byte loads.
- `test_conv_pointwise_weight_grad_float64`.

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

In bfloat16, ms:

| layer (batch) | old | new |
|---|--:|--:|
| 16 → 96 at 112² (32) | 1.021 | 0.224 |
| 144 → 24 at 56² (32) | 0.392 | 0.101 |
| 384 → 64 at 14² (32) | 0.154 | 0.048 |
| 256 → 128 at 56² (16) | 0.295 | 0.071 |
| 512 → 256 at 28² (16) | 0.196 | 0.061 |

Training steps in 16-bit, mean of two runs each, ms:

| model | dtype | old | new |
|---|---|--:|--:|
| mobilenet_v2 b32 | bfloat16 | 26.69 | 23.25 |
| | float16 | 28.24 | 24.87 |
| resnext50_32x4d b16 | bfloat16 | 34.69 | 32.71 |
| | float16 | 36.87 | 34.90 |
| resnet18 b32 | bfloat16 | 19.69 | 19.70 |

ResNet-18's only 1 × 1 convolutions have stride 2 (its shortcuts). On the
L40S the full suite passes: 2545 passed, 26 skipped.

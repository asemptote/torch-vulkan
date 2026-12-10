# Narrow pointwise convolutions as one batched product (M93)

Issue #161, under convolution. On NVIDIA and AMD GPUs, convolutions with up
to 16 output channels per group go to the few-outputs kernel
(`shaders/dwconv.slang`, M75). It sums every input channel and tap for one
output in one thread. That suits small 3 × 3 convolutions, but MobileNet-V2
has 1 × 1 convolutions with many input channels and 8 to 16 outputs:

- the first block's projection, 32 → 16 channels at 112 × 112;
- the input gradient of the second block's expansion, 96 → 16 channels at
  112 × 112 (the input gradient runs as a convolution from the output's
  channels to the input's).

At batch 32 on the L40S these took 0.40 ms and 1.19 ms in float32, and the
input gradient 1.13 ms in bfloat16.

## Change

`conv_pointwise` (`convolution.cpp`) takes 1 × 1 convolutions with stride 1,
no padding, one group and 8 to 16 output channels:
y[n] = W [Co, C] @ x[n] [C, L], one `bmm` with the weight broadcast over
the batch and x read in place. A bias is the product's beta, so the result
is rounded once. 16-bit types take it only where 16-bit products run on
cooperative matrices, as the other product routes.

The range is where it measured faster:

- with more output channels the positions layout's single product is
  faster: taking every 1 × 1 convolution made ResNeXt-50's training step
  0.5–1.5 % slower;
- with fewer than 8, the product's tiles are mostly empty, and the
  few-outputs kernel stays.

`TORCH_VK_POINTWISE=0` turns it off, for comparisons.

## Tests

`test_conv_pointwise` (1-D, 2-D and 3-D, with and without bias, a
non-contiguous input; forward and both gradients against the CPU) and
`test_conv_pointwise_dtypes` (float16, bfloat16, float64). On the L40S the
full suite passes: 2518 passed, 26 skipped.

## Measured

L40S, one build, `TORCH_VK_POINTWISE=0` against the default, alternately.
Batch 32, ms:

| shape | old | new |
|---|--:|--:|
| 32 → 16 at 112², float32, forward | 0.404 | 0.275 |
| 32 → 16 at 112², bfloat16, forward | 0.405 | 0.194 |
| 16 → 96 at 112², float32, input gradient | 1.186 | 0.806 |
| 16 → 96 at 112², bfloat16, input gradient | 1.128 | 0.441 |

Other 1 × 1 shapes are unchanged. Training steps, mean of two runs each, ms:

| model | dtype | old | new |
|---|---|--:|--:|
| mobilenet_v2 b32 | float32 | 38.46 | 37.93 |
| | bfloat16 | 27.40 | 26.49 |
| | float16 | 29.04 | 28.17 |
| resnet18 b32 | float32 | 44.03 | 44.32 |
| | bfloat16 | 22.97 | 22.98 |
| resnext50 b16 | bfloat16 | 35.60 | 35.62 |

ResNet-18 and ResNeXt-50 have no such convolutions; their differences are
run-to-run noise.

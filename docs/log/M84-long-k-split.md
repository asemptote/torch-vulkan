# More split-k pieces for products with few tiles and a long k (M84)

Issues #51 (split-k) and #161 (backward convolution). A convolution's
weight gradient is one product [Co, N L] × [N L, C K]. The output is
small: 64 × 576 for ResNet's first 3 × 3 layers. k is long: 100,352 at
batch 32 and 56 × 56. Its output fills a handful of tiles. `split_k_gemm`
splits k so that more workgroups run, but `fill_splits` capped the split:

- the cooperative-matrix products (16-bit) at 8 pieces;
- the subgroup float32 kernel (`gemmsg`) at 16.

So five tiles in eight pieces ran 40 workgroups on the L40S's 142 SMs, and
the bfloat16 weight gradient of a 64-channel 56 × 56 layer took 1.6 ms,
1.7 times its forward convolution.

## Change

`long_k_splits` raises the split where the cap was what limited it. In that
case the count becomes the smallest of three:

- enough pieces to fill the slots (twice the SMs for the
  cooperative-matrix kernel, the subgroup kernel's usual occupancy);
- one piece per 768 values of k;
- 48 pieces.

Products whose tiles already fill the GPU, or whose k is short, keep their
split. Partial sums are added up by `splitk.slang` in a fixed order, so
results stay the same from run to run, but they differ in rounding from
the old split.

The counts come from a sweep of `TORCH_VK_SPLIT_K` on the L40S, on
products shaped like the weight gradients of ResNet and MobileNet. Going
from 8 to 48 pieces made bfloat16 [64, 100352] × [100352, 576] 3.7 times
faster. More pieces did not hurt where the tiles were few. Where they were
many (256 × 2304), 16 or more pieces were slower, and those products keep
their split.

## Tests

The full suite passes on the L40S (2367 passed, 26 skipped). The matrix
product tests compare against the CPU at sizes that do and do not split.

## Measured

L40S, main against this branch, two builds run alternately twice (ms):

| product | main | branch |
|---|--:|--:|
| bfloat16 [64, 100352] × [100352, 576] | 1.090 | 0.294 |
| bfloat16 [128, 25088] × [25088, 1152] | 0.240 | 0.088 |
| bfloat16 [64, 100352] × [100352, 64] | 0.896 | 0.183 |
| float32 [64, 100352] × [100352, 576] | 0.947 | 0.526 |
| float32 [64, 100352] × [100352, 64] | 0.572 | 0.217 |
| float32 [128, 25088] × [25088, 576] | 0.223 | 0.239 |
| bfloat16 or float32 [256, 6272] × [6272, 2304], [512, 1568] × [1568, 4608] | unchanged | |

One case is slower: the float32 128 × 576 product goes from 0.223 to
0.239 ms (7 %). Its old 16 pieces already filled the subgroup kernel's
slots.

Weight gradients of ResNet-18's convolutions at batch 32, through
`convolution_backward` (ms):

| layer | float32 | bfloat16 |
|---|--:|--:|
| 64 → 64, 3 × 3, 56 × 56 | 1.60 → 1.15 | 1.57 → 0.77 |
| 128 → 128, 3 × 3, 28 × 28 | 0.78 → 0.75 | 0.53 → 0.39 |
| 64 → 128, 1 × 1 stride 2 | 0.25 → 0.18 | 0.32 → 0.16 |

Training steps (forward and backward, 224 × 224), best of two (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 59.18 → 55.19 | 35.22 → 28.46 | 38.74 → 31.95 |
| resnext50_32x4d b16 | 68.66 → 66.12 | 42.88 → 39.01 | 47.26 → 43.22 |
| mobilenet_v2 b32 | 49.49 → 41.07 | 42.35 → 30.01 | 51.29 → 38.94 |

The 16-bit steps are 9–29 % faster and the float32 steps 4–17 %.
MobileNetV2's 1 × 1 convolutions on large feature maps are almost all
skinny weight-gradient products, and it gains most.

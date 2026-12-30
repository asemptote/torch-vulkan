# M192: 16-bit pointwise convolutions on gemmsg

Issues #161 and #75, after M190. M190 kept 16-bit convolutions' columns
and products 16-bit on gemmsg GPUs (AMD by default), with the bits of the
float32 route on widened copies. Two pointwise (1 × 1) routes stayed
behind, as they were float32-only without cooperative matrices:

- `conv_pointwise`, the forward for 8–16 outputs (M93): a batched product
  with the weight broadcast. 16-bit inputs went to `conv_few_outputs`
  (`dwconv`, natively) instead, or were widened. It is also the input
  gradient of a 1 × 1 convolution with 8–16 inputs (MobileNet-V2's 16- and
  24-channel layers).
- `pointwise_weight_grad` (M94): the weight gradient as per-sample products
  g[n] x[n]^T summed over the batch. M190 ran it on widened copies of x
  and g: two casting copies of whole activations per call.

## Change

- **Forward.** `conv_pointwise` also takes float16 and bfloat16 where
  `conv16_gemmsg` holds. Its batched product then runs on gemmsg's 16-bit
  instances, with the bias as beta, and is rounded once. These are the
  float32 route's bits (M128).
- **Weight gradient.** `gemmsg_bmm_sum` (`linalg.cpp`) computes
  sum_i a[i] @ b[i] for 16-bit a and b with the float32 route's bits. The
  float32 route is `at::bmm(a, b).sum(0)` on widened copies: per-sample
  float32 products, then a float32 sum over the batch, rounded once.
  gemmsg's 16-bit instance writes each product's float32 sums as its
  split-k mode does. It splits along k where the float32 product would
  (M171); otherwise it takes one piece of all of k, whose unscaled sums are
  the float32 kernel's for alpha 1. Then `sum(0)` adds them in float32 and
  the copy into the 16-bit result rounds once. Where the float32 product
  would take another route (8 or fewer rows or columns, which run as
  vectors; products in pieces), it declines and the widened copies run as
  before. gemmsg's kernels are unchanged.
- `TORCH_VK_CONV16=widen1x1` turns both off (and `widen` all of M190).
  The defaults are M190's: AMD only, or wherever `TORCH_VK_CONV16=gemmsg`.

## Results

AMD test GPU, bfloat16, batch 8, ms, best of 3 alternating runs of 8 × 10
calls after a warm-up, `TORCH_VK_CONV16=widen1x1` → default. Only the
shapes whose route changes; others measured within this GPU's noise
(±5%, once up to 30% for a single run: hence the reruns).

Forwards with 8–16 outputs and input gradients with 8–16 inputs
(`conv_pointwise`, before: `conv_few_outputs` on 16-bit inputs):

| 1 × 1 convolution | forward | input gradient |
|---|--:|--:|
| 32 → 16, 56² | 0.41 → 0.37 | |
| 96 → 16, 28² | 0.40 → 0.30 | |
| 16 → 96, 56² | | 1.14 → 0.80 |
| 16 → 96, 112² | | 6.10 → 2.42 |

Weight gradients (`pointwise_weight_grad`, before: on widened copies):

| 1 × 1 convolution | weight gradient |
|---|--:|
| 16 → 96, 56² | 1.08 → 0.90 |
| 24 → 144, 28² | 0.64 → 0.47 |
| 144 → 24, 28² | 0.67 → 0.52 |
| 32 → 192, 28² | 0.70 → 0.54 |
| 64 → 384, 14² | 0.47 → 0.34 |
| 384 → 64, 14² | 0.63 → 0.26 |
| 96 → 576, 14² | 0.69 → 0.48 |
| 576 → 96, 14² | 0.63 → 0.45 |
| 64 → 256, 56² | 3.15 → 2.27 |
| 256 → 64, 56² | 2.93 → 1.47 |
| 128 → 256, 28² | 1.22 → 0.96 |
| 256 → 128, 28² | 1.20 → 0.95 |

Weight gradients are 17–59% faster. The pointwise forwards and input
gradients are 10–60% faster. (1 × 1 weight gradients where
`pointwise_weight_grad` declines, 2 Co C > L (C + Co), as ResNeXt's 1024
→ 512 at 7², already ran on M190's 16-bit columns and don't change.)

bfloat16 training steps, batch 8 at 112², best of 3 alternating:
MobileNet-V2 41.3 → 39.8 ms (−3.6%), ResNeXt-50 32 × 4d 151.9 → 150.2 ms
(−1.1%).

On the Intel HD 530 nothing changes by default (M190 keeps it widened).
The bit-identity tests run there with `TORCH_VK_CONV16=gemmsg`.

## Tests

`test_conv16_bits_of_the_float32_route` gains six 1 × 1 cases: 8 and 16
outputs forward with a bias; weight gradients over batches of 4 with
k = L whole (16 → 96 at 28², 128 → 256 at 14² with a bias) and split
along k (32 → 64 at 64²); and 8 inputs, which the float32 product runs as
vectors, so this declines and widens. Outputs and the input, weight and
bias gradients must equal the widened route's bit for bit. On the Intel
HD 530 `test_conv16_gemmsg_switched_on` runs them with the route on.

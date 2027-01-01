# M239: 16-bit 1 × 1 convolutions on gemmsg on Intel

Issues #161 and #75, after M190, M192 and M245. M190 keeps float16 and
bfloat16 convolutions' columns, gradients and products 16-bit on
`gemmsg`'s 16-bit instances, with the bits of the float32 route on widened
copies. It is on by default on AMD only: on Intel's HD 530 two backward
shapes were 12–14% slower. M192 added the 1 × 1 routes (`conv_pointwise`,
`pointwise_weight_grad`). M245 then changed `gemmsg`'s tile on 16-lane
GPUs (4 rows a subgroup instead of 8), so this re-measures Intel.

## Measurements

HD 530, batch 8 at 224², best of 5 groups of 3 training steps.
`TORCH_VK_CONV16=widen` (Intel's default before this change) against
`gemmsg` (every convolution), bfloat16, ms:

| model | widen | gemmsg |
|---|--:|--:|
| MobileNetV2 | 427.8, 429.7 | 344.5, 344.5 |
| ResNet-18 | 935.7, 936.0 | 966.7, 966.6 |
| ResNet-50 | 2252.8, 2252.0 | 2194.7, 2196.9 |

Every convolution on `gemmsg` makes ResNet-18 3% slower, though timed
alone nearly each of its convolutions and gradients is as fast or faster
on `gemmsg` (the 128-channel 3 × 3 gradients at 28² were 5% slower). The
1 × 1 convolutions gain the most alone: 28–40% for ResNet-18's stride-2
shortcuts, 43% for MobileNetV2's forwards and gradients summed. A third
setting keeps only 1 × 1 convolutions with one group on `gemmsg` and widens
the rest (`gemmsg1x1`):

| model | widen | gemmsg | gemmsg1x1 |
|---|--:|--:|--:|
| MobileNetV2 | 427.8, 429.7 | 344.8, 344.5 | 385.9, 385.8 |
| ResNet-18 | 935.7, 936.0 | 966.7, 966.6 | 931.1, 931.6 |
| ResNet-50 | 2252.8, 2252.0 | 2194.7, 2196.9 | 2157.5, 2159.3 |

ResNet-50, mostly 1 × 1 convolutions, is fastest with 1 × 1 only (4%
faster than widening). MobileNetV2 is faster still with every convolution
on `gemmsg`, but that gap is its depthwise gradients, which M238 (#324)
runs 16-bit on Intel by its own route.

## Change

`conv16_gemmsg` takes whether the convolution is 1 × 1 with one group
(every kernel dim 1). By default it holds on AMD for every convolution, as
before, and on Intel for 1 × 1 convolutions only; `TORCH_VK_CONV16=gemmsg1x1`
sets the Intel rule anywhere, and `gemmsg` and `widen` are unchanged. The
callers pass it: the 1 × 1 routes (`conv_pointwise`,
`pointwise_weight_grad`) always, `conv16_columns` and
`convolution_backward` from the weight's shape. A 3 × 3 convolution's
backward on Intel is then widened as a whole, as before, and a 1 × 1 one
stays 16-bit through its input gradient (itself a 1 × 1 convolution) and
its weight gradient. The bits are the float32 route's either way (M190).

## Results

The new default against `TORCH_VK_CONV16=widen`, two runs each, ms:

| model | bfloat16 widen | bfloat16 default | float16 widen | float16 default |
|---|--:|--:|--:|--:|
| MobileNetV2 | 428.6, 461.8 | 386.3, 414.5 | 447.5, 480.6 | 416.0, 437.0 |
| ResNet-18 | 935.9, 963.8 | 931.6, 956.8 | 939.7, 965.9 | 935.7, 962.6 |
| ResNet-50 | 2253.5, 2349.0 | 2158.4, 2242.2 | 2285.6, 2345.7 | 2271.5, 2354.8 |

(The second runs were slower throughout, as the GPU warmed; each pair
alternated.) MobileNetV2 is 7–10% faster, ResNet-50 4% faster in bfloat16
and unchanged in float16, ResNet-18 unchanged.

## Tests

`test_conv16_gemmsg_switched_on` runs `test_conv16_bits_of_the_float32_route`
in a subprocess with `TORCH_VK_CONV16=gemmsg` and now also `gemmsg1x1`,
each skipped where it is the default. On the HD 530 the default now runs
the 1 × 1 cases 16-bit and the rest widened, with the float32 route's
bits; `test_nn.py` passed there (510 passed, 152 skipped).

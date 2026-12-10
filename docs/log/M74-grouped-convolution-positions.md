# Grouped convolutions with a batch: the batch among the positions (M74)

Issue #161, the 16-bit follow-ups: "Grouped convolutions with a batch, in 16
bits". M62 put 16-bit convolutions on cooperative matrices (`gemmcm`) for the
rows layout (one group, or one sample): `out[n, g] = W_g @ cols[n, g]`, the
bias as the product's beta. Grouped convolutions with more than one sample
(ResNeXt, RegNet) took the columns layout instead, `[G, N L, Cg K] @ [G,
Cg K, Cog]`, then a transposing copy and a separate bias addition. In 16
bits that addition would round the product twice, so they widened input and
weight to float32 first.

## Change

The rows layout with the batch among the positions: the columns are built
as `[C K, N L]` (padded to a multiple of 8 positions, as `gemmcm` stages
them), `out[g] [Cog, N L] = W_g [Cog, Cg K] @ cols[g] [Cg K, N L]` with the
bias as the product's beta, then one copy from `[G, Cog, N, L]` to `[N, G Cog,
L]`. One rounding, so 16-bit inputs stay 16-bit on GPUs with cooperative
matrices (elsewhere they still widen), and float32 loses the separate bias
pass too. The columns layout is gone: on the L40S the new one is faster in
every case measured, float32 included.

## Measured

L40S, single convolutions with bias (ms), old route (columns layout; 16 bits
widened) → this change, same build:

| x, weight, groups, stride | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| [8, 128, 56, 56], [128, 4, 3, 3], 32, 1 | 0.910 → 0.500 | 0.965 → 0.488 | 0.971 → 0.511 |
| [8, 256, 28, 28], [256, 8, 3, 3], 32, 1 | 0.410 → 0.249 | 0.451 → 0.238 | 0.455 → 0.247 |
| [8, 512, 14, 14], [512, 16, 3, 3], 32, 1 | 0.219 → 0.146 | 0.248 → 0.149 | 0.246 → 0.153 |
| [8, 1024, 7, 7], [1024, 32, 3, 3], 32, 1 | 0.151 → 0.125 | 0.175 → 0.114 | 0.175 → 0.114 |
| [8, 256, 56, 56], [256, 8, 3, 3], 32, 2 | 0.466 → 0.303 | 0.508 → 0.280 | 0.510 → 0.288 |
| [32, 64, 28, 28], [64, 16, 3, 3], 4, 1 | 0.383 → 0.241 | 0.419 → 0.217 | 0.419 → 0.225 |

Whole torchvision models, forward without gradients (ms):

| model (batch) | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnext50_32x4d (16) | 26.1 → 21.6 | 19.9 → 13.9 | 20.6 → 14.8 |
| regnet_y_400mf (32) | 13.8 → 11.6 | 13.0 → 10.7 | 13.4 → 10.8 |

ResNeXt-50 in bfloat16 is now 0.65 of float32's time, where it was 0.76.

## Tests

`test_conv_16bit_cooperative_matrices` gains grouped cases with a batch
(groups 4 and 8, 2 and 3 samples, with and without bias): fewer launches than
widening, and within half an ulp of the format at the sum's magnitude. They
pass on the L40S; the existing grouped convolution tests (`test_conv`) cover
float32 there and on the AMD iGPU.

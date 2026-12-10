# Weight gradients from the convolution rows (M91)

Issue #161, after M90. A convolution's weight gradient was
gg [Co, N L] @ cols [N L, C K]. The columns are a copy of the input's
patches with C K contiguous for each output position. For 2-D convolutions
they came from the generic strided copy that M90 replaced in the forward.

## Change

For ungrouped 2-D convolutions, the product now runs the other way round:
gw^T [C K, Co] = rows [C K, N L] @ g^T [N L, Co], then a transposing copy of
the small result. The rows are the forward's, from `shaders/im2col.slang`
(M90). g^T is a transposing copy of g, C K / Co times smaller than the
columns (9 times for a 3 × 3 kernel with C = Co).

It applies only to kernels larger than 1 × 1, and to float32 only with a
stride. On the L40S the reversed product was slower in two cases:

- 1 × 1 kernels: MobileNetV2's training step was 2 % slower, because its
  pointwise convolutions' columns were already cheap;
- float32 at stride 1: 64 → 64 channels at 56² went from 1.16 to 1.26 ms.

## Measured

L40S, ResNet-18's 3 × 3 weight gradients at batch 32 (ms), main against M90
with this change:

| layer | float32 | bfloat16 |
|---|--:|--:|
| 64 → 64, 56² | (unchanged) | 0.77 → 0.70 |
| 64 → 128, 56², stride 2 | 0.51 → 0.43 | 0.31 → 0.19 |
| 128 → 128, 28² | (unchanged) | 0.38 → 0.31 |
| 128 → 256, 28², stride 2 | 0.37 → 0.31 | 0.25 → 0.17 |
| 256 → 512, 14², stride 2 | 0.38 → 0.35 | 0.17 → 0.13 |

Training steps, M90 alone → M90 with this change (ms):

| model | bfloat16 | float16 |
|---|--:|--:|
| resnet18 b32 | 19.98 → 19.97 | 21.61 → 21.37 |
| resnext50_32x4d b16 | 34.76 → 34.42 | 37.21 → 36.76 |

That is about 1 %. Float32 and MobileNetV2 were unchanged, within the
runs' noise. `test_nn.py` passes on the L40S. Its convolution backward
tests cover 2-D weight gradients with strides and both 16-bit types.

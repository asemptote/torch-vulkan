# Strided transposed convolutions with one tap (M83)

Issue #161, under backward convolution. The input gradient of a
convolution is a transposed convolution. With a stride, `conv_transpose_
forward` either splits it into phases (`conv_transpose_phases`, M46) or
inserts stride − 1 zeros between the gradient's elements and convolves the
full-resolution result. Phases are skipped when they would not save taps,
which is the case for a kernel of size 1 along every strided dim. ResNet's
downsampling convolutions are 1 × 1 with stride 2, so their input
gradients convolved four times as many positions as there were values,
three quarters of them zeros, after first writing those zeros.

## Change

`conv_transpose_single_taps`: when every strided dim's kernel has one tap,
input i reaches output i·s − p alone. The result is then:

- a stride-1 transposed convolution of the input, without zeros (along the
  strided dims it is 1 × 1, padding 0);
- written into every s-th output (a strided copy);
- with the rest of the output zero, or the bias.

Dims without a stride keep their kernel, padding, output padding and
dilation, through the same function. Each output is still computed by one
product, so the values are what the zero-inserted route computed.

## Tests

`test_conv_transpose_single_taps` (`test_nn.py`) runs 1-D, 2-D and 3-D
cases against the CPU, forward and backward:

- strides 2 and 3, padding past the stride, output padding;
- groups, and dilation on a stride-1 dim;
- a 1 × 3 kernel strided only along its 1-tap dim.

`test_strided_1x1_conv_backward` checks the input and weight gradients of
a 1 × 1 stride-2 convolution and that every skipped position is zero. On
the L40S, `test_nn.py`: 190 passed, 13 skipped.

## Measured

L40S, main against this branch, two builds run alternately twice. Input
gradient of the 1 × 1 stride-2 convolution 64 → 128 channels at 56 × 56,
batch 32 (ms, launches):

| dtype | main | branch |
|---|--:|--:|
| float32 | 0.57 (9) | 0.20 (7) |
| bfloat16 | 0.36 (9) | 0.20 (7) |

3 × 3 stride-2 convolutions keep the phase route and are unchanged.
Training steps (forward and backward, 224 × 224), best of two (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 59.20 → 58.37 | 35.12 → 34.69 | 38.68 → 38.31 |
| resnext50_32x4d b16 | 68.45 → 65.21 | 42.90 → 42.07 | 47.29 → 46.29 |
| mobilenet_v2 b32 | 49.48 → 49.35 | 42.36 → 42.34 | 51.31 → 51.26 |

resnext50's downsampling convolutions have the most channels, and its
float32 step is 4.7 % faster. mobilenet_v2 has no strided 1 × 1
convolutions and is unchanged.

# 16-bit convolution backward on cooperative matrices (M76)

Issue #161, the 16-bit follow-ups: "16-bit convolution backward (training)
still widens". `convolution_backward_compute` accepted only the dtypes
`conv_ok` allows without its 16-bit flag, so a float16 or bfloat16 backward
went to the fallback, where `half_via_float` widened grad_output, input and
weight to float32, ran the float32 backward and rounded the gradients.

Its pieces handle 16-bit tensors already: the input gradient is a
(transposed) convolution, which since M62 and M74 keeps 16-bit columns and
runs its product on `gemmcm` where the device has cooperative matrices; the
weight gradient is a batched product of grad_output and the columns (or
`dwconv`'s 16-bit weight-gradient kernel for depthwise convolutions); the
bias gradient a sum, which reads 16 bits and accumulates in float32 (M61).
Each product accumulates in float32 and is rounded once, as the widening
route's, so only the order of the sums differs. So where 16-bit products
run on cooperative matrices, the backward now takes 16-bit tensors as they
are; elsewhere it still widens.

## Measured

L40S, a training step (forward, then backward of the sum of the outputs; no
optimiser), widening backward → this change, same build (ms):

| model (batch) | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 (32) | 59.5 → 59.5 | 52.4 → 38.3 | 55.8 → 41.8 |
| resnext50_32x4d (16) | 76.4 → 76.4 | 77.4 → 56.6 | 81.3 → 60.7 |
| mobilenet_v2 (32) | 50.1 → 50.0 | 55.1 → 48.5 | 62.9 → 57.1 |

A bfloat16 training step of ResNet-18 is now 0.64 of float32's time, where
it was 0.88; ResNeXt-50's 0.74, where it was slower than float32.

## Tests

`test_conv_backward_16bit_cooperative_matrices` (`test_nn.py`, where the
device has the cooperative matrices): float16 and bfloat16, plain, strided,
grouped, depthwise and transposed convolutions, the input, weight and bias
gradients each within half an ulp of the format at the sum's magnitude
against float64 (with grad_output rounded to the format, as the 16-bit
backward receives it). They pass on the L40S.

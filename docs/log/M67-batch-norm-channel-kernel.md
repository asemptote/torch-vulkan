# Batch norm's per-channel arithmetic in one launch (M67)

Issue #161, the 16-bit follow-ups; first listed under "Not done" in M61.
After M61, batch norm's two passes over the input were one kernel each
(`slice_moments` for the batch statistics in training, `slice_affine` for
the output), but everything between them was element-wise ops on vectors of
C values: `var + eps`, `rsqrt`, `weight * invstd`, `mean * scale`,
`bias - …`, and in training the running-statistics update
(`running * (1 - momentum) + batch * momentum`, with the unbiased variance)
and the casts of 16-bit parameters. That was 9 to 13 launches in eval and
about 26 in training, each on a few hundred values: for small and medium
inputs the call was mostly launch overhead.

## Change

`bnparams.slang`, one thread per channel, computes in one launch what those
ops computed: `invstd`, `scale = invstd * weight`, `shift = bias - mean *
scale`, the saved mean and invstd that the backward pass reads, and in
training the new running mean and variance, written in place. A
specialisation constant picks eval or training; flags say which of the
weight, bias and running statistics are present. Variants: `f32` and `f64`
(parameters in the accumulation type) and `f16`/`bf16` (16-bit parameters,
read and written with `load16`/`store16`, arithmetic in float32).

The shaders are compiled with `-fp-mode precise`, so the kernel does each
operation in the same order and precision as the element-wise ops did, and
the results are the same bits: the unary `rsqrt` is `1 / sqrt(x)` in
`_fmath.slang`, scalars (eps, momentum, n/(n-1)) are rounded to the
accumulation type as an element-wise op takes them, and for 16-bit inputs
with 16-bit parameters the mean and invstd are rounded to 16 bits where the
old route cast them.

`bn_coefficients` (`normalization.cpp`) uses the kernel when every defined
parameter is a contiguous vk vector of C values in the expected dtype, and
otherwise returns nothing and `batch_norm_impl` takes the element-wise route
as before. That route is kept, and strided parameters reach it, which is how
the test compares the two.

## Tests

`test_batch_norm_channel_arithmetic_in_one_launch` (`test_nn.py`): float32,
float16, bfloat16 (and float64 where the device has it), with parameters in
the input's dtype, in float32, or absent, in eval and training. It runs
`_native_batch_norm_legit` with contiguous parameters (the kernel) and with
strided copies (the element-wise route) and requires the same bits for the
output, the saved statistics and the updated running statistics, and at
most 2 launches (eval) or 3 (training) on the kernel's route.

## Measured

AMD integrated GPU (Windows), shared with other work, so noisy; best of six
batches of 20 calls; element-wise route (strided parameters) → kernel, in
one build (ms):

| dtype | shape | eval | training |
|---|---|--:|--:|
| float32 | 1 × 64 × 56 × 56 | 0.335 → 0.199 | 0.235 → 0.149 |
| float32 | 32 × 96 × 28 × 28 | 0.598 → 0.426 | 0.732 → 0.631 |
| float32 | 128 × 32 × 112 × 112 | 8.09 → 6.81 | 16.58 → 14.93 |
| bfloat16 | 1 × 64 × 56 × 56 | 0.267 → 0.134 | 0.459 → 0.274 |
| bfloat16 | 32 × 96 × 28 × 28 | 0.412 → 0.385 | 1.169 → 0.587 |
| bfloat16 | 128 × 32 × 112 × 112 | 4.86 → 4.13 | 13.76 → 13.27 |

On the L40S, the same comparison:

| dtype | shape | eval | training |
|---|---|--:|--:|
| float32 | 1 × 64 × 56 × 56 | 0.044 → 0.019 | 0.066 → 0.026 |
| float32 | 32 × 96 × 28 × 28 | 0.050 → 0.025 | 0.080 → 0.042 |
| float32 | 128 × 32 × 112 × 112 | 0.649 → 0.624 | 1.911 → 1.871 |
| bfloat16 | 1 × 64 × 56 × 56 | 0.057 → 0.019 | 0.093 → 0.026 |
| bfloat16 | 32 × 96 × 28 × 28 | 0.062 → 0.025 | 0.101 → 0.042 |
| bfloat16 | 128 × 32 × 112 × 112 | 0.364 → 0.326 | 1.339 → 1.297 |

The gain is largest where the per-channel launches were a large share of
the call: small inputs, and 16-bit training, which also had the parameter
casts. Whole torchvision models on the L40S, batch 8 at 224 × 224, forward
pass without gradients, the same model with its batch-norm parameters and
buffers made strided (element-wise route) → as they are (ms):

| model | float32 eval | float32 training | bfloat16 eval | bfloat16 training |
|---|--:|--:|--:|--:|
| resnet18 | 4.74 → 4.70 | 5.08 → 4.94 | 3.42 → 3.37 | 3.93 → 3.56 |
| resnet50 | 9.73 → 9.43 | 10.64 → 10.01 | 7.54 → 6.99 | 10.45 → 7.50 |
| mobilenet_v2 | 5.63 → 4.21 | 7.98 → 4.95 | 6.51 → 4.21 | 9.65 → 4.96 |

("Training" here is batch norm in training mode: batch statistics and the
running-statistics update.) MobileNetV2 has 52 batch norms on small
feature maps, so it gains most: 25–49 %.

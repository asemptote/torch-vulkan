# Batch norm backward's per-channel arithmetic in one launch (M78)

Issue #161, the 16-bit follow-ups; the backward counterpart of M67. After
M67, a training profile of torchvision models on the L40S had
`native_batch_norm_backward` at 11 launches per call in bfloat16 (8 in
float32): one kernel for the per-channel sums of `grad_output` and
`grad_output * (x - mean)` (`NORMGRAD_STATS`), one for the input gradient
(`NORMGRAD_APPLY_BN`), and between them element-wise ops on vectors of C
values: the weight's cast, `invstd * weight`, `(dot_p * norm) * (invstd *
invstd)`, `sum_g * norm`, `dot_p * invstd` for `grad_weight`, and for
16-bit parameters the casts of `grad_weight` and `grad_bias` back to 16
bits. For the feature maps of a typical network the per-channel launches
were most of the call.

## Change

`NORMGRAD_STATS` reduces each channel in one workgroup, so the workgroup
already holds both sums when it finishes. With the new specialisation
constant `FINISH` (batch norm's training backward only), its thread 0 goes
on to the channel's coefficients from `invstd`, the optional weight and
`norm = 1 / (K L)`, and writes the input gradient's three coefficients,
`grad_weight` and `grad_bias`. With a 16-bit weight (flag `W16`, the 16-bit
kernels only) it reads the weight as it is and also writes `grad_weight`
and `grad_bias` rounded to 16 bits once, which the casts did. The backward
is then two launches: this one and the input gradient's.

The kernel does each operation in the order and precision of the
element-wise ops (`-fp-mode precise`, no fused multiply-adds; `norm`
rounded to the accumulation type as an element-wise op takes a scalar), so
the results are the same bits. The extra fields bring the push constants
to exactly 128 bytes, Vulkan's guaranteed minimum.

`native_batch_norm_backward` (`normgrad.cpp`) takes the fused route in
training when the weight, if any, is a contiguous vector in the
parameters' dtype (float32, or the 16-bit input's own dtype on a device
with 16-bit storage). Eval, strided weights and mixed dtypes take the
separate launches as before; group norm's backward is unchanged.

## Tests

`test_batch_norm_backward_channel_arithmetic_in_one_launch` (`test_nn.py`):
float32, float16, bfloat16 (and float64 where the device has it), with
parameters in the input's dtype, in float32, or absent. It runs the
backward with a contiguous weight (the fused route) and a strided copy
(the separate launches), requires the same bits for all three gradients,
the parameters' dtype for `grad_weight` and `grad_bias`, at most 2
launches on the fused route and fewer than the other route, and closeness
to the CPU's backward from the CPU's own forward statistics.

## Measured

L40S, one build, the old route forced by a temporary switch (removed
before commit); best of five batches of 20 calls of
`native_batch_norm_backward` in training with all three outputs (ms,
launches):

| dtype | shape | separate launches | one launch |
|---|---|--:|--:|
| float32 | 32 × 64 × 56 × 56 | 0.078 (8) | 0.056 (2) |
| float32 | 32 × 256 × 14 × 14 | 0.044 (8) | 0.023 (2) |
| float32 | 32 × 1024 × 7 × 7 | 0.047 (8) | 0.026 (2) |
| float32 | 8 × 96 × 28 × 28 | 0.040 (8) | 0.019 (2) |
| bfloat16 | 32 × 64 × 56 × 56 | 0.091 (11) | 0.060 (2) |
| bfloat16 | 32 × 256 × 14 × 14 | 0.054 (11) | 0.023 (2) |
| bfloat16 | 32 × 1024 × 7 × 7 | 0.058 (11) | 0.026 (2) |
| bfloat16 | 8 × 96 × 28 × 28 | 0.049 (11) | 0.020 (2) |

Each call is about twice as fast. In whole training steps the gain is
small, because convolutions dominate them. Training steps of torchvision
models on the L40S (forward and backward, no optimiser, 224 × 224), best
of two alternating runs of each route (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 59.72 → 59.44 | 52.56 → 52.28 | 55.91 → 55.68 |
| resnext50_32x4d b16 | 85.76 → 85.23 | 86.67 → 86.19 | 90.54 → 89.33 |
| mobilenet_v2 b32 | 49.92 → 49.53 | 52.90 → 52.61 | 60.77 → 60.80 |

That is 0.3–1.3 % off each step, with mobilenet_v2's float16 step
unchanged within noise (its first float16 run of the new route, 69.8 ms,
was an outlier the second did not repeat).

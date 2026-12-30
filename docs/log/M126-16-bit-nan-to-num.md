# 16-bit nan_to_num in one launch (M126)

Issue #75. float16 and bfloat16 `nan_to_num` widened its input to float32,
ran the float32 kernel and narrowed the result: 3 launches, and 2.8 times
float32's time on an AMD integrated GPU. It had its own path rather than
the 16-bit unary kernel (#134) because its default replacements are the
16-bit dtype's largest values, not float32's.

## Change

`nan_to_num_out` now passes those 16-bit defaults to `param_unary_gpu`,
which runs `unary_f16` / `unary_bf16` where the device has 16-bit storage.
The kernel tests the value in float32, which is exact, and writes the
replacement through the kernel's 16-bit store. The store rounds to nearest
even, as the CPU's conversion of the replacement to the dtype does. So a
replacement the dtype cannot hold, such as `nan=0.1` or `posinf=1e10`
(infinity in float16), gives the CPU's bits. Devices without 16-bit storage
keep the widening path.

## Tests

`test_16bit_nan_to_num_one_launch` covers float16 and bfloat16, with the
default replacements and with replacements the dtype cannot hold exactly
(0.1, 1e10, 65520, -70000, 1e-8, -0.0). The input has NaNs and infinities
mixed in. Each call, and the in-place `nan_to_num_`, must be one launch and
give the CPU's bits.

## Measured

AMD integrated GPU (Radeon, Windows), 4096 x 1024, ms per call, median of
five batches of 10:

| dtype | before | after |
|---|--:|--:|
| float32 | 0.53 | 0.52 |
| float16 | 1.45 | 0.56 |
| bfloat16 | 1.43 | 0.48 |

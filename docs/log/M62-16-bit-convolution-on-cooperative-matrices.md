# 16-bit convolution on cooperative matrices (M62)

The third step of #134, after the element-wise ops (M60) and the reductions
and normalisations (M61). With those, 16-bit inference on the L40S was as
fast as float32 but no faster, where CUDA's takes 0.6–0.7 of float32's
time. What was left was convolution: convnextv2 134 ms in bfloat16 against
101 in float32, mobilenetv2 38 against 31. Under autocast, the mixed-dtype
element-wise ops added more.

## Convolution

A trace of the models' kernels showed the cause. Apart from depthwise
convolutions (`dwconv`, which has 16-bit storage) and `conv4s`, which runs
only on GPUs with 16-lane subgroups, a 16-bit convolution widened its input
and weight to float32, built float32 im2col columns, multiplied them with
the float32 GEMM (`gemmsg_f32`; convolutions keep float32 products exact,
`NoTF32Guard`) and cast the result back. That made two extra passes, and
columns twice the size, around a product that the GPU's tensor cores could
do in 16 bits.

Where the device runs 16-bit products on cooperative matrices (`gemmcm`,
float16 and bfloat16, as `mm` and `bmm` already use them), the rows layout
(one group, or one sample) now keeps the columns in 16 bits and runs the
product, with the bias as its beta, on `gemmcm`: products of 16-bit values
are exact in float32, the sum accumulates in float32, and the result is
rounded once, as before, so only the order of the sum differs from the
widening path's. The columns' positions are padded to a multiple of 8, so
that `gemmcm` stages them in 16-byte pieces. Grouped convolutions with a
batch (the columns layout, whose bias is a separate addition) and GPUs
without cooperative matrices keep the widening path; so does AMD's RDNA2,
which has none.

Accuracy against float64 on the L40S: every case (1-D, 2-D and 3-D;
strides, dilation, padding, groups with one sample, bias or none) within
0.42 of an ulp of the format at the sum's magnitude, in float16 and
bfloat16.

On the L40S, single convolutions of the models' shapes (ms, best of 5
batches of 10):

| x, weight, stride | float32 | float16 (widening before) | bfloat16 (widening before) |
|---|---|---|---|
| [128, 3, 224, 224], [80, 3, 4, 4], 4 | 1.34 | 0.58 (1.80) | 0.50 (1.82) |
| [128, 80, 56, 56], [160, 80, 2, 2], 2 | 1.92 | 0.62 (2.32) | 0.59 (2.32) |
| [128, 32, 112, 112], [16, 32, 1, 1], 1 | 2.07 | 1.24 (2.81) | 1.12 (2.81) |
| [128, 96, 56, 56], [24, 96, 1, 1], 1 | 1.31 | 0.67 (1.72) | 0.63 (1.72) |
| [128, 3, 224, 224], [32, 3, 3, 3], 2 | 2.57 | 1.45 (3.21) | 1.28 (3.21) |
| [32, 64, 56, 56], [64, 64, 3, 3], 1 | 1.99 | 0.96 (2.07) | 0.94 (2.06) |

## Mixed-dtype element-wise ops

Under autocast, convnextv2's residual adds and its global response
normalisation's scale take a float16 tensor and a float32 one into a
float32 result. The binary kernels widened the 16-bit operand into a float32
copy first: `add(f16, f32)` 66.6 ms and `mul` 53.0 there, against 33.6 and
21.5 in bfloat16. `binary.slang` gains four variants: `f16a` and `bf16a`
read a 16-bit a with b and the result float32, and `f16b` and `bf16b` read a
16-bit b. They compute as the float32 kernel does, on the operand widened
as it is loaded, in one launch and with the widening path's bits (add, sub,
mul, div, maximum, pow, atan2, in place too, with NaN, infinities, ±0 and
denormals among the inputs, on the AMD iGPU). In convnextv2 under AMP:
`add(f16, f32)` 66.6 → 35.5 ms, `mul(f16, f32)` 53.0 → 25.1.

## Results

On the L40S (driver 615.71.09), `tools/dev/prof.py`, whole forward pass
(median, ms), with M61 → with this change (float32 for reference):

| model (batch) | float32 | bfloat16 | AMP |
|---|---|---|---|
| convnextv2_nano (128) | 237 | 238 → 164 | 347 → 216 |
| mobilenetv2_100 (128) | 44.4 | 42.9 → 24.4 | 44.2 → 26.9 |
| resnet18 (16) | 10.8 | 11.2 → 6.8 | 11.5 → 7.2 |

Since #128's benchmarks (#134: bfloat16 1.15 and AMP 1.22 times float32's
time, geomean), 16-bit inference on vk now takes 0.55–0.69 of float32's
time in bfloat16 and 0.61–0.91 under AMP on these models, about CUDA's
ratio (0.6–0.7). Convolution in convnextv2 is 59.8 ms in bfloat16, against
101 in float32.

`test_nn.py`'s `test_conv_16bit_cooperative_matrices` (where the device has
the cooperative matrices) checks the launches and the accuracy;
`test_elementwise.py`'s `test_16bit_float32_mixed_one_launch` the mixed ops.

## Not done (#134)

- The columns layout (grouped convolutions with a batch) in 16 bits: its
  bias would need to join the product's sum.
- 16-bit convolution on GPUs without cooperative matrices (AMD RDNA2,
  Intel, lavapipe) still widens; a 16-bit storage GEMM computing in
  float32 would save the copies there.
- Under AMP, autocast's casts (`_to_copy`, 37.6 ms in convnextv2), which
  CUDA makes too, and convnextv2's float32 `addcmul`.
- Convolution backward (training) still widens 16-bit inputs.

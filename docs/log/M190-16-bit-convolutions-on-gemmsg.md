# M190: 16-bit convolutions on gemmsg

Issues #161 and #75. On GPUs without 16-bit cooperative matrices, float16
and bfloat16 convolutions ran in float32. `conv_forward` widened x, w and
the bias and convolved in float32, and the backward went through
`half_via_float`, which widened g, x and w for the whole op. A bfloat16
ResNet-18 training step on the AMD test GPU (batch 8, 112 × 112) spent
about three quarters of its time in convolutions. A launch trace of one
512-channel 3 × 3 backward at 4 × 4 showed widening copies of each input,
float32 columns and products, and narrowing copies of each result.

M128 gave `gemmsg.slang` float16 and bfloat16 instances whose results have
the bits of the float32 product of widened copies, and M171 did the same
for products split along k. With both, the convolution's columns and
products can stay 16-bit and give the bits of the route they replace.

## Change

`conv16_gemmsg(t)` says where this applies. That is where gemm() runs
16-bit products on gemmsg (its float32 lanes, the 16-bit kernel's subgroup
size), the dtype has 16-bit storage and `dwconv`'s 16-bit instances, and
there are no 16-bit cooperative matrices. So NVIDIA's route (cooperative
matrices) and Arm's (gemm4s) are unchanged. It is on by default on AMD
only, the GPU where it was measured faster (see Results).
`TORCH_VK_CONV16=gemmsg` turns it on wherever it runs, and
`TORCH_VK_CONV16=widen` turns it off.

- **Forward.** `conv_forward` keeps 16-bit inputs that reach its im2col
  columns 16-bit (`conv16_columns`): 16-bit columns, then `bmm`/`baddbmm`,
  which gemm() runs on gemmsg's 16-bit instances with the bias as beta.
  Where the float32 widening would have taken another route, it still
  widens. That covers `conv4s` on Intel, where the 16-bit type doesn't take
  it, and the 1 × 1 pointwise products, which are float32 only without
  cooperative matrices.
- **Backward.** `convolution_backward_compute` takes 16-bit inputs here, as
  it did for cooperative matrices, instead of leaving them to
  `half_via_float`. The weight gradient takes float32's routes, not the
  cooperative-matrix ones, so the products are the same.
  `pointwise_weight_grad` and the batch-split path (columns past 32-bit
  offsets) run on widened copies, as before, since they sum per-sample
  products. The input gradient is `conv_transpose_forward` and so
  `conv_forward`'s routes. The bias gradient is a 16-bit sum, accumulated
  in float32 and rounded once.

## Results

AMD test GPU, bfloat16, batch 8, ms, best of 3 runs alternating with
`TORCH_VK_CONV16=widen`, with M171's 16-bit split-k:

| convolution | forward, widened | forward, 16-bit | backward, widened | backward, 16-bit | launches (backward) |
|---|--:|--:|--:|--:|--:|
| 64 → 64, 28 × 28 | 1.49 | 1.42 | 3.99 | 3.54 | 16 → 13 |
| 128 → 128, 14 × 14 | 1.40 | 1.33 | 3.34 | 2.92 | 17 → 14 |
| 256 → 256, 7 × 7 | 1.30 | 1.24 | 3.08 | 2.46 | 16 → 13 |
| 512 → 512, 4 × 4 | 1.55 | 1.29 | 4.41 | 3.20 | 16 → 13 |
| 64 → 128, stride 2 | 1.01 | 0.86 | 2.45 | 2.27 | 18 → 15 |
| 128 → 256, stride 2 | 0.86 | 0.75 | 2.91 | 2.41 | 18 → 15 |
| 256 → 512, stride 2 | 0.97 | 0.73 | 5.01 | 3.91 | 18 → 15 |
| stem, 3 → 64, 7 × 7, stride 2 | 1.83 | 1.32 | 2.62 | 2.35 | 9 → 7 |
| 1 × 1, 64 → 128, stride 2 | 0.32 | 0.23 | 0.84 | 0.64 | 14 → 11 |

Every shape is faster, the backward by 10–29%.

Intel HD 530 (Mesa), the same shapes with `TORCH_VK_CONV16=gemmsg`: the
forward is within ±6% of the widened route, but two backward shapes are
slower, 64 → 64 at 28 × 28 (17.60 → 20.07 ms, +14%) and the stem
(21.83 → 24.53 ms, +12%), though the backward saves 3 launches. There
`conv4s` takes the input gradient in both modes (`conv4s_bf16` against
`conv4s_f32`), and the weight gradient is `gemmsg_bf16` against
`gemmsg_f32`; one of the 16-bit kernels is slower than its float32 one
on that GPU. So the default stays widened there.

Without M171, most of these products split along k and widened their
operands inside matmul. Those operands are the columns, larger than the
inputs, so the route was slower than widening the whole op.

## Open question

Why are `conv4s_bf16` or `gemmsg_bf16` slower than their float32 instances
on the HD 530? Seen above: two backward shapes 12–14% slower with the
16-bit route, though it saves 3 launches. Not changed here, because the
gemmsg kernels are shared with the 16-bit matrix products (M128, M171). A
per-kernel trace of both modes on that GPU would say which kernel it is.
If it is fixed, the default could include Intel.

M193 looked: `conv4s_bf16` spilled accumulators in its inner loop, and a
smaller tile for 16-bit storage fixed most of that; `gemmsg_bf16` is still
8–12% slower than `gemmsg_f32` there, cause not found. With M193 the
16-bit route is within 5% of the widened one on Intel, either way, so the
default stays AMD-only.

## Tests

`test_conv16_bits_of_the_float32_route` takes 13 convolutions in bfloat16
and float16: 3 × 3 at stride 1 and 2, few positions with a long k, the
stem, 1 × 1 (64 outputs, and 12, which float32 takes pointwise), grouped,
depthwise, dilated, transposed, 1-D, 3-D and one sample, some with a bias.
The output and the input, weight and bias gradients must equal the
widened route's bit for bit (`torch.equal`). It skips where 16-bit products
run on cooperative matrices or on Arm, whose 16-bit sums differ by design.
`test_conv16_gemmsg_switched_on` reruns it with `TORCH_VK_CONV16=gemmsg`
in a subprocess, where the route is not the default (Intel).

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
matrices) and Arm's (gemm4s) are unchanged. `TORCH_VK_CONV16=widen` turns
it off.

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

RESULTS

Without M171, most of these products split along k and widened their
operands inside matmul. Those operands are the columns, larger than the
inputs, so the route was slower than widening the whole op.

## Tests

`test_conv16_bits_of_the_float32_route` takes 13 convolutions in bfloat16
and float16: 3 × 3 at stride 1 and 2, few positions with a long k, the
stem, 1 × 1 (64 outputs, and 12, which float32 takes pointwise), grouped,
depthwise, dilated, transposed, 1-D, 3-D and one sample, some with a bias.
The output and the input, weight and bias gradients must equal the
widened route's bit for bit (`torch.equal`). It skips where 16-bit products
run on cooperative matrices or on Arm, whose 16-bit sums differ by design.

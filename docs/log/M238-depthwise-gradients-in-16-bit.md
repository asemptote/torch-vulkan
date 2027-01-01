# M238: 16-bit depthwise gradients without widening

Part of #161, after M235–M237. Where 16-bit products run neither on
cooperative matrices nor on gemmsg's 16-bit instances (the HD 530 among
them), `convolution_backward` in float16 or bfloat16 went through
`half_via_float`: x, the output's gradient and the weight cast to float32,
the float32 kernels, and the gradients cast back. For MobileNetV2's
depthwise layers that made the 16-bit gradients slower than the float32
ones on the HD 530 for half the bytes: the casts read and wrote x and the
gradient once more each. The trace of a bfloat16 stride-2 input gradient
showed three casts in, `dw2dx_f32_k3`, and one cast out.

## Change

The dw2d kernels (`dw2d.slang`, `dw2dw.slang`, `dw2dx.slang`) have 16-bit
variants: they load 16-bit, sum in float32 and round once to the dtype,
with the same rounding as the cast kernel (to nearest even; NaN to
PyTorch's quiet NaN). Widening is exact, so the float32 kernels on widened
tensors followed by that cast give the same bits.

So `convolution_backward` now takes 16-bit depthwise convolutions in
16-bit storage where `dw2d_backward16` says the dw2d kernels take all of
their gradients: where `dw2d_wanted()`, a 2-D depthwise convolution with
a square 3 × 3, 5 × 5 or 7 × 7 kernel, dilation 1, stride 1 or 2 (stride
2 only where MODE 4 is the strided input gradient's route, as dw2dx.slang
runs there), padding at least 0. The bias's gradient is summed in float32
and rounded once, as before. Where a size limit turns a kernel down, the
route it falls to (dwconv.slang's modes) also sums in float32 and rounds
once.

`test_conv_depthwise2d_backward_16bit` checks all three gradients of every
case of M235's and M237's tests, in float16 and bfloat16, against the
float32 route on the widened tensors and a rounding cast: equal. It also
checks from the trace that the dw2d kernels' 16-bit variants ran.

(Later, from a run on the 680M: the trace check asked for two dw2d
kernels in every case, and the case of one channel has only one there. One
channel in one group is an ungrouped convolution too, and where the GPU
has cooperative matrices (the 680M, the L40S; not the HD 530, where this
was measured) the 16-bit backward takes that route's weight gradient:
`convcmw`, whose pieces' float32 sums are added in float32 (`reduce_f32`)
and rounded once (`cast_f32_f16`). That is the usual accumulation, not a
widened route, and the gradients are still equal to the widened ones. The
test now asks for one dw2d kernel (the input's gradient) in that case, two
elsewhere, and still for none of their float32 variants.)

## Measured

HD 530 (Mesa 26.0.8), `TORCH_VK_DW2D=1` both ways: M237's branch built
31 Dec 12:04 (widened) against this one built 12:53 (16-bit), alternating,
two rounds each (13:01–13:17). MobileNetV2's depthwise layers (batch 8,
224²; M235's method, totals over the layers times their counts) and its
training step (best of 5 × 3):

| | widened | 16-bit | float32 (M237) |
|---|--:|--:|--:|
| bfloat16 input gradients | 60.8, 60.1 ms | 24.3, 24.1 | 22.0 |
| bfloat16 weight gradients | 46.4, 45.3 | 27.7, 27.9 | 23.9 |
| bfloat16 step | 667.1, 670.9 | 642.4, 642.8 | 566 |
| float16 input gradients | 64.1, 63.7 | 27.4, 27.6 | |
| float16 weight gradients | 49.3, 49.4 | 27.2, 27.2 | |
| float16 step | 696.9, 697.0 | 669.3, 669.6 | |

So the 16-bit gradients now take about float32's time, as the 16-bit
forward did (M235); being 16-bit storage does not yet make them faster.
The 16-bit steps stay slower than float32's: the other layers still widen.

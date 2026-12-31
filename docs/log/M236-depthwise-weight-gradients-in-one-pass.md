# M236: depthwise weight gradients in one pass

Part of #161, after M235 (depthwise convolutions in strips). The weight's
gradient of a depthwise convolution ran on `dwconv.slang`'s MODE 2 (M92):
a workgroup per (tap, channel, piece of the batch), each summing its tap's
products over the piece's positions. So each of the K² taps passed over x
and the output's gradient g once: nine passes for a 3 × 3 kernel, each
finding its positions with a run-time bounds test. On the HD 530
MobileNetV2's depthwise weight gradients (float32, batch 8) moved 1.6–3.2
GB/s at stride 1, against 16–20 for a copy of the same bytes.

## Change

`dw2dw.slang` takes the weight gradients of the convolutions `dw2d.slang`
takes (square 3 × 3, 5 × 5 or 7 × 7 kernel, stride 1 or 2, dilation 1;
float32, float16, bfloat16; K and S compiled in, 18 variants). A workgroup
per (piece, channel) goes once over its piece of the channel's strips (4
outputs down a column, as M235's forward), each lane keeping all K² sums
in registers: for each strip it loads its 4 gradients, then the
(R - 1) S + K input rows under them once, K values each, and adds each
product into its tap's sum. The 64 lanes' sums of each tap are then added
in lane order, and the pieces (enough for about 1024 workgroups) are
summed by the host in float32 and rounded once to the dtype.

The summation order differs from MODE 2's, so the bits do too (MODE 2
also sums in pieces, in a different order). `test_conv_depthwise2d_weight_grad`
checks every case of M235's test against float64: within one rounding to
the dtype plus n 2^-24 Σ|g x| per tap, n bounding the longest chain of
float32 additions (a lane's strips, the 64 lanes, the pieces).

It runs where `dw2d_wanted()` (Intel by default, `TORCH_VK_DW2D`), before
MODE 2; elsewhere MODE 2 runs as before.

## Measured

HD 530 (Mesa 26.0.8), built 31 Dec 11:37 (this branch on #316), timed
11:45–11:49; same layers and method as M235 (alone, best of 7 × 10;
GB/s count x and g once):

| layer (C @ H, stride, count) | MODE 2 | dw2dw | copy |
|---|--:|--:|--:|
| 32 @ 112, s1, 1 | 8.10 ms (3.2 GB/s) | 2.62 (9.8) | 1.41 (18.2) |
| 96 @ 112, s2, 1 | 6.27 (7.7) | 2.74 (17.6) | 2.40 (20.1) |
| 144 @ 56, s1, 2 | 9.10 (3.2) | 2.83 (10.2) | 1.60 (18.1) |
| 144 @ 56, s2, 1 | 2.66 (6.8) | 1.34 (13.5) | 1.02 (17.8) |
| 192 @ 28, s1, 2 | 3.26 (3.0) | 1.30 (7.4) | 0.55 (17.6) |
| 192 @ 28, s2, 1 | 1.12 (5.4) | 0.84 (7.2) | 0.33 (18.5) |
| 384 @ 14, s1, 4 | 1.97 (2.4) | 0.87 (5.5) | 0.26 (18.5) |
| 576 @ 14, s1, 2 | 2.88 (2.5) | 1.16 (6.2) | 0.39 (18.5) |
| 576 @ 14, s2, 1 | 1.21 (3.7) | 0.65 (7.0) | 0.24 (18.7) |
| 960 @ 7, s1, 2 | 1.89 (1.6) | 0.84 (3.6) | 0.19 (16.3) |
| all, times count | 61.5 | 23.9 | 11.9 |

bfloat16 (11:52–12:01): MODE 2 86.2 ms, dw2dw 46.5, copy 11.7. The
16-bit times are not this kernel's: where 16-bit products run neither on
cooperative matrices nor on gemmsg (the HD 530), `convolution_backward` in
16-bit widens x and the gradient to float32, runs `dw2dw_f32`, and casts
back, so the casts take most of the time. M238 runs the 16-bit variants
directly.

MobileNetV2 training step (batch 8, 224², SGD with momentum; M235's
method), this branch built 11:37, two alternating rounds (12:38–12:41):

| | `TORCH_VK_DW2D=0` | `=1` |
|---|--:|--:|
| float32 | 670.3, 670.4 ms | 586.3, 588.4 |
| bfloat16 | 779.2, 779.6 | 690.4, 692.5 |

With M235 alone the float32 step was 621–654 ms, so the weight gradients
take another 35–65 ms off it. These rounds agreed within 0.4%, closer
than M235's did.

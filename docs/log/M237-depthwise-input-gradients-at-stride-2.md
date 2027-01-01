# M237: depthwise input gradients at stride 2, in blocks

Part of #161, after M235 (depthwise convolutions in strips) and M236
(their weight gradients). At stride 2 the input's gradient of a depthwise
convolution ran on `dwconv.slang`'s MODE 4 (M191): an invocation per block
of stride-many input elements, each finding its taps and their output
positions with run-time divisions and bounds tests. On the HD 530
MobileNetV2's four stride-2 depthwise layers (float32, batch 8) moved
2.7–2.9 GB/s, against 18–20 for a copy of the same bytes, and took 27 ms
of the 71 ms the depthwise input gradients took in all.

## Change

`dw2dx.slang` takes the input gradients of the stride-2 convolutions
`dw2d.slang` takes (square 3 × 3, 5 × 5 or 7 × 7 kernel, dilation 1,
padding at least 0; float32, float16, bfloat16; K compiled in, 9
variants). A lane computes a block of 8 input rows × 2 columns, placed so
that its rows alternate between the two row phases and its two columns
are one of each column phase, all known when it is compiled. The block's
elements need output-gradient rows `oh0 - (K - 1) / 2 .. oh0 + 3` and
columns `ow0 - (K - 1) / 2 .. ow0`: the lane loads each once, going up the
rows, and adds each row's products into the elements it reaches.

Going up the rows is going up an element's taps `kh = (ih + ph) % 2, + 2,
…`, and along a row's columns down from `ow0` its taps `kw` ascend. So each
element sums its taps in MODE 4's order (kh outer, kw inner, ascending,
from zero, taps outside the gradient skipped), and the results are MODE
4's bit for bit. `test_conv_depthwise2d_bit_identical` now also compares
the stride-2 input gradients of both routes (`TORCH_VK_DW_INPUT_GRAD=block`
in both, so that it runs everywhere): odd and even sizes, padding 0 to 3
of either parity on each axis, the three K, 16-bit, many blocks a plane,
and an infinite and a NaN weight.

It runs where `dw2d_wanted()` (Intel by default, `TORCH_VK_DW2D`) and MODE
4 is the route (`TORCH_VK_DW_INPUT_GRAD`, by default on AMD and Intel);
elsewhere MODE 4 runs as before.

## Measured

HD 530 (Mesa 26.0.8), built 31 Dec 12:04 (this branch, on M236's), timed
12:05–12:20; same layers and method as M235 (alone, best of 7 × 10; GB/s
count x and the output once). Two rounds each way, alternating; the
rounds agreed within 1%.

| layer (C @ H, count) | MODE 4 | dw2dx | copy |
|---|--:|--:|--:|
| 96 @ 112, 1 | 16.87 ms (2.9 GB/s) | 3.39 (14.2) | 2.40 (20.1) |
| 144 @ 56, 1 | 6.34 (2.9) | 1.37 (13.2) | 0.99 (18.3) |
| 192 @ 28, 1 | 2.20 (2.7) | 0.59 (10.2) | 0.35 (17.3) |
| 576 @ 14, 1 | 1.67 (2.7) | 0.39 (11.5) | 0.25 (18.3) |
| all four | 27.1 | 5.74 | 3.99 |

bfloat16, same layers (12:12–12:19): MODE 4 41.3 ms, dw2dx 20.0, copy
3.9. As with M236's weight gradients, bfloat16 takes far longer than
float32 for half the bytes (and so does the stride-1 input gradient, 40
ms against float32's 16): the backward widens 16-bit tensors to float32
here and casts back (M238).

All of MobileNetV2's depthwise input gradients, float32: 71.4 ms with
`TORCH_VK_DW2D=0`, 22.0 ms with it on (M235 and this); bfloat16 109.7 and
60.0.

MobileNetV2 training step (batch 8, 224², SGD with momentum; M235's
method), this branch built 12:04, two alternating rounds (12:41–12:44):

| | `TORCH_VK_DW2D=0` | `=1` |
|---|--:|--:|
| float32 | 670.1, 670.0 ms | 566.1, 566.7 |
| bfloat16 | 777.7, 779.9 | 671.0, 670.6 |

With M235 and M236 alone (same session, 12:38–12:41) the steps were 586–588
and 690–693 ms, so this takes another 20 ms off each: 14–16% of the step
in all with the three kernels.

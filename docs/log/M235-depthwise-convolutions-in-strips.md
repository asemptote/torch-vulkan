# M235: depthwise convolutions in strips

Part of #161. Depthwise convolutions (one input and one output channel per
group: MobileNet's 3 × 3 layers) ran on `dwconv.slang`'s MODE 0, one
invocation per output. Each invocation finds its place with eight integer
divisions, then loops over its taps at run time, testing each against the
input's bounds and loading the weight and the input value from memory.
On the HD 530 that moved MobileNetV2's depthwise layers (float32, batch 8)
at about 3.2 GB/s at stride 1, against 16–20 GB/s for a copy of the same
bytes. Forward and the stride-1 input gradient (a depthwise convolution of
the gradient by the flipped kernel) took 116 ms of a 670 ms training step.

## Change

`dw2d.slang` takes 2-D depthwise convolutions with a square 3 × 3, 5 × 5
or 7 × 7 kernel, stride 1 or 2 (the same along both dims) and dilation 1,
in float32, float16 and bfloat16. K and S are compiled in (axis `KS`, 6
values, 18 variants with the dtypes), so the loops over the taps unroll
and the weights, the window and the sums stay in registers. Each lane
computes a strip of R = 4 outputs one above the other in a column: it
loads the channel's K² weights once and goes down the (R - 1) S + K input
rows under the strip once, loading each row's K values and adding them to
the outputs whose taps they are. Neighbouring lanes take neighbouring
columns, so each load of a subgroup reads consecutive addresses. The grid
is (strips of a plane in groups of 64, channel, sample), and a strip's row
block and column come from a float reciprocal corrected to the exact
quotient, without integer divisions.

Each output sums its taps exactly as MODE 0 does: kh outer, kw inner,
from zero, with fused multiply-adds, taps outside the input skipped (not
multiplied by zero: an infinite or NaN weight does not reach the outputs
whose window meets it only in the padding), and the bias added last. So
the results are MODE 0's, bit for bit, and
`test_conv_depthwise2d_bit_identical` checks that both routes give the same
bits for every dtype, kernel size, stride, odd and even sizes, padding
(negative padding included, as the input gradient makes it), bias, and
infinite and NaN weights.

`conv_depthwise` tries `dw2d` before MODE 0, which covers the forward and
the stride-1 input gradient. It needs fewer than 2^22 strips a plane and at
most 65535 channels and samples. By default it runs on Intel, where it was
measured; the AMD GPU here was not available. `TORCH_VK_DW2D=0` or `1`
turns it off or on everywhere. slangc takes 0.3–0.9 s a variant (MODE 0's
`dwconv` takes 0.4 s).

## Measured

HD 530 (Mesa 26.0.8), this branch's kernel built 31 Dec 11:08, timed
11:12. MobileNetV2's depthwise 3 × 3 layers at batch 8,
224² input, each timed alone (best of 7 × 10 after 3 warm-ups); GB/s count
the input and the output once; copy is `clone` of a tensor of the same
bytes in all.

| layer (C @ H, stride, count) | MODE 0 fwd | dw2d fwd | MODE 0 dx | dw2d dx | copy |
|---|--:|--:|--:|--:|--:|
| 32 @ 112, s1, 1 | 7.85 ms (3.3 GB/s) | 2.54 (10.1) | 7.87 | 2.58 | 1.40 (18.3) |
| 96 @ 112, s2, 1 | 6.03 (8.0) | 2.51 (19.2) | 16.87 | 16.87 | 2.39 (20.2) |
| 144 @ 56, s1, 2 | 8.82 (3.3) | 2.89 (10.0) | 8.84 | 2.88 | 1.58 (18.3) |
| 144 @ 56, s2, 1 | 2.30 (7.9) | 1.08 (16.8) | 6.34 | 6.33 | 1.01 (17.9) |
| 192 @ 28, s1, 2 | 2.98 (3.2) | 1.08 (8.9) | 3.01 | 1.14 | 0.54 (17.8) |
| 192 @ 28, s2, 1 | 0.81 (7.5) | 0.61 (9.8) | 2.20 | 2.21 | 0.32 (18.6) |
| 384 @ 14, s1, 4 | 1.49 (3.2) | 0.63 (7.6) | 1.54 | 0.68 | 0.26 (18.9) |
| 576 @ 14, s1, 2 | 2.24 (3.2) | 0.91 (7.9) | 2.28 | 0.97 | 0.41 (17.8) |
| 576 @ 14, s2, 1 | 0.63 (7.1) | 0.42 (10.9) | 1.69 | 1.67 | 0.25 (17.8) |
| 960 @ 7, s1, 2 | 0.96 (3.1) | 0.54 (5.6) | 1.04 | 0.54 | 0.19 (15.7) |
| all, times count | 53.6 | 20.5 | 71.5 | 43.5 | 11.8 |

A second alternation gave the same within 2%. The stride-2 input
gradients (27 ms) are unchanged: they take MODE 4 (M191), the next piece
of this work.

In 16-bit (same build and layers, 11:00):

| | MODE 0 fwd | dw2d fwd | MODE 0 dx | dw2d dx |
|---|--:|--:|--:|--:|
| bfloat16 | 57.4 ms | 23.6 | 109.7 | 81.4 |
| float16 | 58.3 | 25.3 | 113.6 | 85.2 |

MobileNetV2 training step (batch 8, 224², SGD with momentum), best of 5 × 3
after 3 warm-ups, two alternating rounds (11:15–11:24):

| | MODE 0 | dw2d |
|---|--:|--:|
| float32 | 670.0, 671.4 ms | 621.3, 653.6 |
| bfloat16 | 779.4, 786.4 | 725.6, 745.4 |

The layers alone account for 61 ms in float32; the steps gained 17–49 ms,
varying more between rounds than the layers do.

## What else was tried

The forward still takes about 1.7 times a copy of its bytes at stride 1.
On the HD 530 its time per output stayed near 0.8 ns through every change
below, so what bounds it is not yet clear:

| variant (float32 fwd, all layers) | ms |
|---|--:|
| strips along a row, R = 1 / 2 / 4 / 8 (run-time taps) | 39.7 / 27.2 / 21.9 / 27.4 |
| the same, R = 4, with a test-free path for strips inside the input | 28.8 |
| strips down a column, R = 2 / 4 | 27.0 / 21.7 |
| taps, stride and R compiled in, loops unrolled | 21.7 |
| no integer divisions (3-D grid, corrected reciprocal) | 20.5–20.7 |
| strips along a row, windows and outputs as 4-value vectors | 21.7 |
| tiles of the input in shared memory, 64 lanes a tile | 63.3 |

The kernel kept is the plainest of the fastest: columns, compiled taps,
no divisions, no vectors or shared memory.

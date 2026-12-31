# M204: grouped weight gradients with 8 channels a group

Issue #161, after M194. ResNeXt-50 (32 × 4d)'s second stage has 256
channels in 32 groups: 8 input and 8 output channels a group. Its weight
gradient took `dwconv.slang`'s direct sums (MODE 2, M92), which read the
input and the output's gradient again for every weight element. On the
HD 530 that's bandwidth-bound at about 32 ms whatever the layer (256 at
28², batch 8), against 7 ms for the forward; on the AMD test GPU about
3 ms against 2 ms. M194's `gwgrp` tiles (16 or 32 rows, 144 columns) are
half or more empty with 8 rows, and were within noise of MODE 2 on AMD.

## Change

`gwgrp8.slang`: M194's product per group, sized for 8 rows. A workgroup
of 64 invocations (8 × 8) takes one group, 72 columns (c, t) of its 8 K
(one block for 3 × 3) and a piece of the N OH OW positions. Per chunk of
32 positions it stages in shared memory:

- the output gradient's 8 × 32 block;
- the columns' 32 × 72 block, read from the input with zeros outside it,
  position-major.

While staging, neighbouring invocations take neighbouring positions of a
column, so that their loads of the input are neighbours. The column
decodes (channel, kh, kw) are made once per workgroup and the positions'
once per chunk. Invocation (ty, tx) sums all 8 rows against columns
4 tx … 4 tx + 3, 32 + 4 tx … 32 + 4 tx + 3 and 64 + tx (two float4 reads
and one more per position) over positions ty, ty + 8, … of the chunk.
The 8 partial sums are added in shared memory in order of ty. As in M194
each piece writes float32 sums to [pieces, Co, Cg K], the host adds them
up over the pieces in a fixed order and rounds once, and 16-bit operands
are widened as loaded, so float16 and bfloat16 give the float32 kernel's
sums of their widened copies (M190's 16-bit route on AMD keeps the bits
of its widened one).

`conv_grouped_weight_grad_tiles` takes groups of exactly 8 input and 8
output channels with `gwgrp8`, by default on AMD and Intel where `gwgrp`
runs, and now runs before MODE 2. `TORCH_VK_GWG_SMALL=1` turns it on
wherever `gwgrp` runs, and `=0` off. The pieces' positions are rounded up
to a multiple of 32 (256 by default). Groups of 4 keep MODE 2.

The float32 bits of 8-a-group gradients change from MODE 2's (a different
order of summation); both are within the test's half an ulp of the
float64 result's magnitude.

## What was tried

- One kernel with M194's tiles and an 8-row variant, every variant with
  the float4 reads and the neighbouring loads above. On the HD 530 the
  8-row variant was faster, but the 16-row one (512 at 14²) went from
  10.6 to 14.3 ms, and on AMD neither changed. So `gwgrp.slang` stays
  M194's and the 8-row tile has its own kernel.
- The first 8-row tile staged a column per invocation (scattered loads of
  the input): 36 ms against MODE 2's 32 on the HD 530, 52 against 33 at
  stride 2, and 104 against 31 with 4 channels a group. Neighbouring
  loads made it faster than MODE 2 at 8.
- 4 channels a group (128 at 56²) with the 8-row tile: half its rows and
  more empty, 80 ms against 31 on the HD 530, 6.6–9.9 against 2.9–3.2 on
  AMD. Not taken.

## Results

Weight gradients, ms, 32 groups of 8, 3 × 3, best of 10 after a warm-up.
HD 530: three runs under the lab's exclusive lock with the load average
under 1.5, within 0.1 ms of each other (the first shown). AMD: the second
of two runs (the first run's timings were up to 6 times slower, as in
M190).

| layer | GPU | dtype | MODE 2 | `gwgrp8` | forward |
|---|---|---|--:|--:|--:|
| 256 ch, 28², batch 8 | HD 530 | float32 | 32.29 | 24.59 | 6.99 |
| 256 ch, 56², stride 2 | HD 530 | float32 | 32.98 | 28.12 | 26.93 |
| 256 ch, 28², batch 16 | HD 530 | float32 | 63.86 | 48.42 | 13.80 |
| 256 ch, 28², batch 8 | HD 530 | bfloat16 | 33.71 | 25.93 | 5.50 |
| 256 ch, 56², stride 2 | HD 530 | bfloat16 | 36.16 | 31.25 | 30.14 |
| 256 ch, 28², batch 16 | HD 530 | bfloat16 | 66.64 | 51.16 | 10.87 |
| 256 ch, 28², batch 8 | AMD | float32 | 3.11 | 2.20 | 1.92 |
| 256 ch, 56², stride 2 | AMD | float32 | 3.02 | 2.50 | 2.20 |
| 256 ch, 28², batch 16 | AMD | float32 | 6.07 | 4.43 | 3.81 |
| 256 ch, 28², batch 8 | AMD | bfloat16 | 3.10 | 2.20 | 1.79 |
| 256 ch, 56², stride 2 | AMD | bfloat16 | 3.11 | 2.47 | 1.91 |
| 256 ch, 28², batch 16 | AMD | bfloat16 | 5.74 | 4.23 | 3.57 |

The gradient is 23–24% faster at stride 1 and 13–15% at stride 2 on the
HD 530, 17–29% on AMD. M194's 16-row tile is unchanged (512 at 14² on the
HD 530: 10.69 ms, M194 10.60).

On the HD 530 the gradient is still 3.5 to 4.7 times the forward at
stride 1. The kernel compiles SIMD8 there, 7436 instructions (the staging
loops unrolled), no spills; slangc peaks at 233 MB. The rest of the gap
is a next step: the 32 × 72 staged block is 9 KB of the HD 530's 64 KB
shared memory a subslice, and a larger chunk or two groups a workgroup
are untried.

A ResNeXt-50 training step at 112 × 112, batch 4, on the HD 530, where
the second stage is at 14² (ms, two runs each, exclusive lock): float32
560.8–562.0 before, 554.7–555.1 after; bfloat16 633.5–637.6 before,
624.7–631.0 after. About 1%: the 8-a-group layers are a small part of
the step at this size.

Not measured on the L40S or H100 (cluster unavailable): there M113's
implicit product takes 16-bit grouped gradients of 8 channels a group,
and float32 keeps the default until it's measured.

## Tests

- `test_conv_grouped_weight_grad` gains 9 samples with 8 a group (7 pieces
  of the positions, the last ending part-way through a chunk) and 16
  groups of 8 at stride 2; its earlier case with 8 a group and dilation 2
  now takes `gwgrp8` on AMD and Intel.
- `test_conv_grouped_weight_grad_gwgrp_switched_on` also sets
  `TORCH_VK_GWG_SMALL=1`, which covers CI's lavapipe.
- `test_conv16_bits_of_the_float32_route` gains a grouped case with 8 a
  group: the 16-bit route's gradients equal the widened route's bit for
  bit.

Against the CPU in float64 (8 a group: 256 channels at 14², stride 2,
5 × 5 with dilation 2, 3 × 1; and other group sizes), the worst error
on both GPUs was 0.50 of float16's and bfloat16's ulp of the magnitude,
and in float32 under 0.05 of 2^-18 of it.

- AMD test GPU: the grouped, depthwise and 16-bit convolution tests of
  `test_nn.py`, 92 passed, 33 skipped.
- HD 530: the same, 95 passed, 30 skipped.

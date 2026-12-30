# M194: grouped weight gradients by tiles in shared memory

Issue #161. ResNeXt-50 (32 × 4d)'s grouped 3 × 3 convolutions have 4, 8,
16 and 32 channels a group. M92 sums the weight gradient directly
(`dwconv.slang` MODE 2) for up to 8. Beyond that, and where M113's implicit
product doesn't run (no cooperative matrices: the AMD test GPU, the
HD 530), the gradient was im2col columns, a transposing copy of the
output's gradient and a batched product [G, Cog, N L] @ [G, N L, Cg K].
Those products have 16 or 32 rows, a quarter or half of gemmsg's 64-row
tile, and the columns are 9 times the input. On the AMD GPU the gradient
took 1.5 to 3.3 times the forward's time, and on the HD 530 1.5 to 3 times.

## Change

`gwgrp.slang`: per group, the same product, with the columns built in
shared memory instead of in a buffer. A workgroup of 64 invocations takes
one group, 144 columns (c, t) of its Cg K, and a piece of the N OH OW
output positions. Per chunk of 16 positions it stages:

- the output gradient's Cog × 16 block;
- the columns' 16 × 144 block, read from the input with zeros outside it.

Each invocation decodes its three staged columns (channel, kh, kw) once,
and 16 invocations decode the chunk's positions once, so there's no
division per element. Invocation (ty, tx) then sums M rows against 9
columns, with M 9 multiply-adds per M + 9 shared-memory reads (M = 4 for
up to 16 output channels a group, 8 for up to 32). Each piece writes
float32 sums to [pieces, Co, Cg K], and the host adds them up over the
pieces in a fixed order and rounds once.

16-bit operands are widened as loaded (`_store16.slang`), so float16 and
bfloat16 give the float32 kernel's sums of their widened copies. That
keeps M190's 16-bit route on AMD bit for bit equal to its widened one.

`conv_grouped_weight_grad_tiles` takes 2-D grouped convolutions in float32,
float16 and bfloat16, after M113's implicit product and M92's direct sums.
It applies with more than 8 and up to 32 channels a group (input and
output), by default on AMD and Intel, where it was measured.
`TORCH_VK_GWG=1` turns it on wherever it runs, and `=0` off.
`TORCH_VK_GWG_PER` sets the positions a piece sums (256: as fast as or
faster than 128, 512 and 1024 on both GPUs, within noise).

For 4 and 8 channels a group M92's direct sums stay. On the AMD GPU, with
4 the tiles were 2–4 times slower (rows and columns mostly empty); with 8
they were within noise of MODE 2.

## Results

Weight gradients, ms, batch 8, 32 groups, 3 × 3 (ResNeXt-50's layers at
224 × 224), best of 10 after a warm-up:

| layer | GPU | dtype | columns and product | `gwgrp` |
|---|---|---|--:|--:|
| 512 ch, 14², 16 a group | AMD | float32 | 3.68 | 1.25 |
| 512 ch, 28², stride 2 | AMD | float32 | 6.95 | 1.44 |
| 1024 ch, 7², 32 a group | AMD | float32 | 2.06 | 0.88 |
| 1024 ch, 14², stride 2 | AMD | float32 | 2.86 | 0.92 |
| 512 ch, 14², batch 32 | AMD | float32 | 11.34 | 4.01 |
| 512 ch, 14² | AMD | bfloat16 | 3.63 | 1.19 |
| 512 ch, 28², stride 2 | AMD | bfloat16 | 4.28 | 1.26 |
| 1024 ch, 7² | AMD | bfloat16 | 1.94 | 0.78 |
| 1024 ch, 14², stride 2 | AMD | bfloat16 | 2.42 | 0.89 |
| 512 ch, 14² | HD 530 | float32 | 24.64 | 10.60 |
| 512 ch, 28², stride 2 | HD 530 | float32 | 28.41 | 10.73 |
| 1024 ch, 7² | HD 530 | float32 | 24.49 | 6.56–11.98 |
| 1024 ch, 14², stride 2 | HD 530 | float32 | 13.79 | 6.69 |
| 512 ch, 14² | HD 530 | bfloat16 | 25.39 | 11.32 |
| 512 ch, 28², stride 2 | HD 530 | bfloat16 | 30.29 | 12.58 |
| 1024 ch, 7² | HD 530 | bfloat16 | 12.37 | 7.10 |
| 1024 ch, 14², stride 2 | HD 530 | bfloat16 | 14.97 | 7.78 |

The gradient is now 1.7 to 4.8 times faster, and on both GPUs faster
than the forward of the same layer (AMD 1.4–2.2 ms, HD 530 8–19 ms). The
AMD GPU's timings vary run to run by up to 2× (as in M190); the HD 530's
are steady, except one 1024-channel run of 11.98 against 6.56 to 6.74
for the other piece sizes.

A ResNeXt-50 training step at 112 × 112, where the affected layers are
small (7² and 4²), ms, two runs each:

| GPU | dtype | before | after |
|---|---|--:|--:|
| AMD, batch 8 | float32 | 168.6–172.3 | 167.6–170.1 |
| AMD, batch 8 | bfloat16 | 152.0–152.2 | 146.8–147.4 |
| HD 530, batch 4 | float32 | 574.9–575.0 | 561.3 |
| HD 530, batch 4 | bfloat16 | 649.4–650.5 | 635.5–635.9 |

Not measured on the L40S or H100 (cluster unavailable); there M113's
implicit product takes 16-bit grouped gradients first, and float32 keeps
the columns until this is measured there.

Seen on the way, not changed: on the HD 530, 8 channels a group (256 at
28²) takes 32–34 ms with MODE 2 (and with `gwgrp`), against 7–9 ms for the
forward. That's the next item for Intel.

## Tests

`test_conv_grouped_weight_grad` gains 5 cases with 10 to 32 channels a
group, in float32, bfloat16 and float16, against the CPU in float64:

- input and output counts that differ (16 in, 12 out; 10 in, 20 out);
- stride 2, padding 2 with dilation 2;
- 40 samples, which makes 31 pieces of the positions.

`test_conv_grouped_weight_grad_gwgrp_switched_on` reruns it with
`TORCH_VK_GWG=1` in a subprocess, which covers CI's lavapipe.
`test_conv16_bits_of_the_float32_route` gains a grouped case with 16 a
group and a bias: the 16-bit route's gradients equal the widened route's
bit for bit.

- AMD test GPU: the grouped, depthwise and 16-bit convolution tests of
  `test_nn.py` passed.
- HD 530: `test_nn.py`, 447 passed, 151 skipped.

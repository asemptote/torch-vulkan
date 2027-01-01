# M272: im2col columns at copy speed

Issue #51, after M270. On the HD 530, each piece of the im2col route for
ResNet-18's 3 x 3 convolutions (column build, product, output layout copy,
casts) was timed alone, against a plain copy of the same bytes. Only the
column build (`im2col.slang`, M90) was well below copy speed: it took as
long as copying the columns 1.2 to 3.6 times over. It now runs one thread
per output position and walks that position's taps, and every ResNet-18
shape is within about 15% of a copy of its columns. The training step is
6% faster on the HD 530.

## The pieces

HD 530 (Mesa 26.0.8), built with M249 and M270, batch 8, each launch timed
by `TORCH_VK_TRACE=1` (which waits after every launch, so each time below
includes about 0.5 ms of submission and waiting: the 147 KB weight copies
show 0.6 ms). Best of 5, in ms; "copy" is `clone()` of a tensor the
columns' size (57.8, 28.9, 14.5 and 7.2 MB, read and written).

| float32, 3 x 3, stride 1 | im2col | product (gemmsg) | output copy | copy of the columns |
|---|---|---|---|---|
| 64 -> 64, 56^2 | 5.3 | 11.2 | 1.6 | 4.4 |
| 128 -> 128, 28^2 | 3.6 | 11.2 | 1.1 | 2.4 |
| 256 -> 256, 14^2 | 4.2 | 11.1 | 0.8 | 1.4 |
| 512 -> 512, 7^2 | 2.0 | 12.5 | 0.6 | 1.1 |

The input gradient has the same pieces plus two copies of the weight
(0.6-2.2 ms), and the weight gradient the same with the product split over
k (and `splitk`, 0.9 ms). Widened bfloat16 (Intel's 3 x 3 route) adds casts
of the input, the weight and the output, 0.5-1.7 ms each.

- **The product** is most of every step and has its own work (M249, M271).
- **The output copy** ([Co, N L] to [N, Co, L]) moves 6.4 MB at 64 channels
  in 1.1 ms net of the overhead: near copy speed already. Writing the
  product straight into [N, Co, L] would save it, but needs a column
  mapping gemmsg doesn't have (a division per store), for at most about
  3% of the step: left.
- **The casts** are small and also near copy speed: left.
- **im2col** wrote its columns at a third of copy speed at 256 channels,
  14 x 14.

## Why im2col was slow

M90's kernel ran a workgroup per plane (r, n), the tap r's row for sample
n, with its threads along the plane's L outputs, and several planes a
workgroup only below 128 outputs. At 14 x 14 that is a workgroup per 196
outputs (784 bytes), 18432 of them, with 60 of 256 threads idle, each
finding its (c, kh, kw, n) by a chain of divisions. At 7 x 7 five planes
share a workgroup, but still each with the division chain.

## The kernel

One thread per output position (c, n, oh, ow) finds its position once (the
divisions), then for each tap (kh, kw) reads the input element (or zero in
the padding) and writes the tap's row: 9 reads and writes for a 3 x 3
kernel per set of divisions, the writes of each tap contiguous along the
threads, the reads of neighbouring taps from the same cache lines. The
workgroups cover the positions in a grid-stride loop.

With few positions and a large kernel (a 7 x 7 kernel over 162 positions,
say), one thread per position wouldn't fill the GPU, so the taps are split
into chunks, each a work item of its own: as many chunks (at most one per
tap) as brings the work items to 64K. ResNet-18's shapes have 400K to 1.6M
positions, one chunk. The rows' layout and contents are unchanged, so
everything reading them (forward, input and weight gradients, the
per-sample and batched layouts) is unchanged.

## Measurements

HD 530, the same build with M90's kernel and with this one, alternating
runs (1-minute load 0.5-6.2).

im2col alone (traced as above, ms):

| float32, 3 x 3 | M90 | M272 | copy of the columns |
|---|---|---|---|
| 64 -> 64, 56^2 | 5.2 / 4.9 / 5.2 | 5.0 / 4.8 / 5.1 | 4.3 |
| 128 -> 128, 28^2 | 3.4 / 3.4 / 3.7 | 2.6 / 2.7 / 2.8 | 2.4 |
| 256 -> 256, 14^2 | 4.1 / 4.2 / 4.2 | 1.6 / 1.5 / 1.8 | 1.2-1.4 |
| 512 -> 512, 7^2 | 2.1 / 2.1 | 1.0 / 0.9 | 1.1 |
| bfloat16 256 -> 256, 14^2 | 4.1 / 4.2 / 4.2 | 1.5 / 1.6 / 1.6 | 1.3 |

(forward / input gradient / weight gradient; the 7^2 weight gradient takes
another route, `copy8`.) Each is now within about 15% of copying the
columns, which also reads them: im2col reads only the input, mostly from
cache, so what remains is the write bandwidth, about 14 GB/s here against
a copy's 30 GB/s of reads and writes.

Training steps (`g_step.py`, batch 8, 224 x 224, best of 5 x 3 steps, two
alternating rounds which agreed within 0.1 ms), with M270 (which gives
ResNet-18's 64- and 128-channel layers to im2col on Intel; without it they
run the direct kernel, and the gain is smaller):

| model | M90 | M272 | |
|---|---|---|---|
| ResNet-18, float32 | 785.6 ms | 739.7 ms | -5.8% |
| ResNet-18, bfloat16 | 803.8 ms | 755.2 ms | -6.0% |
| ResNet-50, float32 | 1821.7 ms | 1758.3 ms | -3.5% |
| MobileNetV2, float32 | 326.9 ms | 326.9 ms | level |
| MobileNetV2, bfloat16 | 285.3 ms | 285.6 ms | level |

(MobileNetV2: best of two or three rounds each. Its 3 x 3 convolutions
are depthwise except the stem, whose columns are small. One round in four,
in either build, ran about 330 ms in bfloat16: something else on the
machine, not the build.)

M270's rule (C >= 64 for im2col over the direct kernel on Intel) was
measured with M90's kernel. At 32 channels, 56 x 56 the two were 5.7 and
6.6 ms forward; this saves about 0.8 ms at that column size, so they're
now about level: the rule stays.

## Tests

`test_conv_rows_kernel` gains a 7 x 7 kernel over 5000 positions, its 49
taps in 13 chunks of 4 (the last of 1): im2col on the HD 530, as traced. On
the HD 530, `test_nn -k conv`: 224 passed, 136 skipped, and the rows tests
24 passed.

## Open questions

- **The 680M lost its device** at 03:47:58 on 1 January (M246's follow-up), in the first run
  of `test_nn -k conv` with this change, after `every_kernel_builds` had
  passed with validation on the same build. The last lines before the loss
  were the failures of `test_conv_grouped_weight_grad[4-128-128-16-2-1-1]`
  in float16 and then `test_conv_float64`; the earlier output was lost.
  That case's weight gradient doesn't use im2col. Traced alone, it launched
  three casts to float32, `gwgrp8_f32` (8 channels a group, AMD's and
  Intel's default) and a cast back on the HD 530, and `dwconv_f32` MODE 2 in
  gwgrp8's place on llvmpipe. It passed on both, and it passed on the 680M
  before this change (the M249 run). It's listed with M246's losses.
  Whether this change has any part in it is open, and the 680M stays off
  until the user decides.

On llvmpipe, `test_nn -k conv` under `TORCH_VK_VALIDATE=1` passed (225
passed, 139 skipped). `test_conv_rows_kernel` and
`test_conv_grouped_weight_grad` under `TORCH_VK_VALIDATE=gpu` (out-of-bounds
checks) reported no out-of-bounds access. The only issue counted was the
layer's own warning that core and GPU-assisted validation are both on,
which M90's kernel gets too.

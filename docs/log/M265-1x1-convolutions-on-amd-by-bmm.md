# M265: 1 x 1 convolutions on AMD by bmm with the weight repeated

## Why

A per-op breakdown of training steps on the Radeon 680M (batch 8 at
224 x 224, main's defaults; each distinct op replayed on its own) put
MobileNetV2's 1 x 1 convolutions first: forward, input gradient and weight
gradient together 59 of the 139 ms of its replayed float32 ops (57 of 118
in bfloat16), at 200-250 GFLOP/s, where ResNet-18's 3 x 3 convolutions ran
at 470-650.

On AMD, a 1 x 1 convolution with more than 16 output channels takes the
columns route: the input copied into [C, N L] (im2col), one product, and the
result moved back into [N, Co, L]. `conv_pointwise` (M93, M244) runs it as
`bmm` of the weight broadcast over the batch, but `bmm` runs a broadcast
first matrix in place only where `broadcast_bmm_in_place` says so: on Intel
(M244). Elsewhere it puts the batches side by side, with the same copies.

Timed on the 680M, MobileNetV2's twelve distinct 1 x 1 forward shapes at
batch 8, each once, ms:

| | conv2d | input as [C, N L] (copy) | product on it | bmm, weight repeated |
|---|--:|--:|--:|--:|
| float32 | 9.78 | 2.20 | 3.94 | 4.48 |
| bfloat16 | 8.19 | 1.98 | 3.32 | 4.32 |

The columns route pays the two copies and its product; `bmm` with the
weight repeated per sample (a contiguous [N, Co, C]: N Co C values, a few
hundred kilobytes at most) takes `bmm`'s ordinary batched product, which
reads x and writes y in place. It was 2.1-3.9 times as fast from 56 x 56
positions, 1.8-3.2 at 14 x 14 and 28 x 28, and mixed at 7 x 7 (0.7-1.2). A product per sample
(`torch.mm` into each sample's slice) was slower than both (7.98 and 10.46
ms): too many small launches. The results were the same bits as conv2d's.

## Change

`pointwise_repeat(L)` (`convolution.cpp`): on AMD's GPUs for L >= 196
positions (14 x 14), where the broadcast product does not run in place,
`pointwise_shape` also takes 1 x 1 convolutions with more than 16 output
channels, and `conv_pointwise` passes the weight repeated per sample
(contiguous) to `bmm`, which then takes its batched product. This is not
`TORCH_VK_BCAST_BMM`'s broadcast product: that one stays off on AMD (M246).
`TORCH_VK_CONV1X1_BMM=1` takes it everywhere at any L, for tests; `0` never.

The input gradient of a stride-1 1 x 1 convolution is `conv_forward` of the
gradient with the transposed weight, so it takes the same route. The
weight's gradient already ran in place: `pointwise_weight_grad` (M94),
`bmm(g, x^T)` summed over the batch, unchanged here.

Each output is the same sum over the C input channels in the same order as
on the columns route, in float32 for 16-bit storage and rounded once: the
same bits. `test_conv1x1_bmm_same_bits` checks outputs and all gradients in
float32, float16 and bfloat16 with the route forced on and off (bit for
bit), and that the forced forward launches no copies.

Not on Intel: there `bmm` already runs the broadcast weight in place
(M244), and on the HD 530 that stayed ahead. The same twelve forwards at
batch 8, best of three rounds (load under 3.3), ms: float32 21.6 with the
broadcast product against 25.2 with the weight repeated
(`TORCH_VK_CONV1X1_BMM=1`, `TORCH_VK_BCAST_BMM=0`), bfloat16 24.2 against
28.0.

## On the 680M

Quiet runs (no build running, CPU under 20% busy), the same build with
`TORCH_VK_CONV1X1_BMM=0` (the columns route) against the default, batch 8
at 224². Before and after the timings, the fast-memory probe of M266 copied
at 59-62 GB/s with up to 768 MB held, so none of them ran past that cliff.

MobileNetV2's training step, three rounds, the two settings alternated, ms:

| | columns route | this route |
|---|---|---|
| bfloat16 | 86.8, 79.7, 85.3 | 75.0, 69.6, 69.8 |
| float32 | 135.3, 114.9, 100.0 | 101.2, 86.4, 116.3 |

bfloat16 is 14% faster in every round. float32 varies more between runs
either way; its best times are 100.0 against 86.4 ms and its medians 114.9
against 101.2, about 13% faster. Built before this change (with the columns
route), the same step took 108.0 and 108.1 ms, against 93.3 and 92.6 for
this build, in alternated runs.

The gradients of the network's 1 × 1 layers, summed (each distinct shape
once), ms:

| | input gradient, columns | this route | weight gradient, columns | this route |
|---|--:|--:|--:|--:|
| float32 | 10.40 | 6.19 | 8.71 | 8.47 |
| bfloat16 | 9.31 | 6.63 | 8.89 | 9.53 |

The input gradient goes through the forward with the transposed weight and
gains with it, 1.4 to 1.7 times. The weight gradient does not change route
here (it was already M94's product summed over the batch); its differences
are noise between runs.

## Tests

With `TORCH_VK_CONV1X1_BMM=1` forced: `test_nn.py -k conv` and
`every_kernel_builds` on llvmpipe under `TORCH_VK_VALIDATE=1`, and on the
HD 530. On the 680M: `every_kernel_builds` under `TORCH_VK_VALIDATE=1`,
`test_nn.py -k conv` with the route off and on (246 passed both ways), and
the whole suite with the defaults. Results in the pull request.

## Left

The threshold (196) comes from the forward alone; at 7 × 7 the two routes
are within noise of each other, so it was not revisited with the gradients.

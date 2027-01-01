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

## Tests

With `TORCH_VK_CONV1X1_BMM=1` forced: `test_nn.py -k conv` and
`every_kernel_builds` on llvmpipe under `TORCH_VK_VALIDATE=1`, and on the
HD 530. Results in the pull request.

## Left

The 680M's timings of the gradients, its suite and MobileNetV2's step wait
until local GPU runs resume; the threshold (196) comes from the forward
alone.

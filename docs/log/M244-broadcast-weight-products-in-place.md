# M244: 1 x 1 convolutions and broadcast products without transposes

On the HD 530, 1 x 1 convolutions with few channels ran at 16 to 35
GFLOP/s, against about 100 for the large ones (G's measurements, #51). A
trace of the forward of [8, 16, 112, 112] into 96 channels shows three
launches:

1. `move_b4`: x transposed into the columns [C, N L] (1.4 ms);
2. `gemmsg_f32`: [Co, C] @ [C, N L] (6.6 ms);
3. `move_b4`: the result [Co, N, L] transposed back to [N, Co, L] (7.0 ms).

That is conv_forward's batched layout (M85): the batch among the positions,
one product of N L columns. For a 1 x 1 convolution with stride 1 and no
padding, x is already each sample's [C, L] rows, so y[n] = W @ x[n] reads x
and writes y in place. conv_pointwise did that for 8 to 16 output channels
(M93), through `bmm` of the weight expanded over the batch, but bmm_out
folds a broadcast A into the same side-by-side product ("not many tiny
ones"), with the same two copies.

## The change

- `broadcast_bmm_in_place(n)` (linalg.cpp): whether bmm with A broadcast
  over the batch (stride 0) and n columns runs as a batched product,
  reading B and writing the result in place. The batched kernels take A's
  batch stride 0 already (as baddbmm, which never folded). By default on
  Intel's GPUs for n >= 48; `TORCH_VK_BCAST_BMM=0` or `1` turns it off or
  on everywhere.
- bmm_out folds a broadcast A only where that is false.
- `pointwise_shape` (convolution.cpp): conv_pointwise takes 1 x 1, stride
  1, unpadded, ungrouped convolutions with 8 to 16 output channels as before,
  and more where `broadcast_bmm_in_place(L)` holds. `conv16_columns`, which
  must agree with conv_pointwise on which shapes it takes, now asks the same
  function.
- The input gradient of such a convolution is a transposed 1 x 1
  convolution, which conv_transpose_forward runs as a convolution with the
  transposed weight, so it takes the same route; a stride-2 1 x 1
  convolution's input gradient too (conv_transpose_single_taps).

The results are the same bits: each output element sums the same k in the
same order in the same kernel. On the HD 530 the forwards and input
gradients of 10 shapes (7 x 7 to 112 x 112) in float32, bfloat16 and
float16, 60 results, matched the side-by-side route bit for bit.

## Why Intel only

AMD and NVIDIA choose among more kernels by shape (gemm4s, gemmcm, gemmsg),
so a batch of N products of L columns may take another kernel than one
product of N L columns, with other bits and other speed; and M85 chose the
side-by-side layout on the L40S. Neither was measured: AMD's GPU was paused
and the cluster unreachable. The switch is per vendor for that reason;
`TORCH_VK_BCAST_BMM=1` is the way to measure them.

## Results

HD 530 (Mesa), main 3a46c5f against the branch (264cdb3), and the branch
with `TORCH_VK_BCAST_BMM=0` (the side-by-side route). Float32, N = 8, ms,
best of two alternating rounds, each process holding the GPU alone.

| C -> Co, H = W | off: fwd / dx | on: fwd / dx |
|---|---|---|
| 16 -> 96, 112 | 14.28 / 18.80 | 6.60 / 10.74 |
| 96 -> 24, 56 | 4.14 / 4.74 | 2.85 / 2.94 |
| 24 -> 144, 56 | 6.72 / 5.75 | 3.90 / 4.31 |
| 144 -> 24, 56 | 5.60 / 6.82 | 3.90 / 4.14 |
| 32 -> 192, 28 | 2.22 / 2.40 | 1.36 / 1.89 |
| 192 -> 32, 28 | 2.21 / 2.29 | 1.58 / 1.45 |
| 64 -> 384, 14 | 1.58 / 1.91 | 1.33 / 1.53 |
| 384 -> 64, 14 | 1.84 / 1.69 | 1.31 / 1.66 |
| 160 -> 960, 7 | 1.67 / 2.16 | 1.54 / 1.94 |
| 960 -> 160, 7 | 2.03 / 1.91 | 1.72 / 1.78 |
| 64 -> 256, 56 | 13.24 / 10.87 | 7.92 / 7.73 |
| 256 -> 64, 56 | 10.01 / 14.11 | 6.56 / 9.02 |
| 64 -> 64, 56 | 3.98 / 4.27 | 2.35 / 2.74 |
| 128 -> 512, 28 | 9.78 / 9.43 | 7.34 / 8.05 |
| 512 -> 128, 28 | 8.45 / 10.78 | 6.75 / 8.59 |
| 256 -> 1024, 14 | 8.31 / 9.68 | 8.44 / 9.67 |
| 1024 -> 256, 14 | 8.46 / 9.46 | 8.26 / 9.74 |
| 256 -> 128, 56, stride 2 (dx only) | - / 10.85 | - / 10.49 |

The weight gradients are unchanged (not this route). The 14 x 14 shapes
with 1024 channels are equal within 2 % either way: there the copies are a
small part of a long product.

MobileNetV2 (torchvision's layers written out, batch 8, 224 x 224), one
training step (forward and backward, best of 4 x 3 steps), two rounds each:

| dtype | main | branch |
|---|---|---|
| float32 | 661.2, 661.7 ms | 596.5, 595.9 ms |
| bfloat16 | 769.7, 769.1 ms | 706.7, 707.2 ms |

65 ms (10 %) and 62 ms (8 %) of the step. The first version, from 256
columns (so not the 14 x 14 and 7 x 7 layers), saved 50 ms.

## Not covered

- The product itself: at k = 16 it moves 45 MB in 6.6 ms, about 7 GB/s,
  against 22-27 GB/s for a contiguous copy. Its 64 x 64 tile leaves rows
  empty for Co or C under 64, and with one block of k per tile the staging,
  barriers and stores dominate. A sweep of tile shapes comes next (M245).
- Weight gradients: a long-k product, M242.

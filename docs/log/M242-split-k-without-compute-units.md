# M242: split k where the GPU reports no compute units

On the HD 530, products with few output tiles and a long k ran in a handful
of workgroups. G measured them as bmm over pieces of k plus a sum, against
mm: ResNet-18's stem weight gradient, [147, 100352] x [100352, 64], took
60.7 ms in float32 against 18.3 ms in pieces. That is about 42 ms of a
ResNet-18 training step (#51).

`gemmsg.slang` already splits such products (`fill_splits`, M121; and
`long_k_splits`, M84 and M98), with pieces sized to fill twice the
workgroups the GPU runs at once: `kSgOccupancy` per compute unit. On a GPU
with no compute-unit count, `fill_splits` returns 1, so nothing is ever
split. Vulkan has no standard query for that count. vkcore reads NVIDIA's,
AMD's and Arm's extensions, and keeps a table for Intel's Arc GPUs. That
leaves 0 for Intel's integrated GPUs before Arc and for lavapipe. A trace on
the HD 530 shows the stem's product as `gemmsg_f32` on a 1 x 3 x 1 grid:
three workgroups on the whole GPU.

## The change

`split_units()` in `linalg.cpp` is the device's compute units, or 3 where
it reports none. The three `gemmsg` routes (float32 and float64, 16-bit
`gemmsg16`, and `gemmsg_bmm_sum`) size their pieces by it. The 0 stays for
everything else: the LU and QR panels' launch sizes, `work_scale` and
`coop_plan` were each tuned with the HD 530 reporting none.

The 3 matches the HD 530's three subslices (GT2: 24 EUs in 3 x 8). On
larger integrated GPUs it under-splits but never splits less than before.
NVIDIA, AMD and Arm GPUs report a count, so nothing changes on them.

On such a GPU, a product whose workgroups already fill the 3 units' slots
(`kSgOccupancy` 8 each: 24) is not split (`sg_wanted_splits`). With the
count of 3 alone, `fill_splits` asks for twice the slots, so products of 24
to 47 workgroups were split in 2 or 3. The weight gradients of 1 x 1
convolutions, as a batch of 8 per-sample products, ran slower so: for
[144, 3136] x [3136, 24] (24 workgroups) and [256, 3136] x [3136, 64] (32),
5.75 ms whole against 6.61 ms in pieces, and 8.77 against 9.53. With
`TORCH_VK_COMPUTE_UNITS` set, or a reported count, the rule is unchanged.

## Results

HD 530 (Mesa), main 3a46c5f, `TORCH_VK_COMPUTE_UNITS` from 0 (main's
default) to 8. Times in ms: best of two rounds, one process per setting,
each round run alone (`labgpu.sh x`). T: B stored along k (`x @ W.t()`'s
layout, or a weight gradient's `g.t()`).

| dtype | m x k x n | 0 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| float32 | 147 x 100352 x 64 | 60.6 | 21.8 | 20.3 | 20.3 | 20.3 | 21.2 |
| float32 | 27 x 100352 x 32 | 63.5 | 9.0 | 7.0 | 7.3 | 7.0 | 7.3 |
| float32 | 64 x 25088 x 128 | 15.3 | 3.9 | 3.9 | 3.9 | 3.8 | 4.0 |
| float32 | 64 x 25088 x 576 | 16.6 | 18.2 | 15.7 | 16.4 | 15.6 | 15.5 |
| float32 | 128 x 6272 x 1152 | 13.7 | 13.7 | 13.7 | 15.6 | 15.6 | 15.6 |
| float32 | 256 x 32768 x 256 | 42.4 | 36.9 | 35.1 | 36.4 | 35.0 | 35.1 |
| float32 | 512 x 8192 x 512 | 33.2 | 33.3 | 33.3 | 33.3 | 34.8 | 35.1 |
| float32 | 1024 x 1024 x 1024 | 15.7 | 15.7 | 15.7 | 15.7 | 15.7 | 15.7 |
| float32 | 64 x 50176 x 64 | 30.4 | 4.7 | 3.9 | 4.0 | 3.9 | 4.1 |
| float32 | 1000 x 4096 x 512 | 31.7 | 31.7 | 31.7 | 31.7 | 31.7 | 31.8 |
| float32 | 128 x 25088 x 64 T | 20.0 | 5.0 | 5.0 | 5.0 | 4.7 | 5.1 |
| float32 | 147 x 100352 x 64 T | 78.8 | 28.4 | 25.7 | 25.8 | 25.7 | 27.4 |
| float32 | 64 x 25088 x 576 T | 21.8 | 24.2 | 20.8 | 21.6 | 20.6 | 20.4 |
| bfloat16 | 147 x 100352 x 64 | 71.2 | 23.6 | 21.2 | 21.2 | 21.2 | 22.5 |
| bfloat16 | 27 x 100352 x 32 | 71.4 | 9.7 | 7.0 | 7.5 | 7.1 | 7.5 |
| bfloat16 | 64 x 25088 x 128 | 18.1 | 4.0 | 4.1 | 4.0 | 3.8 | 4.0 |
| bfloat16 | 64 x 25088 x 576 | 19.0 | 19.5 | 16.2 | 16.8 | 15.8 | 15.7 |
| bfloat16 | 128 x 6272 x 1152 | 15.4 | 15.4 | 15.4 | 15.6 | 15.7 | 15.6 |
| bfloat16 | 256 x 32768 x 256 | 49.8 | 39.8 | 37.1 | 39.2 | 36.9 | 36.5 |
| bfloat16 | 512 x 8192 x 512 | 38.2 | 38.3 | 38.3 | 38.4 | 36.4 | 36.4 |
| bfloat16 | 1024 x 1024 x 1024 | 17.2 | 17.2 | 17.2 | 17.2 | 17.2 | 17.2 |
| bfloat16 | 64 x 50176 x 64 | 36.3 | 5.2 | 3.9 | 4.2 | 3.9 | 4.2 |
| bfloat16 | 1000 x 4096 x 512 | 35.0 | 34.9 | 34.8 | 34.9 | 35.0 | 35.0 |
| bfloat16 | 128 x 25088 x 64 T | 21.5 | 5.0 | 5.0 | 4.9 | 4.6 | 4.9 |
| bfloat16 | 147 x 100352 x 64 T | 84.8 | 28.6 | 25.7 | 25.7 | 25.7 | 27.4 |
| bfloat16 | 64 x 25088 x 576 T | 23.4 | 23.7 | 19.6 | 20.6 | 19.3 | 19.1 |

3 is the only setting that is never slower than 0 on any shape:
- 2 splits [64, 25088] x [25088, 576] into 3 pieces, which runs slower
  than whole (18.2 ms against 16.6).
- 4 and above are slower on [128, 6272] x [6272, 1152] (15.6 ms against
  13.7).
- 6 is faster than 3 for a few products, by up to 5 %.

Errors against float64 (the largest |error| over the largest |a| |b|)
fall with the split for float32: for the stem's product, 1.9e-7 whole
against 2.9e-8 in pieces. The pieces' chains are shorter, and splitk.slang
adds up the pieces' float32 sums. bfloat16's errors are the same to three
digits: rounding the sum once dominates them.

Branch bf19e48 against main 3a46c5f on the HD 530. Times in ms, best of two rounds, each process run alone, the builds
alternating (main, branch, main, branch):

| dtype | m x k x n | main | branch | speed-up |
|---|---|---|---|---|
| float32 | 147 x 100352 x 64 | 60.5 | 20.1 | 3.02x |
| float32 | 27 x 100352 x 32 | 63.6 | 6.8 | 9.30x |
| float32 | 64 x 25088 x 128 | 15.2 | 3.7 | 4.10x |
| float32 | 64 x 25088 x 576 | 16.6 | 15.6 | 1.07x |
| float32 | 128 x 6272 x 1152 | 13.8 | 13.6 | 1.01x |
| float32 | 256 x 32768 x 256 | 42.5 | 34.9 | 1.22x |
| float32 | 512 x 8192 x 512 | 33.3 | 33.2 | 1.00x |
| float32 | 1024 x 1024 x 1024 | 15.7 | 15.7 | 1.00x |
| float32 | 64 x 50176 x 64 | 30.4 | 3.7 | 8.26x |
| float32 | 1000 x 4096 x 512 | 31.7 | 31.6 | 1.00x |
| float32 | 128 x 25088 x 64 T | 20.0 | 4.9 | 4.09x |
| float32 | 147 x 100352 x 64 T | 78.9 | 25.5 | 3.09x |
| float32 | 64 x 25088 x 576 T | 21.7 | 20.5 | 1.06x |
| bfloat16 | 147 x 100352 x 64 | 70.9 | 20.9 | 3.39x |
| bfloat16 | 27 x 100352 x 32 | 71.5 | 7.0 | 10.27x |
| bfloat16 | 64 x 25088 x 128 | 18.4 | 4.0 | 4.65x |
| bfloat16 | 64 x 25088 x 576 | 18.9 | 16.2 | 1.17x |
| bfloat16 | 128 x 6272 x 1152 | 15.3 | 15.3 | 1.00x |
| bfloat16 | 256 x 32768 x 256 | 50.5 | 37.4 | 1.35x |
| bfloat16 | 512 x 8192 x 512 | 39.0 | 38.6 | 1.01x |
| bfloat16 | 1024 x 1024 x 1024 | 17.2 | 17.2 | 1.00x |
| bfloat16 | 64 x 50176 x 64 | 36.6 | 3.8 | 9.71x |
| bfloat16 | 1000 x 4096 x 512 | 35.7 | 35.6 | 1.00x |
| bfloat16 | 128 x 25088 x 64 T | 21.6 | 4.8 | 4.51x |
| bfloat16 | 147 x 100352 x 64 T | 85.1 | 25.5 | 3.34x |
| bfloat16 | 64 x 25088 x 576 T | 23.3 | 19.6 | 1.19x |

Products with enough output tiles to fill the GPU (1024^3, [1000, 4096] x
[4096, 512], [512, 8192] x [8192, 512]) run whole as before, within 1 %.

The table above is from bf19e48, before the rule for full slots. The final
branch (fb6489c) against main, alternating, same rounds:

| dtype | m x k x n | main | branch |
|---|---|---|---|
| float32 | 147 x 100352 x 64 | 60.6 | 20.3 |
| float32 | 27 x 100352 x 32 | 63.4 | 7.0 |
| float32 | 64 x 25088 x 128 | 15.2 | 3.9 |
| float32 | 64 x 25088 x 576 | 16.5 | 15.7 |
| float32 | 128 x 6272 x 1152 | 13.7 | 13.8 |
| float32 | 256 x 32768 x 256 | 42.3 | 35.1 |
| float32 | 512 x 8192 x 512 | 33.0 | 33.3 |
| float32 | 1024 x 1024 x 1024 | 15.6 | 15.7 |
| float32 | 64 x 50176 x 64 | 30.4 | 3.8 |
| float32 | 1000 x 4096 x 512 | 31.5 | 31.7 |
| float32 | 128 x 25088 x 64 T | 19.9 | 5.0 |
| float32 | 147 x 100352 x 64 T | 78.6 | 25.7 |
| float32 | 64 x 25088 x 576 T | 21.7 | 20.8 |

[128, 6272] x [6272, 1152] (36 workgroups) now runs whole, as on main.

1 x 1 convolutions, float32, N = 8, `F.conv2d` and its two gradients
(the weight gradient a batch of per-sample products, then their sum), ms,
best of two rounds each:

| C -> Co, H = W | main fwd / dx / dw | branch fwd / dx / dw |
|---|---|---|
| 16 -> 96, 112 | 14.26 / 18.77 / 20.20 | 14.25 / 18.70 / 16.71 |
| 96 -> 24, 56 | 4.11 / 4.73 / 5.55 | 4.10 / 4.70 / 4.74 |
| 24 -> 144, 56 | 6.72 / 5.76 / 5.82 | 6.70 / 5.77 / 5.77 |
| 144 -> 24, 56 | 5.64 / 6.82 / 6.18 | 5.66 / 6.78 / 6.10 |
| 64 -> 256, 56 | 13.19 / 10.87 / 8.78 | 13.24 / 10.90 / 8.61 |
| 256 -> 64, 56 | 10.03 / 14.10 / 8.89 | 10.03 / 14.14 / 8.75 |
| 64 -> 64, 56 | 3.96 / 4.28 / 3.27 | 3.95 / 4.27 / 2.78 |
| 256 -> 128, 56, stride 2 | 4.92 / 10.82 / 6.36 | 4.98 / 10.80 / 5.76 |

The forwards and input gradients are unchanged: their products have a
short k. The other 1 x 1 shapes measured (7 to 28 wide, 32 to 1024
channels) are within 3 % either way.

## Not covered

- A table of Intel's integrated GPUs' subslices: the fallback serves them
  all.
- G's other finding: 1 x 1 products with a short k, such as [128, 64] x
  [64, 6272], run at 36-48 GFLOP/s on the HD 530. That is a separate
  problem: no split applies with so short a k.

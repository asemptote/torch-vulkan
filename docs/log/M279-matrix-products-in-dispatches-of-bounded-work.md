# M279: matrix products in dispatches of bounded work

A matrix product ran as one dispatch, however large. The stream bounds a
submission's estimated GPU time (M59's `TORCH_VK_MAX_BATCH_MS`, 200 ms) by
cutting between dispatches, never inside one, so a long product's dispatch
reached the GPU whole. On the HD 530, 2048³ in float64 took 661 ms in one
dispatch, and 4096³ in float32 725 ms. 4096³ in float64 would take about 5 s.
Windows resets a GPU whose work runs past 2 s (TDR), on every vendor, and so
do Linux's amdgpu and panfrost at 2 and 0.5 s. The stream printed its
"cannot be split" warning for those dispatches.

## Change

`gemm_pieces` (csrc/linalg.cpp) queues a product's dispatch in pieces of at
most `gemm_dispatch_work()` multiply-adds, float64 and int64 ones counted 16
times, since most GPUs run them at 1/4 to 1/64 of the float32 rate:

- whole matrices of the batch, as many as fit; else, for a matrix that
  passes the limit alone, whole tiles' rows of C, as many as fit;
- each piece is the same kernel with the same specialisation constants, tile
  and split of k, its A, C and Cin addresses moved to its first matrix and
  row, and `m` set to its rows;
- k is never split and neither are columns, so every element of C sums the
  same products in the same order as before: **the same bits**. A single row
  of tiles past the limit (n·k in the billions) still runs whole.

Each route decides its tile and split of k on the whole product first, and
only its last dispatch goes through `gemm_pieces`. This covers:

- gemmsg: float32, float64 and int64, the 16-bit instances, split-k's
  partial products (the z pieces of a matrix stay together), the batch-sum
  route of pointwise convolutions' weight gradients, and the segmented
  columns of convolutions;
- gemmcm (cooperative matrices);
- gemm4s, gemm4 and gemm.

The kernels use `m` only for their bounds and clamps, and the grid only for
tile positions (gemmcm's launch-order bands re-derive from the piece's `m`,
which changes which workgroup takes a tile but not its sums).

The pieces' shifted addresses keep the alignment each route checked on the
whole: row offsets are multiples of the tile's rows (64 to 256), batch
offsets multiples of the operands' batch strides.

The limit is 2^33 × max(float32 lanes / 96, 1), where the lanes are
compute units × 64 on AMD and × 128 on NVIDIA and Intel; this is the LU
family's device scale, M206. It is 2^29 on Arm GPUs, whose Mali-G31 runs
about 2 G multiply-adds a second. Expected per dispatch:

| GPU | float32 | float64 |
|---|---|---|
| HD 530 (scale 1) | 2^33 multiply-adds at 94 G/s: 91 ms | 2^29 at 13 G/s: 41 ms |
| AMD 680M (12 CUs: 8) | at 484 G/s: 142 ms | at 48 G/s: 90 ms |
| L40S (142 SMs: 189) | about 80 ms | about 150 ms |
| H100 | no piece below 4096³ in float64 | |

`TORCH_VK_GEMM_DISPATCH_WORK=n` is a testing switch that sets the limit on
every device.

## Results

HD 530, best of 3, two alternated rounds on a quiet machine, main → M279:

| product | main | M279 | dispatches |
|---|---|---|---|
| float64 1024³ | 82.3 ms | 82.2–83.3 | 1 → 2 |
| float64 2048³ | 660–662 ms (one 661 ms dispatch, warned) | 667.3–667.6 (+0.8%) | 1 → 16 of about 42 ms |
| float32 2048³ | 90.8 | 90.7–90.9 | 1 |
| float32 4096³ | 724.6–725.5 (one 725 ms dispatch, warned) | 731.5–732.5 (+0.9%) | 1 → 8 of about 91 ms |
| float32 8 × 1024³ | 86.4–86.5 | 86.5 | 1 |
| float64 4 × 768³ | 138.0–139.0 | 138.9–139.0 | 1 → 4 |

No dispatch warned. Splitting costs under 1% where it applies, and nothing
elsewhere.

On the AMD 680M, against earlier runs of main in the same session:

- float64 2048³ ran in 2 dispatches: 181.7 ms against 180.2 (+0.8%).
- float64 1024³, float32 2048³ and 4096³ (133 ms), and the batches stayed
  one dispatch each, at main's times.

## Tests

`test_products_in_dispatch_pieces_same_bits` (tests/python/test_matmul.py)
runs products with `TORCH_VK_GEMM_DISPATCH_WORK=65536`, about a piece per
tile row or per few matrices, and compares digests with the default run.
The products are:

- mm with row-major, column-major and strided operands;
- mm with a long k;
- addmm with a broadcast bias;
- bmm and baddbmm over batches of many small matrices and of a few large
  ones;
- conv2d.

They run in float32, float64, int32, float16, bfloat16, complex64 and
float32 at "high" precision, under the default routes, `TORCH_VK_GEMM=tiled`,
`TORCH_VK_GEMM=float4` and `TORCH_VK_SPLIT_K=3`. The test also checks that
the pieces ran (100 dispatches or more beyond the whole run's). It passed on
the HD 530 and the AMD 680M, and under `TORCH_VK_VALIDATE=1` on llvmpipe.

## Not split here

Other kernels in the same area still do a product's or a convolution's work
in one dispatch, and can warn the same way at large sizes:

- conv4s (direct convolution), and convcm and convcmw (implicit convolution
  on cooperative matrices);
- gwgrp8 (grouped convolutions);
- attention's forward and backward;
- qmm8 and qmm4 (quantised weights).

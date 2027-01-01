# M245: gemmsg with 4 rows per subgroup on 16 lanes

After M244, the HD 530's 1 x 1 convolutions with few channels were single
products, and still slow: [96, 16] @ [16, 12544] per sample moved 45 MB
in 6.6 ms, about 7 GB/s, against 22-27 GB/s for a contiguous copy.
`gemmsg.slang`'s workgroup of 128 threads computes a (128 / S) MR x S NR
tile: with 16 lanes, 8 subgroups of MR = 8 rows and 16 lanes of NR = 4
columns, 64 x 64, 32 accumulators per lane. With a short k each tile has
one or two blocks of k, so its staging, barriers and stores weigh more,
and Co or C under 64 leaves rows of the tile empty.

## The sweep

Five tiles, built by editing MR and NR (16 lanes only), on top of M244,
HD 530, best of two alternating rounds (ms). Every variant passed a check
against the CPU.

| case | 8 x 4 (64 x 64) | 4 x 4 (32 x 64) | 4 x 8 (32 x 128) | 2 x 8 (16 x 128) | 8 x 8 (64 x 128) |
|---|---|---|---|---|---|
| 1 x 1, 16 -> 96, 112^2, fwd / dx | 6.57 / 10.79 | 3.71 / 5.28 | 5.90 / 7.26 | 4.34 / 4.05 | 99 / 267 |
| 1 x 1, 96 -> 24, 56^2 | 2.92 / 2.75 | 1.57 / 1.82 | 1.98 / 2.50 | 1.78 / 2.10 | |
| 1 x 1, 24 -> 144, 56^2 | 3.76 / 4.31 | 2.54 / 2.26 | 3.74 / 3.05 | 2.79 / 2.74 | |
| 1 x 1, 144 -> 24, 56^2 | 3.92 / 4.18 | 1.90 / 2.72 | 2.73 / 3.92 | 2.49 / 2.95 | |
| 1 x 1, 32 -> 192, 28^2 | 1.53 / 1.92 | 1.65 / 1.65 | 1.48 / 1.38 | 1.61 / 1.72 | |
| 1 x 1, 192 -> 32, 28^2 | 1.56 / 1.37 | 1.27 / 1.48 | 1.39 / 1.71 | 1.26 / 1.59 | |
| 1 x 1, 64 -> 384, 14^2 | 1.53 / 1.67 | 1.60 / 1.71 | 1.69 / 1.69 | 1.51 / 1.83 | |
| 1 x 1, 160 -> 960, 7^2 | 1.55 / 1.96 | 1.63 / 1.95 | 3.38 / 3.98 | 3.97 / 4.44 | |
| 1 x 1, 64 -> 256, 56^2 | 7.80 / 7.72 | 6.53 / 7.58 | 9.68 / 9.12 | 8.23 / 9.09 | |
| 1 x 1, 256 -> 64, 56^2 | 6.53 / 9.03 | 5.92 / 7.82 | 8.43 / 10.35 | 7.80 / 9.26 | |
| 1 x 1, 64 -> 64, 56^2 | 2.24 / 2.54 | 1.88 / 2.23 | 2.62 / 2.97 | 2.32 / 2.64 | |
| 1 x 1, 512 -> 128, 28^2 | 6.74 / 8.63 | 6.12 / 7.87 | 9.11 / 10.36 | 8.53 / 9.67 | |
| mm 1024^3, f32 / bf16 | 15.65 / 17.18 | 14.16 / 16.26 | 19.56 / 20.97 | 18.58 / 20.55 | over 0.45 s |
| mm 1000 x 4096 x 512 | 31.67 / 34.94 | 28.63 / 32.93 | 39.06 / 41.71 | 37.77 / 40.18 | |
| mm 512 x 8192 x 512 | 33.24 / 38.38 | 29.33 / 34.12 | 41.15 / 44.55 | 40.69 / 43.31 | |
| mm 128 x 6272 x 1152 | 13.75 / 15.33 | 13.03 / 14.70 | 17.12 / 18.01 | 18.84 / 18.60 | |
| mm 4096 x 64 x 4096 | 20.59 / 21.24 | 16.49 / 18.74 | 23.98 / 24.96 | 20.50 / 24.21 | |
| mm 96 x 16 x 100352 | 6.54 / 6.77 | 3.65 / 4.17 | 5.76 / 5.97 | 4.52 / 5.31 | |

(1 x 1 rows: float32, N = 8, forward / input gradient.)

- 4 x 4 is the fastest in 30 of the 36 cases: 1.5-2.1 times on the short-k
  1 x 1 products, 10-19 % on the larger ones, 4-13 % on large products in
  both dtypes.
- It is slower by 1-8 % on four small cases (28^2, 14^2 and 7^2, 1.3-1.7
  ms each).
- 8 x 8, 64 accumulators per lane, spills: 15-30 times slower. So 32
  accumulators already press the HD 530's registers; 16 relieve them.
  (That is the likely reason; not measured.)
- 2 x 8 wins only the 16-channel input gradient (1.30 times 4 x 4's), one
  shape: not worth a route of its own.

## The change

`run<S, NR, MR, KM>` takes MR as a parameter: 4 with 16 lanes, 8 with 8 and
32. `linalg.cpp`'s `sg_rows(lanes)` mirrors it for the three launch sites.
No routing: every product in 16 lanes takes the 32 x 64 tile.

- Who runs 16 lanes: gemmsg's float32 and 16-bit kernels on Intel's GPUs
  (vkcore requires 16 for float32; float64 runs 8, unchanged). Arm's
  GPUs do not take gemmsg by default (`subgroup_lanes`), so Mali is
  unchanged. AMD and NVIDIA run 32 lanes: unchanged.
- Intel's other GPUs (Xe integrated, Arc) also run gemmsg in 16 lanes and
  take the change untested. Fewer accumulators per lane should not hurt
  them, but they were not measured.
- Bits: each output still sums k in the same order. Twice the row tiles
  can change the split of k (`sg_wanted_splits` counts workgroups): see
  below.

## Results

On main with #313 and #318 (67aa925; the comparison build is the same
tree without this commit), HD 530, Mesa 26.0.8.

### Products that split k

Each k-split product of the split-k set, m x k x n (T: the second operand
transposed), best of two alternating rounds (ms), error against float64
unchanged in kind (at most 2e-7 relative in float32):

| shape | split (grid z), main -> M245 | float32 | bfloat16 |
|---|---|---|---|
| 147 x 100352 x 64 | 16 -> 9 | 20.28 -> 14.37 | 21.18 -> 16.98 |
| 147 x 100352 x 64 T | 16 -> 9 | 25.68 -> 21.53 | 25.70 -> 22.56 |
| 27 x 100352 x 32 | 24 -> 24 | 6.98 -> 3.25 | 7.00 -> 3.50 |
| 64 x 25088 x 128 | 16 -> 12 | 3.92 -> 3.03 | 3.93 -> 3.33 |
| 128 x 25088 x 64 T | 16 -> 12 | 4.94 -> 4.35 | 4.93 -> 4.53 |
| 64 x 25088 x 576 | 5 -> 2 | 15.71 -> 12.96 | 16.25 -> 14.61 |
| 64 x 25088 x 576 T | 5 -> 2 | 20.74 -> 18.93 | 19.53 -> 19.51 |
| 64 x 50176 x 64 | 24 -> 16 | 3.81 -> 3.29 | 3.91 -> 3.87 |
| 256 x 32768 x 256 | 3 -> 1 (no split) | 35.16 -> 30.69 | 37.04 -> 37.33 |
| 128 x 6272 x 1152 | none | 13.74 -> 13.05 | 15.41 -> 14.78 |
| 512 x 8192 x 512 | none | 33.28 -> 29.38 | 38.34 -> 33.93 |
| 1024 x 1024 x 1024 | none | 15.71 -> 14.19 | 17.22 -> 16.22 |
| 1000 x 4096 x 512 | none | 31.70 -> 28.69 | 34.94 -> 32.87 |

- Six shapes change their split count, all to fewer pieces: twice the
  row tiles fill more of the GPU before splitting. None got slower beyond
  noise; the worst is 256 x 32768 x 256 in bfloat16, which stops
  splitting, at +0.8 %.
- Bits: 10 of the 26 products are identical to main's, the ones whose
  split did not change. The others sum k in different pieces, so they
  differ by rounding: float32 at most 2e-6 relative to the largest
  output, bfloat16 in at most 0.21 % of elements.

### Tests (HD 530)

- On this tree: `test_matmul` 97 passed, 8 skipped; `test_nn` 508
  passed, 151 skipped; `test_linalg` 119 passed.
- The whole suite, file by file, on the same commit over M244 (before
  #313): no failures (`test_linalg_gpu` 650 passed).

### Training steps

N = 8, 224^2, one optimiser step (ms), main -> M245, alternating
rounds (two; MobileNetV2 three):

| model | float32 | bfloat16 |
|---|---|---|
| ResNet-18 | 948.7, 932.7 -> 877.2, 877.4 | 989.9, 989.1 -> 934.5, 934.4 |
| ResNet-50 | 2205.3, 2199.5 -> 2091.3, 2092.0 | 2371.4, 2370.0 -> 2265.3, 2263.1 |
| MobileNetV2 | 481.3, 481.3, 481.2 -> 418.3, 517.9, 418.5 | 557.4, 576.9, 557.7 -> 493.6, 494.2, 494.4 |

ResNet-18 and ResNet-50 steps are 5-6 % faster in both dtypes; MobileNetV2,
whose 1 x 1 convolutions have the shortest k, 13 % in float32 and 11 % in
bfloat16. (MobileNetV2 ran in three rounds of its own: the first two
rounds' MobileNetV2 figures shared the machine with other builds. The
517.9 and 576.9 ms runs did too: the load average rose to 2-9 in them.)

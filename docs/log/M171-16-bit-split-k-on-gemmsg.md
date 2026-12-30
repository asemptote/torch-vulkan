# 16-bit split-k products on gemmsg (M171)

Issues #75 and #51. M128 ran float16 and bfloat16 matrix products on
`gemmsg`'s 16-bit instances, in one launch, on GPUs without 16-bit
cooperative matrices. It left out products that `gemmsg` splits along k,
because the split's workspace holds float32 partial sums and the 16-bit
instances wrote 16-bit values. Those products kept the route of widened
copies: two widening copies, the float32 split product and its `splitk`
reduction, and a narrowing copy, 6 launches in all.

The products split along k are those with few output tiles and a long k.
That includes most weight gradients, `x.t() @ grad`, where k is the
number of tokens. A launch trace of a bfloat16 training step of a
two-layer transformer encoder on an AMD integrated GPU found 13 such
products. The step took 556 launches against float32's 481, and these
products accounted for 54 of the 75 extra.

## Change

- **The split kernel.** With `SPLIT = 1`, `gemmsg.slang`'s 16-bit
  instances store their float32 sums to the workspace as float32. T is
  float in those instances, so the store is the f32 kernel's.
- **The host.** `gemmsg16` splits a product exactly as the float32 product
  of the same shape would be split, with the same pieces and the same `kc`.
  It hands the float32 workspace to `split_k_finish`, whose `splitk`
  already has 16-bit instances (for `gemmcm`): they add the pieces in a
  fixed order in float32, scale them, add `beta * Cin` and round once.
- **Cin.** `splitk`'s float16 instance now widens Cin with
  `f32_from_f16_bits` (exact, denormals included, as `cast.slang`) rather
  than the hardware conversion. `gemmcm`'s split products use it too; for
  them this changes only float16 denormals in Cin, which become exact.

The partial sums are those of the float32 kernel on widened operands, in
the same order, and the reduction is the float32 one followed by a single
rounding. So a split 16-bit product has the bits of the route it replaces,
in 2 launches instead of 6.

## Tests

`test_subgroup_gemm_16bit_split` (float16, bfloat16) runs products with
few tiles and k from 3000 to 16384, with and without Cin (`addmm` with
`alpha` and `beta`; float16 denormals in Cin). For each it checks two
things:

- the launches equal the float32 product's;
- the bits are those of the float32 product of widened copies, rounded.

It skips if no product splits on the device; on the AMD integrated GPU
it runs.

## Measured

AMD integrated GPU (Radeon, Windows), ms per call; main and this change
alternated, three runs each. "(A.t)" is a weight gradient `g.t() @ x`,
with A column-major. Main takes 6 launches for the 16-bit products, this
change 2, and float32 takes 2 on both.

| product (m x k x n) | dtype | main | this change |
|---|---|--:|--:|
| 256 x 2048 x 1024 (A.t) | float32 | 1.94, 2.39, 1.94 | 2.26, 1.95, 1.94 |
| | bfloat16 | 2.52, 2.40, 2.39 | 1.99, 1.81, 1.81 |
| | float16 | 2.40, 2.40, 2.40 | 2.20, 1.94, 1.94 |
| 1024 x 2048 x 256 (A.t) | float32 | 1.70, 1.69, 1.71 | 1.68, 1.71, 1.70 |
| | bfloat16 | 2.28, 2.29, 2.29 | 1.64, 1.67, 1.65 |
| | float16 | 2.16, 2.40, 2.16 | 1.77, 1.85, 1.80 |
| 64 x 8192 x 64 | float32 | 0.37, 0.31, 0.37 | 0.32, 0.34, 0.37 |
| | bfloat16 | 0.59, 0.57, 0.60 | 0.34, 0.36, 0.39 |
| | float16 | 0.59, 0.72, 0.60 | 0.36, 0.36, 0.41 |
| 256 x 4096 x 256 | float32 | 0.87, 0.82, 0.87 | 0.82, 0.85, 0.89 |
| | bfloat16 | 1.24, 1.23, 1.20 | 0.90, 0.90, 0.90 |
| | float16 | 1.38, 1.21, 1.20 | 0.95, 0.96, 0.98 |

The split 16-bit products are 20 to 40% faster than before. They are now
about level with float32: bfloat16 slightly faster at the larger sizes,
where it moves half the bytes, and float16 within 10%. float16 widens its
operands in software (M128).

A training step of a two-layer transformer encoder (d = 256, 16 x 128
tokens, AdamW), median of five pairs of steps, two runs each:

| dtype | main | this change |
|---|--:|--:|
| float32 | 61.0, 61.1 ms (481 launches) | 60.7, 60.8 ms (481) |
| bfloat16 | 62.1, 62.3 ms (556) | 57.5, 57.5 ms (502) |
| float16 | 66.1, 66.1 ms (556) | 62.5, 62.4 ms (502) |

The bfloat16 step is now 5% faster than float32's.

NVIDIA and recent AMD discrete GPUs run 16-bit products on cooperative
matrices (`gemmcm`), not on this route. There, this change only affects
float16 denormals in a split product's Cin. Measurements on the L40S and
H100 are pending.

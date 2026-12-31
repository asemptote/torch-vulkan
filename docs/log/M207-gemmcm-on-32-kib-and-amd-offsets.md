# M207: gemmcm on GPUs with 32 KiB of shared memory, and AMD's dropped offsets

AMD's RDNA2 integrated GPUs (the test machine's Radeon 680M: 12 compute
units, 32 KiB of shared memory) list float16 cooperative matrices of
16 x 16 x 16 into float32 and float16, but no bfloat16 ones. Cooperative
matrices were turned off there, because `gemmcm.slang`'s large tile
(128 x 256) needs 38 KiB of shared memory, and so do `convcm.slang`'s and
`convcmw.slang`'s tiles. Its medium (128 x 128, 24 KiB) and small (64 x 128,
19 KiB) tiles fit. So float16 products ran on `gemmsg.slang`'s 16-bit
instances at 0.4-0.7 TFLOP/s, against a peak of 3.7.

## Peaks (#51)

Measured with scratch kernels: 8 independent chains of fused multiply-adds,
or 8 independent cooperative-matrix accumulators per subgroup on fragments
loaded from shared memory, timed by the slope between N and 2N iterations
so that launch and synchronisation costs cancel. (Fragments filled with a
constant let the AMD driver fold the products: a false 12.5 TFLOP/s.)

| TFLOP/s | float32 FMA | float16 (half2) FMA | float64 FMA | coopmat f16 -> f32 | coopmat f16 -> f16 | main's products, f32 / f16 / bf16 |
|---|---|---|---|---|---|---|
| Radeon 680M (RDNA2, Windows 26.1.1) | 1.66 | 4.2 | 0.13 | 3.69 | 2.04 | 0.54-0.62 / 0.56-0.66 / 0.62-0.70 |
| Intel HD 530 (Mesa) | 0.40 | 0.78 | 0.096 | (8 x 8 x 16 only) | | 0.10-0.12 / 0.09-0.10 / 0.09-0.11 |

## The change

- `context.rs`: cooperative matrices need 24 KiB of shared memory (the
  medium tile), not 38.
- A new capability bit, 2048 (`kFeatureShared38K`): at least 38 KiB.
  Without it:
  - `coop_plan` uses the medium tile where it would use the large one
    (`TORCH_VK_GEMM_TILE=l` included);
  - `use_convcm` is off, so 16-bit convolutions keep their columns 16-bit
    and multiply them on `gemmcm` (the route NVIDIA took before `convcm`),
    not as `convcm`/`convcmw`, and not on `gemmsg` (M190);
  - two to eight 16-bit vectors stay on `gemv4.slang`.
- The HD 530 is unchanged: Mesa lists no 16 x 16 shapes there.

## AMD's driver drops an offset

On the 680M every `gemmcm` result came out wrong at first: a single 1 in A
and in B came out as 4.0 in every eighth column. Fragment loads and stores
from shared memory were all correct in scratch kernels: `half`, `uint` and
`uint4` arrays, MatrixA and MatrixB, both layouts, offsets, one to four
subgroups, and `gemmcm`'s whole compute core on staged blocks.

The fault was in the 16-byte global loads, `(uint4*)(p.a + off)`: a float16
pointer offset first, then cast. On AMD the M58 pass (`push_pointers.rs`)
makes the cast `OpConvertPtrToU` of the `OpPtrAccessChain`, then
`OpConvertUToPtr` to a `uint4` pointer. That is valid, and it keeps the
offset. AMD's Windows driver (26.1.1, RDNA2) drops it: every load reads
from the base's address. A one-load scratch kernel shows it:

| | `(uint4*)(p.a + off)` | `(uint4*)p.a + off / 8` |
|---|---|---|
| AMD, rewritten (as run) | elements 0-7 at every offset | right |
| AMD, the cast kept as `OpBitcast` | the process crashes making the pipeline (as M58 found) | |
| HD 530, as compiled and rewritten | right | right |

So the driver is at fault, not the pass. The alternative it doesn't crash on
is to cast first and offset the wide pointer, as `gemv4.slang` does. Now
`gemmcm`, `convcm` and `convcmw` do that (seven loads). The offset is a
multiple of 8 wherever these loads are defined: each is `loadAligned<16>`,
and its operand's address is 16-byte aligned (`coop_mode`, and
`convolution.cpp`'s `% 16` checks). So the address is the same.

- `convcm` and `convcmw` are changed but untested on any GPU that runs them:
  NVIDIA, and AMD GPUs with 38 KiB of shared memory (RDNA3), which on
  Windows would have read wrong operands in `gemmcm` and `convcm` alike.
  They await a bit check on NVIDIA.
- A Rust test (`push_pointers::no_cast_after_an_offset`) fails for any kernel
  that, rewritten, converts an access chain's pointer to an integer. Before
  this change it listed exactly `gemmcm` and the 12 `convcm`/`convcmw`
  variants.

## Results

On the 680M, against main (c75fdd2), vk-only. Each figure is the best of
two runs, the two builds alternating. Several agents share this GPU and
CPU, so a run's figures vary by up to 40 %. The differences below are
larger than that, but the choice between the medium and small tiles could
not be tuned within it, so `coop_plan`'s rule stays as it is.

float16 products, TFLOP/s:

| | 512 | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|
| a @ b, main | 0.32 | 0.67 | 0.65 | 0.45 | 0.45 |
| a @ b, gemmcm | 0.60 | 1.14 | 1.41 | 1.31 | 1.24-1.44 |
| a @ b.T, main | 0.33 | 0.44 | 0.62 | 0.42 | 0.59 |
| a @ b.T, gemmcm | 0.73 | 1.11 | 1.65 | 1.38-1.77 | 1.61-1.81 |

Batched products (32 x 256^2 up to 4 x 2048^2) ran 1.2-3.0x faster. A
Linear's x @ W.t() ([2048, 1024] by [4096, 1024], and [2048, 4096] by
[1024, 4096]) ran 1.7-4x faster.

Each product's largest error against float64, scaled by sqrt(k), is the
same to three digits as main's (gemmsg's float32 sums of widened operands,
rounded once). gemmcm also sums in float32, but in another order: the
results differ at rounding level, within the existing tolerances
(`test_coopmat_16bit_gemm` and the convolution tests pass).

float16 convolutions (N 8, ResNet-like shapes), ms, main -> branch:

| shape | forward | forward + backward |
|---|---|---|
| 64 -> 64, 3 x 3, 56 x 56 | 10.27 -> 6.77 | 14.49 -> 9.65 |
| 128 -> 128, 3 x 3, 28 x 28 | 4.10 -> 3.12 | 13.17 -> 6.36 |
| 256 -> 256, 3 x 3, 14 x 14 | 4.26 -> 4.28 | 13.30 -> 8.32 |
| 512 -> 512, 3 x 3, 7 x 7 | 4.67 -> 4.09 | 13.29 -> 12.10 |
| 256 -> 64, 1 x 1, 56 x 56 | 3.27 -> 3.32 | 9.85 -> 6.19 |
| 64 -> 256, 1 x 1, 56 x 56 | 4.11 -> 4.68 | 8.98 -> 7.40 |
| 128 -> 256, 3 x 3 stride 2, 28 x 28 | 3.81 -> 2.13 | 10.19 -> 7.16 |
| 3 -> 64, 7 x 7 stride 2, 112 x 112 | 2.14 -> 2.03 | 8.10 -> 6.37 |

One forward got slower: the 1 x 1 from 64 to 256 channels, by 14 %. Forward
and backward together are faster for every shape, so it is accepted rather
than given its own rule. bfloat16 (no cooperative matrices here) is
unchanged, within the noise.

Two to eight float16 vectors by a [4096, 4096] weight (x @ W.t()) ran 4-6x
slower on gemmcm (0.02-0.05 TFLOP/s) than on `gemv4.slang` (0.10-0.30), so
they stay on `gemv4` where the large tile is missing. A trace shows
`gemv4_f16_c2` to `_c8` on the branch, as on main, and the times match
within the noise.

First use: no new kernels or variants. The medium and small tiles were
already built for every GPU, so the build and slangc's memory are
unchanged. A fresh process's first 1024^2 float16
product took 12 ms on the branch, 38 ms on main's gemmsg, with pipelines
made in-process and the driver's own cache allowed.

Suites: AMD 680M 3775 passed, 216 skipped. The tests of `gemmsg`'s 16-bit
bits, for products and convolutions, now skip there; `test_coopmat_16bit_gemm`
and the cooperative-matrix product-route convolution tests now run. Intel HD 530: 3808 passed, 183 skipped, as on main. Rust: the
vkcore library tests pass, the new one included; clippy is clean.

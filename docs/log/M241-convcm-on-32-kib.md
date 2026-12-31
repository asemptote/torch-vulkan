# M241: implicit 16-bit convolutions on GPUs with 32 KiB of shared memory

M207 let `gemmcm.slang` run on GPUs with 32 KiB of shared memory (the
Radeon 680M) by standing its medium tile (128 x 128, 24 KiB) in for the
large one (128 x 256, 38 KiB). It left the implicit convolutions,
`convcm.slang` and `convcmw.slang`, off there: their large tiles need the
same 38 KiB. So 16-bit convolutions still built im2col columns and
multiplied them on `gemmcm`. On the 680M the columns, transposes and
copies took 32-55 % of a float16 3 x 3 convolution's forward (batch 8,
ResNet's shapes; the convolution against the bare product of its shape).

Both kernels already have the medium tile: their `TILE` axis is `l`, `m`
and `s`, and the medium and small tiles fit in 32 KiB (`convcm` 24 KiB and
19 KiB, `convcmw` 23 KiB and 19 KiB). They also carry M207's
cast-then-offset loads, which until now no GPU that runs them had tested.

## The change

- `use_convcm` no longer asks for 38 KiB of shared memory
  (`kFeatureShared38K`).
- The forward (`conv_implicit`) already takes its tile from `coop_tile`,
  which maps the large tile to the medium one without 38 KiB (M207).
- The weight gradient (`weight_grad_implicit`) chose between the small and
  large tiles itself: it now takes the medium one (128 x 128) where the
  large one does not fit.
- The tests' `_conv_coop` drops the 2048 bit, so the implicit kernels'
  tests run on the 680M too.

## Results

Radeon 680M (Windows, AMD's driver), branch 9f1b658, float16; the 680M
has no bfloat16 cooperative matrices, so bfloat16 convolutions are
unchanged there. A trace of a 3 x 3 convolution of [4, 64, 28, 28] into
128 channels shows `convcm_f16_m` for the forward and input gradient and
`convcmw_f16_m` for the weight gradient.

**Bits.** 16 shapes (ResNet's 3 x 3 at stride 1 and 2, the 7 x 7 stem,
grouped, channels last, dilated, 5 x 5 at stride 2, a 1 x 1), forward,
input and weight gradients, against `TORCH_VK_CONV=im2col` (columns and a
`gemmcm` product): 14 of 48 results the same bits. The other 34 differ in
0.1 % of their elements or fewer: both routes sum in float32 and round
once, in different orders. Against float64, the largest error of each
route, in units of the last place of the sum's magnitude, is the same to
three digits in every case, at most 0.31 (forward of the stem). So the
differences are rounding-order ties, within the existing tolerances
(`test_nn.py`'s convolution tests passed on the 680M: 224 passed, 113 skipped; the implicit 16-bit tests, which now run there, 67 passed, their bfloat16 cases skipped).

**Timings.** Float16, batch 8 unless noted, `TORCH_VK_CONV=im2col` (the
route without this change) -> the implicit kernels, best of three
alternating rounds (ms), on branch 0ae8b4a, with the PC otherwise idle
(no builds, CPU under 5 %):

| shape | forward | input gradient | weight gradient |
|---|---|---|---|
| 64->64, 56^2 | 3.08 -> 2.05 | 2.94 -> 2.05 | 3.21 -> 1.61 |
| 128->128, 28^2 | 1.90 -> 1.34 | 1.92 -> 1.56 | 1.78 -> 1.64 |
| 256->256, 14^2 | 2.44 -> 2.03 | 2.54 -> 1.92 | 2.04 -> 1.55 |
| 512->512, 7^2 | 2.71 -> 2.40 | 2.90 -> 3.00 | 4.35 -> 1.53 |
| 64->128, 56^2, stride 2 | 1.16 -> 1.27 | 2.41 -> 2.10 | 1.14 -> 1.01 |
| 128->256, 28^2, stride 2 | 2.21 -> 1.28 | 2.44 -> 2.23 | 1.21 -> 1.26 |
| 256->512, 14^2, stride 2 | 1.73 -> 2.04 | 3.67 -> 3.66 | 1.47 -> 1.52 |
| stem 3->64, 7 x 7, 224^2, stride 2 | 4.98 -> 3.63 | 13.28 -> 13.26 | 5.57 -> 3.52 |
| 128->128, 56^2, 32 groups | 2.37 -> 1.99 | 2.12 -> 2.22 | 2.76 -> 2.78 |
| 256->256, 28^2, 8 groups | 4.17 -> 1.68 | 3.47 -> 1.91 | 2.56 -> 1.87 |
| 64->64, 56^2, channels last | 12.27 -> 2.24 | 3.76 -> 2.62 | 12.44 -> 1.86 |
| 256->256, 14^2, channels last | 2.66 -> 1.89 | 2.58 -> 2.26 | 2.57 -> 1.87 |
| 32->48, 17 x 23, dilation 2 (N 4) | 0.32 -> 0.21 | 0.44 -> 0.31 | 0.46 -> 0.24 |
| 5 x 5, 24->40, 33 x 31, stride 2 (N 2) | 0.29 -> 0.19 | 0.31 -> 0.29 | 0.28 -> 0.36 |
| 96->160, 20^2 | 2.27 -> 1.80 | 1.92 -> 1.32 | 1.31 -> 1.21 |
| 1 x 1, 256->64, 56^2 | 2.73 -> 2.53 | 1.99 -> 2.13 | 1.20 -> 1.21 |

- Over the 48 passes, the implicit kernels are 1.35 times as fast
  (geometric mean), 140 ms -> 97 ms in all. 31 passes are more than
  10 % faster, up to 6.7 times on channels-last inputs.
- Four are more than 5 % slower: the forward of 64 -> 128 and 256 -> 512
  at stride 2, the 1 x 1 input gradient and the 5 x 5 weight gradient.
  Each loses 0.1-0.3 ms, and between rounds the same pass varied
  by 5-30 %, so their sign is uncertain. Even the losses don't share a
  rule (stride 2 at 128 -> 256 is 1.7 times faster), so the kernels run
  for every shape, as on GPUs with 38 KiB: no per-shape gate.

**Training steps.** Float16, batch 8, 224^2, one optimiser step on the
merged branch (99d3fcb), three alternating rounds (ms), the PC otherwise
idle:

| model | `TORCH_VK_CONV=im2col` | implicit kernels |
|---|---|---|
| ResNet-18 | 140.8, 140.1, 140.2 | 106.9, 106.9, 107.3 (-24 %) |
| MobileNetV2 | 100.8, 100.9, 101.2 | 100.3, 100.3, 100.4 (-0.6 %) |

ResNet-18's step includes both slower stride-2 forwards (each once per
step), and it is still 33 ms faster. MobileNetV2 has one dense 3 x 3
convolution, its stem; the rest are depthwise and 1 x 1, and their
times barely moved.


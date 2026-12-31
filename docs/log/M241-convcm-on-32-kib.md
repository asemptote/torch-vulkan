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

**Timings: not measured yet.** A first set of alternating timings was taken
while the PC's antivirus kept CPU cores busy, which made them unreliable
(the same pass varied by up to 35 % between rounds). They are not used.
The default is to be set per shape where convcm and convcmw are faster,
once the timings can be repeated.

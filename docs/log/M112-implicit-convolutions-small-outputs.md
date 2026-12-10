# M112: Implicit 16-bit convolutions for small outputs

Issue #161. M110's implicit convolutions on cooperative matrices
(`convcm.slang`, `convcmw.slang`) left two of ResNet's layer shapes on the
im2col rows:

- **The forward with too few output tiles.** At 7 × 7 outputs, ResNet's
  512 channels give 8 × 13 small tiles for batch 32, fewer than the L40S's
  142 SMs. There `gemm()` splits the rows' product along k, and the implicit
  kernel, unsplit, was 15 % slower than that, so `conv_implicit` declined.
  The input's gradient takes the same route (a transposed convolution), so
  it declined too.
- **The weight's gradient with OH OW not a multiple of 8.** `convcmw.slang`
  read g in 16-byte pieces of 8 output positions, each within one sample's
  row of g. ResNet's 14 × 14 (196) and 7 × 7 (49) outputs are not
  multiples of 8.

## Change

**The forward split along k.** Where `coop_tile` finds too few tiles,
`conv_implicit` now takes the small tile (64 × 128) and splits k into
pieces, as `convcmw.slang` does: enough for about two workgroups per SM, each
piece at least 16 blocks of k. Workgroup z sums its piece and stores the
float32 sums, without the bias, to a workspace [N, Z, Co, OH OW] (`SPLIT`).
`splitk.slang` then adds the pieces up in a fixed order, adds the bias and
rounds once into y, in either of y's layouts. Its host side is now
`split_k_finish` (linalg.cpp), shared with `split_k_gemm`.
`TORCH_VK_CONVCM=nosplit` restores the rows there, for comparisons.

**The weight's gradient for any OH OW of at least 64.** Where OH OW is not
a multiple of 8 (spec constant `AL` 0), `convcmw.slang` reads a piece of g
as 8 loads of one value, moving to the next sample's row of g where a row
ends. Below 64 positions the rows stay faster, because the pieces cross
rows too often: on the L40S, ResNet's 512 channels at 7 × 7 took 0.214 ms
this way against 0.185 ms with the rows.

## Results

L40S, bfloat16 (float16 alike), batch 32, ms. "Before" is M110's build;
both ran alternated twice, agreeing to 0.001 ms:

| | before | after |
|---|--:|--:|
| forward, 512 channels, 7 × 7 | 0.176 | 0.138 |
| input's gradient, 512 channels, 7 × 7 | 0.222 | 0.178 |
| weight's gradient, 256 channels, 14 × 14 | 0.215 | 0.190 |
| ResNet-18 training step | 13.13 | 13.04 |
| ResNet-18 forward | 4.73 | 4.65 |

ResNet-50 and MobileNetV2 are unchanged: their 7 × 7 layers are mostly 1 × 1
(pointwise) convolutions, which take other kernels.

## Tests

`test_conv_implicit_16bit` gains two split cases (512 channels at 7 × 7; a
bias and a channels-last input at 7 × 9). `test_conv_implicit_weight_grad_16bit`
gains four cases with OH OW not a multiple of 8, one of them in several
pieces that end mid-row, and one 7 × 7 case that stays on the rows. All are
within half an ulp of the format at the sum's magnitude, against float64.

## Left for later

- Weight gradients at 7 × 7, which stay on the rows.
- The stem (3 channels, stride 2): its weight gradient (0.64 ms) and input
  gradient (0.95 ms) are the largest single convolution costs left in
  ResNet-18's step.
- Grouped convolutions (ResNeXt) still take the rows.

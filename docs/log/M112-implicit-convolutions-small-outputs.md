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
- **The weight's gradient with C not a multiple of 8**, such as the stem's
  3 channels at stride 2: `convcmw.slang` read 8 channels of one input
  position in one load. The stem's rows are 147 values for each of
  401,408 output positions at batch 32, 118 MB in bfloat16, written and read
  back for a product with only 64 rows.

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

**The weight's gradient for C not a multiple of 8, at any stride.** With
`BF`, `convcmw.slang` reads x channels first, as it is, one value at a
time, each value of a piece under its own tap (as `convcm.slang`'s `CF` 2
does for the forward), with zeros past KH KW C. The rows' size was the
reason for keeping stride 1 elsewhere; here they are the cost.

## Results

L40S, bfloat16 (float16 alike), batch 32, ms. Each pair of builds ran
alternated twice, agreeing to 0.01 ms. The first three rows against M110's
build (the split forward and OH OW not a multiple of 8):

| | before | after |
|---|--:|--:|
| forward, 512 channels, 7 × 7 | 0.176 | 0.138 |
| input's gradient, 512 channels, 7 × 7 | 0.222 | 0.178 |
| weight's gradient, 256 channels, 14 × 14 | 0.215 | 0.190 |

The stem's weight gradient (`BF`), against the build with the first two
changes only:

| | before | after |
|---|--:|--:|
| weight's gradient, the stem (3 to 64 channels, 7 × 7, stride 2) | 0.642 | 0.399 |
| ResNet-18 training step | 12.98 | 12.72 |
| ResNet-50 training step | 33.82 | 33.57 |

With all three, ResNet-18's step is 2.6 % faster than with M110's build
(13.13 ms before main's other changes, 12.72 after); MobileNetV2's is
unchanged, its 7 × 7 layers being pointwise and depthwise convolutions,
which take other kernels.

## Tests

`test_conv_implicit_16bit` gains two split cases (512 channels at 7 × 7; a
bias and a channels-last input at 7 × 9). `test_conv_implicit_weight_grad_16bit`
gains four cases with OH OW not a multiple of 8, one of them in several
pieces that end mid-row, one 7 × 7 case that stays on the rows, and three
with C not a multiple of 8 (the stem's shape among them). All are
within half an ulp of the format at the sum's magnitude, against float64.

## Left for later

- Weight gradients at 7 × 7, which stay on the rows.
- The stem's input gradient (0.95 ms) is the largest single convolution
  cost left, but a training step does not compute it (the images need no
  gradient).
- Grouped convolutions (ResNeXt) still take the rows.

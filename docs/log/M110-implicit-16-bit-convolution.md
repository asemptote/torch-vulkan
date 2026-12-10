# M110: Implicit 16-bit convolutions on cooperative matrices

Issues #161 and #75. In ResNet-18's bfloat16 training step on the L40S,
convolutions took more than half the time. Where 16-bit products run on
cooperative matrices (`gemmcm`, M22, M62), a convolution built im2col rows
(`im2col.slang`, M90): a copy of the input with each value repeated once
per tap, 9 times the input for a 3 × 3 kernel. The product then read the
rows back, and a transposing copy turned its [Co, N OH OW] result into
[N, Co, OH, OW] (M85). The weight's gradient read the same rows (M91, M97).
On the L40S, for 64 channels at 56 × 56 and batch 32, the rows are 115 MB
written and read again, around a product of 7.4 GFLOP that the tensor
cores do in about a tenth of a millisecond: the convolution ran at
15 TFLOP/s.

## Change

Two kernels, each `gemmcm.slang`'s tiles, fragments and pipelined staging
in shared memory, with operands gathered from the input in place of the
rows (an implicit GEMM).

**`convcm.slang`, the forward.** y [Co, N OH OW] = W [Co, KH KW C] ×
B [KH KW C, N OH OW], with the weight's taps outer and channels inner
(a small copy of the weight), so a 16-byte piece of B that a thread stages
is 8 channels of one input position under one tap. B is read from the input
as it is, in one of three ways (`CF`):

- channels last ([N, H, W, C]): one aligned 16-byte load per piece, or
  zeros where the tap falls in the padding;
- channels first (PyTorch's default layout): 8 loads of one value, a plane
  apart. Consecutive threads take consecutive output positions, so a
  subgroup's loads of one channel are contiguous along the input's rows;
- channels first with C not a multiple of 8 (an image's 3 channels): each
  value of a piece under its own tap, and the weight's rows padded with
  zeros to a multiple of 8.

The result is stored as [N, Co, OH, OW] directly, or channels last where
the input or the weight is (what `convolution` returns for those). The bias
is added to the float32 sums, which are rounded once, as before.

Narrow outputs (rows of fewer than 16 positions) read a channels-last copy
instead: channels first, a subgroup's loads of one channel span several
short rows, and 256 channels at 14 × 14 took 0.156 ms against 0.135 with
the copy. Where the product would split k for want of tiles (ResNet's 512
channels at 7 × 7: 104 small tiles on 142 SMs), the rows and `gemmcm`'s
split k stay: there the implicit product ran 15 % slower.

**`convcmw.slang`, the weight's gradient.** gw [Co, KH KW C] = g [Co, N OH OW]
× B [N OH OW, KH KW C], with g read in place ([N, Co, OH OW], 8 positions
per piece, so OH OW must be a multiple of 8) and B gathered as in the
forward from a channels-last copy of the input (C a multiple of 8). The sum
over positions is long and the result small, so it runs in pieces, each
workgroup's float32 sums written to a workspace that a sum over the pieces
adds up in a fixed order; the weight's layout is restored and the result
rounded once in one copy. Pieces: at least 16 blocks of k each, and about
8 subgroups per SM (one large tile's workgroup, two small tiles'): more
pieces cost more in the workspace than they gained for large tiles, fewer
left small tiles' SMs half idle (see the comment in `weight_grad_implicit`).

The input's gradient needed nothing new: it is a convolution of g with the
flipped weight (stride 1) or a stride-1 convolution per phase (M46), and
those now take `convcm`.

`TORCH_VK_CONV=im2col` turns both off (the rows, as before);
`TORCH_VK_CONVCM=last` makes the forward always read a channels-last copy,
for comparisons.

## Measured

L40S (142 SMs), batch 32 unless stated, bfloat16, ms, best of 5 runs of 10:
`TORCH_VK_CONV=im2col` (before) against the default (after). float16 is
within a few percent of bfloat16 throughout.

| input, weight, stride | forward | weight gradient | input gradient |
|---|--:|--:|--:|
| [3, 224²], [64, 3, 7, 7], 2 | 0.629 → 0.341 | (unchanged) | |
| [64, 56²], [64, 64, 3, 3], 1 | 0.502 → 0.183 | 0.518 → 0.179 | 0.458 → 0.188 |
| [64, 56²], [128, 64, 3, 3], 2 | 0.162 → 0.087 | 0.122 (the rows: 0.132 implicit) | 0.242 → 0.227 |
| [128, 28²], [128, 128, 3, 3], 1 | 0.226 → 0.127 | 0.204 → 0.136 | 0.211 → 0.135 |
| [128, 28²], [256, 128, 3, 3], 2 | 0.151 → 0.107 | 0.167 (the rows: 0.165 implicit) | 0.256 → 0.227 |
| [256, 14²], [256, 256, 3, 3], 1 | 0.258 → 0.136 | 0.219 → 0.212 | 0.269 → 0.146 |
| [512, 7²], [512, 512, 3, 3], 1 | 0.175 (unchanged) | (unchanged) | 0.220 → 0.219 |
| batch 128, [64, 56²], [64, 64, 3, 3], 1 | 1.792 → 0.637 | 2.200 → 0.601 | 1.717 → 0.660 |

The forward now runs at 35–58 TFLOP/s, against 12–42.

Training steps (forward, backward and SGD) and forward passes, torchvision
models in bfloat16 at batch 32, ms:

| model | training step | forward |
|---|--:|--:|
| resnet18 | 18.21 → 13.08 | 6.39 → 4.74 |
| resnet50 | 38.56 → 34.02 | 13.67 → 11.90 |
| mobilenet_v2 | 18.93 → 18.84 | 6.60 → 6.51 |

(Measured before the weight's gradient was limited to stride 1; the last
run with that change was cancelled, see the PR.)

(MobileNetV2's convolutions are depthwise and pointwise, which other kernels
take.)

Accuracy: every case of the new tests (taps 2 × 2 to 7 × 7, strides,
dilation, asymmetric padding, C from 3 to 64 and Co not a multiple of 16,
channels-last and misaligned inputs, bias or none, many tiles and many
pieces of the sum) within half an ulp of the format at the sum's magnitude
against float64, as before.

## Left for later

- Grouped convolutions (ResNeXt's 4 channels per group) and 3-D ones still
  take the rows.
- The weight's gradient needs OH OW a multiple of 8 (ResNet's 7 × 7
  layers), C a multiple of 8 (the stem) and stride 1 (with a stride the
  implicit product was no faster than the rows, which are then a quarter
  the size).
- GPU-assisted validation (`TORCH_VK_VALIDATE=gpu`) reports problems in
  `gemmcm`'s cooperative-matrix loads and stores too, and crashed in
  `convcmw`'s large tile; the core checks (`TORCH_VK_VALIDATE=1`) pass every
  new test.
- Split k for the forward where the output has few positions (7 × 7), in
  place of the rows' fallback.

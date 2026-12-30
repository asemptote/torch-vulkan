# M113: Grouped implicit 16-bit convolutions

Issue #161. M110 and M112's implicit convolutions on cooperative matrices
(`convcm.slang`, `convcmw.slang`) took only ungrouped convolutions. A
ResNeXt-50 32x4d bfloat16 training step at batch 32 took 50.1 ms on the
L40S, against ResNet-50's 33.7 ms. Its 3 × 3 convolutions have 32 groups of
4, 8, 16 or 32 channels, and there:

- **The forward** went through `conv_few_outputs` (`dwconv.slang`) for
  groups of up to 16 output channels, and through im2col rows and a product
  per group above that: 0.37–0.41 ms for each of the 28 × 28 and 14 × 14
  layers.
- **The weight gradient** went through `dwconv.slang`'s grouped mode (M92)
  for groups of up to 8 channels, and through the rows above that.
- **Weight gradients with fewer than 64 output positions** (7 × 7) stayed on
  the rows even ungrouped. M112's one-value-at-a-time reads of g were slower
  there.

## Change

**Groups in the forward.** Workgroup z is the group (`GROUPS`, spec
constant 4). A group's m = Co / G rows of the weight are rows
`grp m + gm` of the weight as it is. Its C = Cx / G input channels start
at channel `grp C` of x, channels last (stride Cx between positions) or
channels first (plane `grp C`). Its results go to channels `grp m + gm` of
y. Groups of up to 64 output channels, or for which `coop_tile` finds too
few tiles, take the small tile, since the groups fill the GPU between them.
No split along k for groups. Groups whose channels are not a multiple of 8
(ResNeXt's first stage, groups of 4) stay on `conv_few_outputs`: the
implicit product took 0.42 ms there, against 0.40.

**Groups in the weight gradient.** Workgroup z = piece × G + group. A
group's rows of g are channels `grp m + gm` (stride Co between samples),
and its columns of x are channels `grp C + c`. The workspace
[Z, Co, KH KW C] is the same for every group, so the sum over pieces and
the copy into [Co, C, KH, KW] are unchanged. Grouped, the kernel runs at
any stride, since the rows are a product per group. `convolution_backward`
now tries it before `conv_grouped_weight_grad`, and it declines groups of
fewer than 8 channels:

| groups (L40S, bf16, batch 32) | `dwconv` (M92) | implicit |
|---|--:|--:|
| 128 channels at 56 × 56, groups of 4 | 0.46 ms | 1.37 ms |
| 256 at 28 × 28, groups of 8 | 0.49 | 0.25 |
| 256 at 56 × 56 → 28 × 28, groups of 8 | 0.57 | 0.47 |

**g channels last for fewer than 64 positions (`AT`, spec constant 2 of
`convcmw.slang`).** Where OH OW is not a multiple of 8 and is below 64, and
a group's output channels are a multiple of 8, g is copied channels last
([N OH OW, Co]). Each piece of A is then 8 channels at one position, one
aligned load. It is stored to shared memory as [k][m] in the space of
[m][k] (BK (BM + 8) / 8 ≤ BM (BK + 8) / 8 because BM ≥ BK) and loaded
column major. At 14 × 14 the one-value-at-a-time reads stayed faster for
groups (0.150 ms against 0.181 for 512 channels in groups of 16), so `AT`
stops at 64 positions. `TORCH_VK_CONVCMW=noat` turns it off, and `=at` uses
it wherever the channels allow, for comparisons.

| weight gradient at 7 × 7 (L40S) | rows | `AT` |
|---|--:|--:|
| 1024 channels, groups of 32 | 0.251 ms | 0.106 ms |
| 1024 at 14 × 14 → 7 × 7, groups of 32 | 0.256 | 0.160 |
| 64 channels | 0.119 | 0.070 |
| 2048 to 512 channels | 0.496 | 0.427 |
| 512 channels | 0.182 | 0.196 |

The one loss, ResNet's 512 channels, is 7 % (0.014 ms). In this session's
runs, M112's build on the rows took 0.197 ms there too, against 0.182 with
`TORCH_VK_CONV=im2col` on this branch.

## Results

L40S, bfloat16, batch 32, contiguous inputs, against M112's build (two
alternating runs, which agreed within 1 %):

| | before | after |
|---|--:|--:|
| ResNeXt-50 32x4d training step | 50.1 ms | 41.8 ms |
| ResNet-50 training step | 33.8 | 33.7 |
| ResNet-18 training step | 12.9 | 12.2 |

| ResNeXt's grouped 3 × 3 layers (ms) | forward | weight | input |
|---|--:|--:|--:|
| 128 at 56 × 56 (groups of 4) | 0.40 → 0.40 | 0.46 → 0.47 | 0.42 → 0.44 |
| 256 at 56 × 56, stride 2 | 0.39 → 0.15 | 0.56 → 0.47 | 0.68 → 0.43 |
| 256 at 28 × 28 | 0.38 → 0.15 | 0.49 → 0.25 | 0.46 → 0.16 |
| 512 at 28 × 28, stride 2 | 0.38 → 0.22 | 0.47 → 0.26 | 0.36 → 0.27 |
| 512 at 14 × 14 | 0.37 → 0.11 | 0.45 → 0.15 | 0.39 → 0.13 |
| 1024 at 14 × 14, stride 2 | 0.18 → 0.12 | 0.26 → 0.16 | 0.23 → 0.21 |
| 1024 at 7 × 7 | 0.17 → 0.07 | 0.23 → 0.11 | 0.19 → 0.09 |

The input's gradient is a transposed convolution, which reaches the grouped
forward through the existing routes.

An earlier run of the same steps with the model and input channels last
took 168 ms for ResNet-50 and 215–223 ms for ResNeXt, about 5 times as long
as contiguous. That is a separate matter, and it is not looked into here.

## Follow-up: g channels last already

In a channels-last model's backward, g arrives channels last. The weight
gradient read it contiguous (`g.contiguous()`, a copy of the whole of g
for each layer) except under `AT`, which copied it channels last. Where g
is channels last already and a group's output channels are a multiple of
8, `AT` can now apply whatever OH OW, and read g in place: no copy at all.
(Contiguous g keeps the rule above.)

This is off by default, behind `TORCH_VK_CONVCMW=glast`, until it is
measured and tested on the L40S. The route needs cooperative matrices, and
neither GPU available while the cluster was unreachable (the AMD test GPU
and the Intel HD 530) nor CI's lavapipe has them, so it has not run yet.
Turning it on by default is the follow-up. `test_conv_weight_grad_g_last`
runs the `all_last` cases of `test_conv_implicit_weight_grad_16bit` with
the switch on, in a subprocess; the cases themselves, in the main process,
check the default route with g channels last.

## Tests

- `test_conv_implicit_grouped_16bit`: groups of 4 to 128 channels, channels
  first and last, stride 2, a bias.
- `test_conv_implicit_grouped_weight_grad_16bit`: groups of 8 to 128
  channels, OH OW not a multiple of 8, 7 × 7 outputs, several pieces.
- New `AT` cases in `test_conv_implicit_weight_grad_16bit`, including
  ResNet's 512 channels at 7 × 7, and a case with Co not a multiple of 8 that
  keeps the one-value-at-a-time path.

All checked against float64, within half an ulp of the format at the sum's
magnitude. On the L40S, `tests/python`: 2844 passed, 28 skipped. On devices
without 16-bit cooperative matrices the new cases are skipped (126 passed
on the AMD test machine).

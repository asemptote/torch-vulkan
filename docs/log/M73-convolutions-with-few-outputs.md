# Convolutions with few output channels, summed directly (M73)

Issue #128 (the model benchmarks, M63). After dlrm (M65), the slowest model
against CUDA was TorchBench's `pytorch_stargan`: 62.4 ms on vk for CUDA's
5.48 (float32 inference, L40S), ×11.4.

## Cause

StarGAN's generator, batch 16 at 128 × 128, timed module by module on the
L40S: 27 ms of its 61 were two convolutions at 128 × 128, and 24 of those one
convolution, the last: 64 channels to 3 (RGB) by 7 × 7 taps. CUDA takes
0.9 ms for it.

vk ran it as every convolution not taken by a direct kernel: im2col columns
(each output position's 64 × 49 inputs, written out: 3.3 GB for the batch)
and a product of the 3 × 3136 weight with them. Writing and reading the
columns is the time, and the product of 3 rows fills a sixteenth of its
tiles. The time does not depend on the output channels: 23.8 ms for 1 to 32
of them.

## Fix

`shaders/dwconv.slang`, the depthwise convolution's direct kernel (one
invocation per output, the input read in place, taps outside it skipped),
now sums over CG input channels per group as well as over the taps: CG is 1
for depthwise convolutions, as before. `conv_forward` (`convolution.cpp`)
sends it convolutions with up to 16 output channels per group on NVIDIA and
AMD GPUs and up to 4 elsewhere (`TORCH_VK_CONV_FEW=n` sets the limit; 0
turns it off), after the depthwise and `conv4s` kernels and before the
columns. Each output's sum is in order (input channel, then taps), in T
(float32 for 16-bit types, rounded once), the bias added last: the same
arithmetic as the depthwise convolution.

## Effect

L40S, batch 16, ms (vk direct / vk columns / CUDA):

| convolution | 1 | 3 | 8 | 16 | 32 |
|---|--:|--:|--:|--:|--:|
| 64 → n, 7 × 7, 128² | 0.54 / 23.8 / 0.64 | 1.43 / 23.8 / 0.92 | 3.70 / 23.8 / 0.90 | 7.36 / 23.8 / 0.81 | 14.9 / 23.9 / 1.02 |
| 32 → n, 3 × 3, 256² | 0.32 / 9.11 / 0.62 | 0.85 / 9.22 / 0.91 | 2.07 / 9.30 / 1.01 | 4.07 / 9.64 / 0.49 | 8.17 / 16.3 / 0.60 |
| 256 → n, 3 × 3, 32² | 0.19 / 1.01 / 0.06 | 0.20 / 1.02 / 0.06 | 0.30 / 2.35 / 0.05 | 0.56 / 1.03 / 0.05 | 0.97 / 4.05 / 0.07 |
| 128 → n, 4 × 4 stride 2, 64² | 0.13 / 1.05 / 0.06 | 0.14 / 1.07 / 0.17 | 0.27 / 1.07 / 0.17 | 0.49 / 1.08 / 0.17 | 0.90 / 4.53 / 0.18 |
| 512 → n, 1 × 1, 16² | 0.12 / 0.08 / 0.01 | 0.12 / 0.18 / 0.01 | 0.13 / 0.19 / 0.01 | 0.13 / 0.19 / 0.01 | 0.17 / 0.19 / 0.01 |

The direct sum is faster everywhere up to 16 output channels but for the
single-channel 1 × 1 case (0.04 ms slower), and mostly beyond 16 too; the
limit stays at 16 because the direct sum's time grows with the output
channels, where the product's barely does (it reuses each column for all of
them). On an AMD integrated GPU (Windows, batch 2) it
was faster in every case up to 16 as well (64 → 3 by 7 × 7: 4.6 ms for 91).
Intel and Arm GPUs are not measured: there `conv4s` takes stride-1
convolutions first, and the limit of 4 only takes the cases whose products
would be three-quarters empty.

StarGAN's generator (batch 16, L40S): 60.9 → 38.5 ms. Of the rest, 24 ms are
its twelve 256-channel 3 × 3 convolutions at 32 × 32, 2.0 ms each for CUDA's
0.17. That gap is mostly arithmetic: CUDA's float32 convolutions use TF32
tensor cores by default (`torch.backends.cudnn.allow_tf32`), where vk keeps
float32 products, as `torch.backends.cuda.matmul` does by default.

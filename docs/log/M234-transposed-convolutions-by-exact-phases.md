# M234: transposed convolutions by exact phases

Part of #161. The input gradient of a strided convolution is a strided
transposed convolution. M46's `conv_transpose_phases` runs it as one
stride-1 convolution of the gradient with s Co output channels per strided
dim (the phases), each phase with T = floor((K - 1) / s) + 1 taps, then
interleaves the phases into the output and crops it. Where K is not a
multiple of s the phases have fewer real taps than T and the rest are
zeros: for ResNet's 3 × 3 convolutions at stride 2 the two phases per dim
have 2 and 1 real taps, both run with 2, so the four phases do 16 taps of
work for 9 real ones. The interleave (a permuting copy) and the crop
(another copy) then pass over the output twice.

On the HD 530 these input gradients ran at 31–44 GFLOP/s (counting only
the real taps), against 85–110 for the forward convolutions beside them
(M233): 2–3 times their forward's time.

## Change

`conv_transpose_exact_phases` gives each phase r along a strided dim its
own T_r = floor((K - 1 - r) / s) + 1 taps (k = r + t s, reversed), so the
taps add up to K per dim and no zeros are multiplied. Each phase is its own
convolution (padding chosen so that it produces exactly the outputs
o = q s + r - p inside [0, outlen)), written straight into a strided slice
of the output: one pass over the output, no interleave or crop. For a 2-D
stride-2 3 × 3 that is four convolutions, with 2 × 2, 2 × 1, 1 × 2 and
1 × 1 taps; the last is a pointwise product.

It applies where some strided dim's K is not a multiple of its stride, the
strided dims have dilation 1 and K >= s (so every phase has a tap);
otherwise `conv_transpose_phases` runs as before (where K is a multiple of
s its phases' taps are already exact). It costs one convolution launch per
phase instead of one in all.

By default it runs on Intel, where it was measured, where it saves at least
a third of the taps and has at least 2^25 multiply-adds (below). Other GPUs
keep `conv_transpose_phases` until it is measured there: the AMD GPU here
was not available. `TORCH_VK_CONVT_EXACT=0` or `1` forces it either way.

## Measured

HD 530 (Linux, Mesa), input gradients of 3 × 3 stride-2 convolutions,
batch 8, best of 5 × 3 after warm-up, two rounds alternating the routes
(within 0.5 % of each other); build of this change on 699f026, 31 Dec.
Milliseconds, phases against exact:

| input ← output channels, input size | float32 | bfloat16 |
|---|--:|--:|
| 64 ← 128, 56² | 22.1 → 14.2 | 24.0 → 16.0 |
| 128 ← 256, 28² | 22.9 → 15.0 | 24.2 → 16.1 |
| 256 ← 512, 14² | 29.6 → 16.6 | 30.7 → 17.6 |
| 128 ← 128, 56² | 42.2 → 23.7 | 45.6 → 27.0 |
| 256 ← 256, 28² | 43.7 → 24.1 | 45.8 → 26.1 |
| 512 ← 512, 14² | 57.9 → 28.2 | 59.8 → 30.1 |

The first three are ResNet-18's and -34's, the last three ResNet-50's
(v1.5, the stride on the 3 × 3). 1.5–2.1 times faster; the largest gains
where the output is smallest, where the old route's two copies and its
zero taps weighed most.

Smaller cases, same build and method, two rounds (ranges are the two
rounds where they differed by more than 3 %), milliseconds:

| case | float32 | bfloat16 |
|---|--:|--:|
| batch 1, 64 ← 128, 56² | 3.65 → 3.11 | 3.97 → 3.42 |
| batch 1, 256 ← 512, 14² | 13.0 → 7.5 | 13.7 → 8.2 |
| batch 1, 512 ← 512, 14² | 24.4 → 11.5 | 25.6 → 12.8 |
| batch 4, 512 ← 512, 4² | 24.2 → 11.2 | 25.3 → 12.3 |
| batch 4, 256 ← 256, 8² | 7.6 → 4.0 | |
| batch 4, 64 ← 64, 32² | 3.8 → 2.5 | |
| batch 4, 128 ← 128, 16² | 3.6 → 2.4 | |
| batch 4, 64 ← 64, 16² | 2.4 → 4.0 | |
| batch 4, 64 ← 64, 8² | 2.6 → 2.6–3.6 | 2.9–3.0 → 3.2–3.3 |
| batch 4, 5 × 5, 16 ← 32, 64² | 3.7–4.2 → 4.0 | 2.8–3.2 → 4.3–4.4 |
| batch 4, 5 × 5, 32 ← 64, 32² | 3.8–4.3 → 4.7 | 3.1 → 4.9 |
| batch 4, 7 × 7, 3 ← 64, 224² | 107.9 → 107.8 | 109.8 → 109.7 |

So the exact phases lose where they save little work for three more
launches: 5 × 5 at stride 2 (36 taps for 25) and the smallest sizes. The
7 × 7 row (a stem's input gradient, 3 channels out) took the same time
either way at 9 GFLOP/s; what limits it was not looked into here.

The default therefore asks for both: the phases' padded taps at least
1.5 times the real ones (3 × 3 at stride 2: 16 for 9, 1.78; 5 × 5: 1.44;
7 × 7: 1.31; 1-D 3 taps: 1.33) and at least 2^25 (34 million)
multiply-adds. The 3 × 3 cases measured with 38 million (the four
batch-4 rows at 4², 8², 16² with 128 channels, 32²) were 1.5–2.2 times
faster; those with 9.4 million (64 at 16²) and 2.4 million (64 at 8²)
slower, the first by 1.7 times. Between the two the crossing was not
measured, so the threshold sits just under the smallest gain; ResNet's
layers at batch 1 have 58 million and more. (The 16² to 32² rows are one
round, the default's choice confirmed in the same run.)

## Training step

ResNet with batch norm, training step (forward, backward), 224², batch 8,
TORCH_VK_CONVT_EXACT=0 against the new default, alternated over two
rounds (within 0.2 % of each other), best of 4 × 3 steps; HD 530, same
build, 31 Dec. Milliseconds:

| | phases | exact |
|---|--:|--:|
| ResNet-18, float32 | 1233 | 1206 |
| ResNet-18, bfloat16 | 1305 | 1276 |
| ResNet-50, float32 | 2727 | 2660 |
| ResNet-50, bfloat16 | 2958 | 2890 |

2 % off each step: the three stride-2 3 × 3 input gradients are a small
part of it, and the step's sum matches the per-layer savings above
(ResNet-18: 8 + 8 + 13 ms). This build does not have M233's weight
gradients; the two changes touch different gradients.

## Accuracy

The phases' sums leave out the zero taps, which added exact zeros, so the
result differs at most in the order of the real terms. The largest error
against float64, relative to the sum of |g| |w| behind each element, was
the same for both routes in every case above (3–4 × 10⁻⁷ in float32,
0.8–2 × 10⁻³ in bfloat16). `test_conv_transpose_exact_phases` checks
1-, 2- and 3-D cases (strides 2 and 3, K = 3, 5, 7, groups, padding 0 to 3,
output padding, a stride-1 dim beside a strided one) in float32 against
float64 and in int32 exactly; `test_conv_transpose_phase_routes_switched`
reruns every transposed-convolution test with the route forced each way.

# M233: weight gradients by im2col rows at stride 1, on Intel and AMD

Issue #161. Convolutions make up nearly all of a ResNet training step on
the Intel HD 530: about 95 % at batch 8, 224² (ResNet-18 1.23 s, ResNet-50
2.73 s, each convolution timed on its own). Most of them run at 85–110
GFLOP/s, the limit of the GPU's matrix products. One kind ran well below
that: the 3 × 3 weight gradient at large outputs with few channels. With 64
channels at 56 × 56 it took 49 ms against its forward's 17, and ResNet-18
has four of them.

## The two routes

A 2-D weight gradient of a dense convolution without cooperative matrices
(float32 everywhere; float16 and bfloat16 on GPUs without cooperative
matrices) takes one of two routes in `conv_weight_grad`:

- **Columns:** im2col columns [N L, C K] of x, a copy of g as [Co, N L], and
  one product [Co, N L] @ [N L, C K].
- **Rows (M91):** im2col rows [C K, N L] of x, written contiguously by
  `im2col.slang`, a transposing copy of g as [N L, Co], and the product in
  the other order, [C K, N L] @ [N L, Co].

M91 chose rows for strided convolutions and for 16-bit on cooperative
matrices, but kept columns for float32 at stride 1, where rows were slower
on the L40S. On the HD 530 and an AMD RDNA GPU they were not measured.

## Measurements

3 × 3 kernels at stride 1, square inputs, as many output channels as input
channels. Best of 5 × 5 calls, each route in its own process, alternated
over 3 rounds with the GPU held (build 0e7b1a0 with the switch, 31 Dec
2026). Milliseconds.

HD 530 (Mesa, Linux), batch 8:

| channels, size | columns | rows | forward |
|---|--:|--:|--:|
| 64, 56² | 49.1 | 25.7 | 16.9 |
| 128, 28² | 30.3 | 19.4 | 16.5 |
| 256, 14² | 23.2 | 20.4 | 21.1 |
| 512, 7² | 20.0 | 23.3 | 20.3 |
| 32, 112² | 133.2 | 85.6 | 18.9 |

AMD (Windows), batch 16:

| channels, size | columns | rows | forward |
|---|--:|--:|--:|
| 64, 56² | 12.5 | 13.3 | 8.6 |
| 128, 28² | 8.9 | 7.4 | 7.1 |
| 256, 14² | 7.8 | 7.3 | 7.7 |
| 512, 7² | 7.0 | 9.0 | 6.8 |
| 32, 112² | 21.5 | 29.4 | 13.2 |

bfloat16 follows float32 on both GPUs (on the HD 530 64 at 56²: 50.6
against 27.2 ms). The AMD results were within 5 % across three rounds,
except bfloat16's third, where everything (the forward too) swung up to
2.7 times; that round is left out.

## Change

`rows_at_stride1(C, L)` takes rows at stride 1:

- on Intel GPUs from 100 output positions (14 × 14 and larger);
- on AMD GPUs from 100 positions with at least 128 input channels;
- elsewhere never, as M91 set for the L40S (not re-measured).

`TORCH_VK_GW_ROWS_S1=0` or `1` forces it either way.

The AMD rule rests on two shapes, each faster by rows in the five paired
rounds that were not noise (three float32, two bfloat16): 128 at 28²
(8.9 against 7.0–7.6 ms, 15–21 %) and 256 at 14² (7.8–7.9 against
7.3–7.4 ms, 5–7 %). The thresholds leave out every shape where rows lost
(64 at 56², 512 at 7², 32 at 112²). The second shape's margin is small,
so a wrong call there costs about as little as the gain: the two routes
are within 7 % of each other. These were measured on a GPU whose timings
are noisy at the step level; they are to be re-timed once runs on it
resume.

The routes sum each element over N L in different orders, so where the
route changes the bits change. `test_conv_weight_grad_stride1_against_float64`
checks both routes (and the default) in float32 and bfloat16 against
float64: within 64 eps of the sum of |x| |g| behind each element, plus one
rounding for bfloat16.

## Training step

ResNet with batch norm, training step (forward, backward), 224², routes as
before against the new default (TORCH_VK_GW_ROWS_S1=0 against unset),
alternated over 2 rounds, best of 4 × 3 steps. HD 530, batch 8,
milliseconds (both rounds within 0.3 %):

| | before | now |
|---|--:|--:|
| ResNet-18, float32 | 1235 | 1101 |
| ResNet-18, bfloat16 | 1305 | 1170 |
| ResNet-50, float32 | 2727 | 2610 |
| ResNet-50, bfloat16 | 2953 | 2837 |

So 11 % off ResNet-18's step and 4 % off ResNet-50's, about 134 of the
~150 ms the weight gradients' measurements promised for ResNet-18.

On AMD the same comparison at batch 16 swung up to 1.7 times between
rounds (ResNet-18 bfloat16: 440 then 742 ms with the same route), so it
supports no conclusion; the per-shape measurements above, which were
within 5 % across rounds, are the AMD evidence. The change there is
small by construction: only ResNet's 128- and 256-channel layers switch,
each 0.5–1.5 ms faster.

## Still slow

The rows route brings 64 channels at 56² to 1.5 times its forward on the
HD 530, from 2.9. Inputs with fewer channels at large sizes (32 at 112²)
stay at about 20 GFLOP/s on the HD 530 (4.5 times their forward; 1.6 times on
AMD): the product [C K, N L] @ [N L, Co] then
has a long inner dimension and very few output tiles. A direct
weight-gradient kernel with the N L sum split into pieces would address
that; it would also read 16-bit x and g as they are, with float32 sums,
without the im2col copies the routes above make.
ResNet's layers don't need it, so it is left for now.

# A kernel for convolutions' rows (M90)

Issue #161. Unless a direct kernel takes it, `conv_forward` copies the
input's patches into rows and multiplies by the weight (M85). For 2-D
convolutions that copy was:

- `pad_spatial`, a padded copy of the whole input;
- a strided copy of a 6-dim view of that copy (copy8.slang). It computes
  each element's offsets with up to 6 integer divisions.

On the L40S, the copy for ResNet-18's 64-channel 56 × 56 layer at batch 32
took 0.46 ms in float32 and 0.32 ms in bfloat16. The product after it took
0.67 ms in float32 and only 0.21 ms in bfloat16 (M85's breakdown). The
bfloat16 copy moved half the bytes in nearly the same time, so it was bound
by the divisions, not by memory.

## Change

`shaders/im2col.slang` writes the rows directly from the unpadded input, by
element size (2, 4 or 8 bytes):

    out[r rs + n L + oh OW + ow] = x[n, c, oh sh - ph + kh dh, ow sw - pw + kw dw]

Here r = (c KH + kh) KW + kw. Positions outside x read as zero, so there is
no padded copy. Each workgroup takes one plane (r, n) and its threads run
along the plane's L outputs, so the writes are contiguous. Each thread steps
(oh, ow) by a fixed amount with one wrap check, without a division per
element (as M82's SliceWalk). Planes of up to 128 outputs (7 × 7) go
several to a workgroup, with L threads each. Without that, 7 × 7 layers
were 6–15 % slower than the old copy: one 256-thread workgroup per
49-element plane.

`im2col_rows` dispatches it for both of `conv_forward`'s layouts: the
per-sample rows for one sample (rs = L rounded up), and the positions
layout for a batch (rs = N L rounded up). The inputs it takes:

- strided ones (channels-last, slices with an offset);
- asymmetric and negative padding, dilation and stride.

It refuses 1-D and 3-D convolutions and offsets past 32 bits. The
copy8.slang path stays for those. Input gradients run through
`conv_forward`, so they speed up too. The weight gradient's columns use
another layout ([G, N L, Cg K]) and still take the old copy.

## Tests

`test_conv_rows_kernel`, against the CPU in float64, covers 5 cases in
float32, bfloat16, float16 and float64 (each element size):

- 'same' padding of an even kernel (asymmetric) with dilation;
- stride with dilation;
- a channels-last input;
- one sample;
- a sliced input with a storage offset.

The existing convolution tests also run through it. The full suite passes on
the L40S (2402 passed, 26 skipped).

## Measured

L40S, main against this branch, ResNet-18's 3 × 3 convolutions at batch 32
(ms):

| layer | f32 forward | f32 input gradient | bf16 forward | bf16 input gradient |
|---|--:|--:|--:|--:|
| 64 → 64, 56² | 1.25 → 1.19 | 1.27 → 1.20 | 0.60 → 0.45 | 0.62 → 0.46 |
| 64 → 128, 56², stride 2 | 0.43 → 0.36 | 0.63 → 0.55 | 0.26 → 0.13 | 0.35 → 0.24 |
| 128 → 128, 28² | 0.71 → 0.61 | 0.73 → 0.63 | 0.35 → 0.20 | 0.36 → 0.22 |
| 256 → 256, 14² | 0.57 → 0.53 | 0.59 → 0.56 | 0.28 → 0.25 | 0.30 → 0.27 |
| 512 → 512, 7² | 0.50 → 0.47 | 0.55 → 0.53 | 0.20 → 0.17 | 0.25 → 0.22 |

Training steps (forward and backward, 224 × 224, ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 44.64 → 42.52 | 23.25 → 19.98 | 24.72 → 21.61 |
| resnext50_32x4d b16 | 59.73 → 58.76 | 35.70 → 34.76 | 38.17 → 37.21 |
| mobilenet_v2 b32 | 39.47 → 38.96 | 28.35 → 27.65 | 31.89 → 31.15 |

ResNet-18 in 16 bits is 13–14 % faster. There the products are fast
(cooperative matrices), so the copy had been a large share of each
convolution. Other GPUs were not measured. On Intel, the direct kernel
(conv4s) takes most stride-1 convolutions before this route.

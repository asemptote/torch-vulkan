# M273: convolution products written in place

Issue #51, after M272. A convolution by im2col columns over a batch
multiplies the weight [Co, C K] by the columns [C K, N L], whose column
j = n L + l is sample n's output position l. The product comes out as
[Co, N L], and a transposing copy turned it into the output's [N, Co, L].
After M272, that copy was the largest piece of the route left that wasn't
the product itself. On the HD 530 it took 1.1 ms net at ResNet-18's 64
channels, 56 x 56, in the forward and again in the input gradient.

`gemmsg.slang` now has a mode, SEG (spec constant 5), in which C's columns
come in segments of `seg`: column j is stored at (j / seg) c_sseg +
(j % seg) c_sn. With seg = L and c_sseg = Co L, the product writes [N, Co,
L] in place. Only the stores move: the tile, the loads, the sums and the
launch are the product's own, so the bits are the same as the product and
its copy. The bias, fused into the product as beta times Cin, is read with
the same mapping (its column step is 0 anyway).

`gemmsg_segmented` (linalg.cpp) runs it only where `at::bmm` or
`at::baddbmm` would have run that product as one float32 gemmsg launch.
The float32 route is not split along k (the split's partial-sum pass
would need the mode too) and does not go through `gemm_vectors`,
cooperative matrices or pieces. Elsewhere it declines, and the product and
copy run as before. Intel's widened bfloat16 convolutions take the float32
route, so they gain too: their rounding cast then runs on the output's own
layout, and the 2-byte copy after it goes.

By default this is on for Intel only (`TORCH_VK_CONV_SEG=0` or `1` forces
it either way). AMD and the rest are untouched until measured there.

## Measurements

HD 530 (Mesa 26.0.8), main with M270 and M272, the same build with
`TORCH_VK_CONV_SEG=0` and `1` alternating, batch 8, 224 x 224, best of
5 x 3 steps:

| model | copy | in place | |
|---|---|---|---|
| ResNet-18, float32 | 739.6 / 739.4 ms | 722.3 / 722.2 ms | -2.3% |
| ResNet-18, bfloat16 | 755.0 ms | 737.9 / 738.6 ms | -2.3% |
| MobileNetV2, float32 | 327.0 / 325.8 ms | 327.3 / 327.0 ms | level |
| MobileNetV2, bfloat16 | 285.7 ms | 286.4 / 285.8 ms | level |

(One bfloat16 ResNet-18 round with the copy ran 874 ms: an outlier, as in
M272's notes, not counted.) MobileNetV2's 3 x 3 convolutions are depthwise
apart from the stem, so it has little of this route.

## Bits

With the mode on and off, the digests of forward (with and without bias)
and input gradient are identical, in float32 and bfloat16, on 9 shapes
(ResNet-18's four widths, a stride-2 stem, odd sizes, dilation 2) on the
HD 530, and on `test_conv_segmented_store`'s shapes on both the HD 530 and
llvmpipe (8 lanes). The same test counts launches: 42 with the copies, 30
without.

## Tests

On the HD 530, the convolution and matrix-product tests (`test_nn` and
`test_matmul`, `-k "conv or matmul or mm or gemm"`): 329 passed, 144
skipped. On llvmpipe with `TORCH_VK_CONV_SEG=1`: `test_nn -k conv` under
`TORCH_VK_VALIDATE=1` 226 passed, 139 skipped; the rows and conv2d tests
under `TORCH_VK_VALIDATE=gpu` (out-of-bounds checks) passed with no
out-of-bounds report (the one error is the layer's warning that core and
GPU-assisted validation are both on, as in M272).

## Not done

The weight gradient has the opposite copy: the output gradient [N, Co, L]
to [N L, Co], the B operand of rows [C K, N L] @ g^T. Reading g in place
would need the same segments along k, in the product's inner loop rather
than its stores: a division, or an incremental segment index, per block of
k in the B staging. I estimate it's worth about 9 ms of ResNet-18's step
(1.2%) on the HD 530, with the cost landing in the loop that is most of
the step. I left it.

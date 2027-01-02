# M267: 3 × 3 weight gradients from im2col rows on AMD

Part of #161. A split of ResNet-18's 3 × 3 stride-1 convolutions on the
Radeon 680M (batch 8) by launch found one outlier: the weight gradient at 64
channels, 56 × 56, took 5.5 ms against about 3.4 ms for the forward and the
input gradient of the same layer. It takes the columns route (AMD's rows rule
of M233 needs 128 channels), and its columns [N L, C K] were gathered from a
strided view of the padded input by the generic copy kernel: 2.7 ms for bytes
that `im2col.slang` writes in 1.3 ms (M272's kernel), next to a 2.1-2.5 ms
product.

Taking the rows route instead did not help: it builds the same values with
`im2col.slang`, but multiplies in the other order, rows [C K, N L] @ gᵀ,
which on this GPU ran at 4.0 ms against 2.1 for the columns' order at this
shape.

## Change

`conv_weight_grad` (`convolution.cpp`): where a 2-D weight gradient would
otherwise take the columns route, it now builds im2col rows [C K, N L] with
`im2col.slang` and computes gw [Co, C K] = g [Co, N L] @ rowsᵀ, the
columns' product with its B operand read transposed in place (gemmsg
already reads a transposed B). g is reordered to [Co, N L] as before.

- By default on AMD GPUs from 100 output positions (`rows_transposed`).
  `TORCH_VK_GW_ROWS_T=0` turns it off; `1` forces it everywhere, at any size
  (for tests).
- The product has the same shape and the same k = N L in the same order as
  the columns route's, so the result is the same bits. Against float64 the
  errors are therefore unchanged; measured on ResNet-18's four widths and two
  odd shapes, the digests matched in float32 and bfloat16.
- This reuses M272's column builder rather than adding a kernel. M247 (an
  implicit weight gradient reading x in place) and M271 (an implicit forward)
  found reading x in place slower on the HD 530; this change keeps the
  columns' write and makes it the fast one.

## Measurements

680M, quiet runs (no build running), M266's fast-memory probe at 59-65 GB/s
to 768 MB before and after. The weight gradient alone, batch 8, two rounds,
ms:

| shape | columns (before) | this route | rows route, forced |
|---|---|---|---|
| float32, 64 @ 56² | 5.58, 5.44 | 3.88, 3.85 | 5.47 |
| bfloat16, 64 @ 56² | 5.45, 5.44 | 3.26, 3.27 | 4.62 |
| float32, 32 @ 30² | 2.22, 2.60 | 1.29, 1.75 | |
| float32, 512 @ 7² | 3.41, 3.89 | 3.43, 3.21 | 5.33 |
| bfloat16, 512 @ 7² | 3.04, 3.33 | 3.13, 4.12 | 4.85 |

At 7 × 7 (49 positions) neither route is clearly ahead between runs, so the
default starts at 100 positions and 7 × 7 keeps the columns. At 128 and 256
channels the rows rule of M233 still applies first; forcing this route there
instead was no clear gain.

ResNet-18's training step (batch 8, 224²), three rounds, the two settings
alternated, ms:

| | `TORCH_VK_GW_ROWS_T=0` | default |
|---|---|---|
| float32 | 174.2, 174.3, 173.8 | 168.6, 168.5, 168.5 |
| bfloat16 | 149.3, 149.8, 149.2 | 141.3, 141.5, 141.3 |

3.2% faster in float32, 5.4% in bfloat16, in every round.

## Tests

`test_conv_weight_grad_rows_transposed` runs 3 × 3 weight gradients
(including dilation 2 and odd sizes) with the route forced off and on,
checks the errors against float64 (they match), and checks that a forced
trace shows `im2col` and no gather. With the route forced on
(`TORCH_VK_GW_ROWS_T=1`, rows rule off): `test_nn.py -k conv` on llvmpipe
under `TORCH_VK_VALIDATE=1` (231 passed, 139 skipped) and on the HD 530
(234 passed, 136 skipped). On the 680M with the defaults: `test_nn.py -k
conv`, 255 passed, 115 skipped.

## Left

The forward and input gradient's column builds are 5-24% of those launches
on the 680M, too little for an implicit product to pay (M271's finding holds
there too). The weight gradient's remaining copies of g (two moves, about
0.7 ms at 64 channels) would go with a product that reads g's [N, Co, L]
layout in place along k, as M273's "Not done" describes for Intel.

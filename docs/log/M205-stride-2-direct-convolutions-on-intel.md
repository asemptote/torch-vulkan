# M205: stride-2 direct convolutions on Intel

Issue #161. On Intel, `conv4s.slang` (M47) takes stride-1 convolutions
directly from the padded input. Stride-2 convolutions took im2col columns
and a product. On the HD 530, ResNeXt-50's stride-2 grouped layer (256
channels at 56², 32 groups of 8, batch 8) took 26.9 ms, of which the
batched product [32, 8, 72] @ [32, 72, 6272] was 19.3 ms: 8 rows a group
leave most of the product's tiles empty. The stride-1 layer with the same
output (256 channels at 28²) takes 7.0 ms by `conv4s`.

## Change

`conv4s.slang` gains a stride-2 variant, a label `s2` on its axis D
(dilation 1, so no kernel is renamed). Its virtual columns are the
output's, v = oh Wv + ow, with Wv = Wo rounded up to a multiple of 4.
Each lane's 4 columns lie in one output row and read the input from row
2 oh, column 2 ow. The 4 columns' taps 0 … 3 are values 0 … 9 of 3
4-value pieces, against 2 pieces at stride 1: tap t of column j is value
2 j + t. The next group of taps starts a piece further on, as at stride
1. Tiles of 4 columns a lane only (`r8n1`, `r4n1`): Mali's `r4n2` has no
s2 variant.

Each output sums the same products in the same order as at stride 1, so
the result is bit for bit the stride-1 kernel's at the even positions. In
float32, that differs from the im2col product's bits, which sum in
another order.

`conv_direct` takes 2-D stride-2 convolutions where `conv4s_stride2` says.
`TORCH_VK_CONV4S_S2=0` turns it off, `=1` on wherever `conv4s` runs with
those tiles. By default it runs on Intel where it was measured faster:

- Grouped, with the 4-row tile `r4n1`, now compiled for float32 too (s2
  only). In float32, 4 rows were 7–12% faster than 8 there (e.g. 14.69
  against 15.76 ms for the layer above).
  - At least 8 outputs a group in float32. With 4 a group, 8 rows were
    13% slower than the columns and 4 rows the same.
  - At least 4 outputs a group in float16 and bfloat16, where 4 a group
    was 9–10% faster.
- Ungrouped, with up to 32 input channels (a network's stem and early
  layers) and at least the tile's rows a subgroup of outputs, with
  `conv4s_tile`'s tile. 64 → 128 channels at 56² was 12–16% slower than
  the product, so that layer keeps the columns.

`conv4s`'s other rules still apply. At batch 8, layers with 7² or 14²
outputs have fewer than 2048 output positions and keep the columns.

CI's lavapipe and the AMD test GPU don't run the new kernel: `conv4s`
needs 16-lane subgroups. The HD 530 is the only GPU that covers it.

## Results

HD 530, forward, ms, batch 8 unless stated. Old is the im2col columns and
a product (`TORCH_VK_CONV4S_S2=0`); new is the default. Three rounds were
timed under the lab's exclusive lock, with load averages of 0.46 to 0.91
recorded between rounds; they agree within 0.1 ms (the lowest shown).

| layer | dtype | old | new |
|---|---|--:|--:|
| 256 ch at 56², 32 groups of 8 | float32 | 26.93 | 14.68 |
| the same, batch 32 | float32 | 107.49 | 58.27 |
| 64 ch at 56², 8 groups of 8 | float32 | 6.89 | 3.79 |
| 128 ch at 112², 32 groups of 4 | float32 | 26.87 | 26.88 (columns) |
| stem 3 → 64, 7 × 7 at 224² | float32 | 27.78 | 13.61 |
| stem 3 → 32, 3 × 3 at 224² | float32 | 8.28 | 4.39 |
| 16 → 32, 3 × 3 at 112² | float32 | 6.20 | 5.05 |
| 32 → 64, 5 × 5 at 112² | float32 | 30.42 | 25.85 |
| 64 → 128, 3 × 3 at 56² | float32 | 10.55 | 10.56 (columns) |
| 256 ch at 56², 32 groups of 8 | bfloat16 | 30.09 | 13.56 |
| the same, batch 32 | bfloat16 | 118.48 | 54.39 |
| 64 ch at 56², 8 groups of 8 | bfloat16 | 7.74 | 3.46 |
| 128 ch at 112², 32 groups of 4 | bfloat16 | 28.99 | 26.37 |
| 64 ch at 112², 16 groups of 4 | bfloat16 | 14.54 | 13.15 |
| stem 3 → 64, 7 × 7 at 224² | bfloat16 | 31.07 | 16.38 |
| stem 3 → 32, 3 × 3 at 224² | bfloat16 | 10.21 | 4.56 |
| 16 → 32, 3 × 3 at 112² | bfloat16 | 7.25 | 5.16 |
| 32 → 64, 5 × 5 at 112² | bfloat16 | 32.50 | 30.29 |

The grouped layer is now 2.1 (float32) and 1.9 (bfloat16) times its
stride-1 counterpart's time, against 3.8 and 5.5 before. Its input is 4
times the size, it reads 3 pieces a row instead of 2, and the input's
padded copy is 4 times as large.

Training steps barely change, because the stride-2 layers are a small
part of them at these sizes. Two runs each, measured before grouped
float32 moved to the 4-row tile, which changes only grouped float32 layers
(by 7–12%):

| model | dtype | old | new |
|---|---|--:|--:|
| ResNeXt-50 at 112², batch 4 | float32 | 561.3–562.1 | 560.1–560.7 |
| ResNeXt-50 at 112², batch 4 | bfloat16 | 631.8–631.9 | 630.7–631.1 |
| MobileNetV2 at 224², batch 8 | float32 | 731.1–731.3 | 727.3–727.5 |
| MobileNetV2 at 224², batch 8 | bfloat16 | 843.5–844.2 | 837.3–837.6 |

Compiling:
- slangc peaks at 217 MB for an s2 variant.
- On the HD 530, the float32 grouped variant (`r4n1`) compiles SIMD16:
  582 instructions, no spills.
- The bfloat16 one spills 14:51 (spills:fills). For comparison, the
  existing float32 `r8n1` stride-1 kernel spills 14:60, and its s2 variant
  34:95. The s2 `r8n1` variant runs only ungrouped.

## Tests

`test_direct_conv_stride2` runs with `TORCH_VK_CONV=direct` and
`TORCH_VK_CONV4S_S2=1` in a subprocess. It covers:

- grouped and ungrouped layers;
- 3 × 3, 5 × 5, 7 × 7 and 3 × 5 kernels;
- odd sizes, with and without padding and a bias;
- float32, float16 and bfloat16.

Each result is checked against the CPU in float64, and bit for bit
against the stride-1 kernel's outputs at the even positions. The test
skips where `conv4s` doesn't run (CI's lavapipe, AMD) and on Mali.
`skipped_variants` checks which s2 variants are compiled.

A wider check against float64 covered 8 shapes, among them 256 and 512
channels in 32 groups, the 7 × 7 stem and 3 × 5. Every result had the
stride-1 kernel's bits, and the worst error was 2.4 ulps of float32 of
the magnitude.

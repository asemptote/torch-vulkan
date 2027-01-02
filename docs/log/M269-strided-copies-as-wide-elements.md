# M269: strided copies and fills as wide elements (parked)

Step 0 for #161's next convolution cost, and what came of it. Parked:
the change below gives the same bytes and passes its tests, but saved
under the 5% of a training step that the item needed (2% of ResNet-18's
bfloat16 step on the Radeon 680M, under 0.5% elsewhere). It is kept on
the branch `move-wide`.

## Where ResNet-18's step goes

Batch 8, 224², one training step, by `TORCH_VK_TRACE=1` launch timings
and a replay of the step's ops:

- **HD 530** (708 ms in bfloat16 and float32): the 3 × 3 stride-1
  convolutions' forward, input gradient and weight gradient are each about
  a quarter of the step. Each is an im2col column build at copy speed
  (5.0 ms at 64 channels, 56²) and a `gemmsg` product (10.8 ms), about
  140 GF/s. bfloat16's 3 × 3 convolutions are widened to float32 there
  (M239); running them 16-bit on `gemmsg` (`TORCH_VK_CONV16=gemmsg`) was
  still 2% slower (723 against 708 ms), as M239 found. M271 tried the
  implicit forward, without the columns, and lost.
- **Radeon 680M** (149 ms in bfloat16): the same three are 30, 26 and 24%
  of the step. Around each product are one or two copies: the product's
  `[Co, N L]` result permuted to `[N, Co, L]` (M273's segmented store does
  that in place, in float32 only and by default on Intel only), and
  flips or transposes of the weight and gradient.

Those copies (`move.slang`, `copy8.slang`) move one element per thread
and access, whatever its size: a bfloat16 permute moved 2 bytes per
access, a float32 one 4. Moving the same bytes as 8-byte words took a
quarter of the time on the HD 530 and less than half on the 680M
(`[Co, N, L] → [N, Co, L]`, batch 8, best of 4 × 10, ms):

| Co, L | HD 530 bf16 | as int64 | 680M bf16 | as int64 |
|---|---|---|---|---|
| 64, 3136 | | | 0.387 | 0.125 |
| 128, 784 | | | 0.158 | 0.074 |
| 256, 196 | 0.344 | 0.100 | 0.103 | 0.055 |
| 64, 12544 | 4.71 | 1.28 | 1.90 | 1.39 |
| a step's 3 × 3 forwards and input gradients | 25.4 | 6.6 | 8.0 | 3.5 |

(Two HD 530 rows weren't kept.) On the 680M that is at most 4.5 ms of a
141 ms bfloat16 step: the permutes alone could not reach 5%.

## The change

`launch.cpp`'s `widen_copy_dims`: a copy (`MOVE_COPY`) or fill
(`MOVE_FILL`) of 1-, 2- or 4-byte elements whose innermost dim (after
merging) is contiguous in every operand runs as 4-, 8- or 16-byte
elements, the widest that the run's length, the operands' addresses and
every outer stride allow. The strides and sizes are divided by the
elements per word; a fill's value is repeated across the word. It applies
to `launch()`'s strided copies and fills (`move_b1`, `b2`, `b4` to
`move_b4`, `b8`, `b16`) and to `copy8.slang`'s 5- to 8-dim copies. The
contiguous case was already widened on Intel (`move_wide`, M243); this
covers the rest, on every GPU. The same bytes land either way.
`TORCH_VK_MOVE_WIDE=0` turns it off.

## Results

HD 530 (the permute in ResNet-18's shapes, summed over a step's 3 × 3
forwards and input gradients): bfloat16 25.4 → 7.9 ms. ResNet-18 training
steps barely move there (the float32 permute is already gone, M273, and
bfloat16's 3 × 3 convolutions are widened): bfloat16 708.5 → 705.5 ms,
float32 706.4 → 705.1 ms (two rounds each).

680M (Windows, quiet runs, ResNet-18 batch 8 and MobileNetV2, training
step, ms; each run a separate process, alternating):

| | `MOVE_WIDE=0` | default |
|---|---|---|
| ResNet-18 bfloat16, round 1 | 141.3 | 138.3 |
| ResNet-18 bfloat16, round 2 | 141.0 | 138.8 |
| ResNet-18 float32, round 1 | 168.9 | 170.2 |
| ResNet-18 float32, round 2 | 168.1 | 167.3 |
| MobileNetV2 bfloat16 | 69.8 | 69.5 |

bfloat16 ResNet-18 is 1.6-2.1% faster; float32 and MobileNetV2 don't
move beyond the noise. A bfloat16 permute timed alone on the 680M runs
about as long as float32's of the same shape (0.39 against 0.41 ms at 64
channels, 56²), so the 2-byte accesses cost less there than on the HD 530;
one timing run of the permutes with the change on was taken while the GPU
was slow throughout (the unchanged 49-column case 5 times as long) and is
not used.

## What would reach 5%

On the 680M the copies left around each convolution product are a few
percent of the step; what remains is the products themselves (`gemmsg`,
about 530-680 GF/s in bfloat16) and, at 7² and 14², their split along k.
On the HD 530 the column build runs at copy speed and the product at about
140 GF/s; neither has an easy same-bits lever left (M271, M239).

## Tests

`test_elementwise.py::test_strided_copies_move_wide_elements` copies and
fills permuted, sliced and offset views (inner runs of 1 to 3136 elements,
odd starts, odd and even outer strides, 5 to 7 dims) of bool, 8-, 16- and
32-bit dtypes, with and without the switch, against the CPU's bytes, and
checks that a bfloat16 convolution output's permute is one `move_b16`.
llvmpipe with validation (`test_elementwise`, `test_indexing`, `test_core`,
`test_addressing`: 525 passed), the HD 530 (the same and `test_nn`: 1076
passed) and the 680M.

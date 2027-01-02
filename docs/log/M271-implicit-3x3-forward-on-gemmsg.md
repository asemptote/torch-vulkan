# M271: an implicit 3 x 3 forward on gemmsg (not adopted)

On the HD 530, with gemmsg's shared memory per lane count (M249), a
ResNet-18 3 x 3 stride-1 convolution by im2col columns and a product takes
14.0-16.6 ms (batch 8, float32), against 10.3-12.0 ms for its bare product
[Co, 9 C] @ [9 C, N L]. The columns, written once and read by the product,
are most of the difference. M247 tried reading x in place for the weight
gradient, each lane gathering its own shifted, bounds-checked values, and
lost 12-50%. Its note left one idea: stage x's patch in shared memory with
aligned loads, and let every kernel tap read it there. This note tries that
idea for the forward.

## The prototype

`convsg.slang` (branch `conv-implicit-sg`, not merged), behind
`TORCH_VK_CONV=implicit`: gemmsg's loop and 32 x 64 tile at 16 lanes, rows
= output channels, columns = 64 consecutive output positions n L + oh Wo +
ow (across rows and images).

- k runs over (cg, kh, kw, ci): 16 input channels at a time, the weight laid
  out as [Co, C / 16, 3, 3, 16].
- For each channel group and kernel row kh, the workgroup stages in shared
  memory the 16 channels' input rows its 64 positions need: one row per
  output row they span (up to 3 at Wo = 56, 10 at Wo = 7), Wo + 2 wide,
  zeros for the padding. That is at most 11 KiB, at Wo = 56.
- Three of gemmsg's k-blocks (kw = 0, 1, 2) then read the patch: block
  (cg, kh, kw)'s value for channel ci and position (q, ow) is the patch's
  [q][ci][ow + kw]. Each value of x is loaded 3 times, once per kh, rather
  than 9.

The results were correct: against float64, the worst error relative to
the sum of |x||w| was 2.45e-7 (im2col 3.0e-7) in float32 and 1.35e-3 (the
same) in bfloat16. The sums run in another order than im2col's (c, kh, kw),
so the bits differ.

## Results

HD 530 (Mesa 26.0.8), batch 8, ResNet-18's 3 x 3 stride-1 forwards,
float32, best of 5, 1-minute load 1.0-1.8 (ms):

| version | 64, 56^2 | 128, 28^2 | 256, 14^2 | 512, 7^2 |
|---|---|---|---|---|
| im2col + gemmsg (M270's route) | 16.6 | 14.0 | 14.9 | 14.2 |
| the direct kernel (`conv4s`) | 17.1 | 16.8 | (im2col) | (im2col) |
| 1: kw and staging unrolled (79:212 spills) | 47.5 | 46.4 | 50.9 | 67.5 |
| 2: kw and staging as loops (no spills) | 28.8 | 28.1 | 33.0 | 47.3 |
| 3: staging's 24 loads issued together (141:383 spills) | 72.9 | 64.3 | 59.8 | 80.2 |
| 4: 8 at a time, index by shifts (8:32 spills) | 37.0 | 32.4 | 31.1 | 42.3 |

bfloat16 was within 5% of float32 throughout.

Version 4 with pieces removed:

| version 4 | 64, 56^2 | 128, 28^2 | 256, 14^2 | 512, 7^2 |
|---|---|---|---|---|
| whole | 37.0 | 32.4 | 31.1 | 42.3 |
| no loads of x (zeros staged) | 25.4 | 24.2 | 24.8 | 32.2 |
| no multiply-adds (staging only) | 15.2 | 10.7 | 8.8 | 15.8 |
| no loads, inner loop at gemmsg's addresses | 17.4 | 16.1 | 16.5 | 21.8 |

The last row is this design's ceiling: no global traffic for x, and the
inner loop reading shared memory at constant, conflict-free offsets, as
gemmsg does. It is already slower than the whole im2col route.

- The staging costs more than it saves. Its stores, index arithmetic and
  two barriers per three k-blocks take the ceiling from gemmsg's 10.3 ms to
  16 ms.
- The patch's addresses cost 7-10 ms more. They depend on where each lane's
  position wraps to the next output row, they are computed per lane, and
  some lanes meet bank conflicts.
- The loads of x are not hidden: 8-10 ms more. The HD 530 has only 8
  threads per EU to cover a stage's latency, and its `scheduled with mode
  none` compile doesn't overlap the loads with the multiply-adds.

## Decision

im2col columns and gemmsg's product stay. On the HD 530, neither way of
reading x in place (M247's per-lane gather, this patch in shared memory)
beats writing the columns once and reading them as a product does. Beating
it by 10% would take another design again: float4 staging into a patch of
fixed, aligned width, double-buffered against the multiply-adds, with
constant offsets in the inner loop. That would fit only some output widths,
and after these results it's unlikely to be worth the days. The columns
themselves are measured next (M272).

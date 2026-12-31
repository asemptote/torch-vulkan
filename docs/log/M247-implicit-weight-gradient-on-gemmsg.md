# M247: an implicit weight gradient on gemmsg (not adopted)

On Intel's HD 530 a float32 3 x 3 weight gradient at stride 1 takes the
rows route (`conv_weight_grad`, M91, M233): im2col rows [C K, N L], a
transposing copy of g to [N L, Co], then gemmsg's product
gw^T = rows @ g^T, split along k = N L. In a ResNet-18 training step
(batch 8, float32, 957 ms) the 3 x 3 stride-1 weight gradients took
about 250 ms. The rows and the copy are memory traffic the product
doesn't need if it reads x and g where they lie. That was the idea
here.

## The prototype

`gemmsgw.slang` (branch `gw-implicit-sg`, not merged) is gemmsg's loop
in the rows route's orientation:

- A, the rows: each lane gathers its value from x as it loads it. Row
  (c, kh, kw) and k = (n, oh, ow) give x[n, c, oh sh - ph + kh dh,
  ow sw - pw + kw dw], zero outside x. Consecutive lanes take consecutive
  k, so at stride 1 they read consecutive ow along a row of x.
- B, g^T: read from g in place, B[k, co] = g[n, co, l], staged k-first as
  gemmsg's KM.
- The same 32 x 64 tile (M245), broadcasts and order of multiply-adds,
  and split k as gemmsg's, added up by `splitk.slang`; the result is
  stored transposed as gw [Co, C K].

So its results are the rows route's bits: on all eight shapes below the
errors against float64 matched to three digits.

## Results

HD 530 (Mesa 26.0.8), float32, batch 8, 3 x 3, the weight gradient
alone, two alternating rounds that agreed within 1 % (ms):

| shape | rows route | prototype |
|---|---|---|
| 64 -> 64, 56^2, stride 1 | 18.9 | 22.8 |
| 64 -> 128, 56^2, stride 2 | 8.67 | 11.5 |
| 128 -> 128, 28^2, stride 1 | 16.4 | 22.8 |
| 128 -> 256, 28^2, stride 2 | 8.62 | 11.7 |
| 256 -> 256, 14^2, stride 1 | 17.0 | 23.2 |
| 256 -> 512, 14^2, stride 2 | 9.8 | 12.6 |
| 512 -> 512, 7^2, stride 1 | 16.8 | 25.2 |
| 32 -> 32, 112^2, stride 1 | 38.8 | 43.6 |

The prototype is 12-50 % slower on every shape.

- At 64 channels and 56^2 the rows route's bare product
  ([576, 25088] @ [25088, 64]) takes 13.2 ms and g's transpose 1.35 ms,
  so the rows and the split-k sum are about 4.5 ms of its 19. That is
  the most an implicit product could save there, about 30 %. The
  prototype's gather costs about 9.6 ms over the product: twice that.
- Not the integer divisions: a second version that advances (n, oh, ow)
  by S per block, with no division in the loop, ran the same (22.8 ms).
- Not registers: Mesa (`INTEL_DEBUG=cs`) compiles the prototype in
  SIMD16 with no spills (1236 instructions, 105 sends), as it does
  gemmsg (1881 instructions for its two staging layouts, 191 sends).
- Likely, though not measured: a lane's load is offset by the padding,
  so a subgroup's 16 values span two 64-byte lines rather than one, and
  each of a lane's four rows is a separate shifted load with its own
  bounds check. The rows route's loads are aligned and unchecked.

## Decision

The rows route stays. What could still beat it is staging x's patch
through shared memory: one aligned load of the input rows a block needs,
from which all nine kernel offsets of a channel are read. That's a
larger rewrite with a ceiling of about 30 % of these products (roughly
50-75 ms of a ResNet-18 step on the HD 530), so it is left for later.

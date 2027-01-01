# M263: stride-2 3 × 3 input gradients on Intel, a profile (no change)

Part of #161. On the HD 530, the input gradients of ResNet's stride-2 3 × 3
convolutions, run by M234's exact phases, take 11.4–25 ms each in float32
(batch 8) at 69–96 GFLOP/s. The forward convolutions beside them run at
103–110 GFLOP/s. ResNet-18 has three of them (36.9 ms, 4.1% of its 897.5 ms
float32 training step) and ResNet-50 three more (64.4 ms, 3.0% of 2135.8
ms). Even at the forwards' speed they would save about 1.2% of ResNet-18's
step. This note profiles them to see whether a cheaper route gets most of
that. It does not: the largest gain found is about 0.4%, so nothing
changes.

## Where the time goes

Each gradient runs as four stride-1 convolutions, one per phase, with 2 × 2,
2 × 1, 1 × 2 and 1 × 1 taps. Each phase is an im2col copy and a `gemmsg`
product (the 1 × 1 phase a product alone), written into a strided slice of
the output. Before each phase the route transposes, slices and flips the
weight. Each phase timed alone (float32, batch 8, input pre-padded, ms):

| gradient | 2 × 2 | 2 × 1 | 1 × 2 | 1 × 1 | copies (all four) | whole, as routed |
|---|--:|--:|--:|--:|--:|--:|
| 64 ← 128 @ 56 | 4.97 (83 GF/s) | 2.86 (72) | 2.87 (72) | 3.19 (32) | 3.74 | 11.38 (81) |
| 128 ← 256 @ 28 | 5.03 (82) | 2.89 (71) | 2.90 (71) | 3.17 (32) | 2.23 | 12.12 (76) |
| 256 ← 512 @ 14 | 4.46 (92) | 2.61 (79) | 7.44 (28) | 4.61 (22) | 1.48 | 13.37 (69) |
| 128 ← 128 @ 56 | 8.10 (102) | 4.58 (90) | 4.58 (90) | 5.74 (36) | 6.68 | 19.34 (96) |
| 256 ← 256 @ 28 | 7.88 (104) | 4.40 (93) | 4.38 (94) | 6.71 (31) | 3.82 | 20.10 (92) |
| 512 ← 512 @ 14 | 7.72 (107) | 4.27 (96) | 4.25 (97) | 2.80 (74) | 2.33 | 24.94 (74) |

(Timed alone, the phases sum to more than the routed whole: each alone
starts from a cold cache. The shares are the point.)

- **The 1 × 1 phase** runs at 22–36 GFLOP/s on five of the six shapes. It
  is a plain product with few rows (m = Ci = 64–256, k = Co). Alone it
  does only an ninth of the work but takes a quarter or more of the time.
  With the other three phases at the forward's 105 GFLOP/s, the first
  gradient would still run at only 84 GFLOP/s. So no route for the 2-tap
  phases alone reaches 90 GFLOP/s, including the one planned here: the
  direct kernel `conv4s` taking 2 inner taps. It was not built.
- **Merging the 1 × 1 phase** into its column's 2 × 1 phase (one product
  with 2 Ci outputs, the 1 × 1 weight padded with a zero tap) was 1–12%
  slower than four phases, emulated from Python, on every shape.
- **The weight's preparation** is the one clear loss. The route transposes
  the weight, then slices, flips and copies each phase's taps: about 9
  launches. These take 0.56, 1.54 and 2.02 ms on ResNet-18's three weights
  and 0.35, 1.08 and 4.82 ms on ResNet-50's. A single pass at copy speed
  would take about 0.03–0.8 ms. An `index_select` of the taps and a
  transposing copy, tried as a replacement, was slower than the route.

## Left

A kernel that writes all four phases' weights in one pass would save about
3.6 ms of ResNet-18's float32 step (0.4%) and 5 ms of ResNet-50's (0.25%).
The same holds in 16-bit, whose gradients are widened to float32 on Intel,
and on AMD, where M262 turns the exact phases on. The 1 × 1 phase's product
is the larger gap. It is a general weakness of `gemmsg` at m ≤ 256 with
short k on this GPU, not of this route, and belongs with #51.

The scripts were run on the HD 530 at main 1581106 (after M245).

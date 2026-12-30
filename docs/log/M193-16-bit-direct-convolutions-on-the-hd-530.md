# M193: 16-bit direct convolutions on the HD 530

Issues #161 and #75, and M190's open question: why are `conv4s_bf16` and
`gemmsg_bf16` slower than their float32 instances on Intel's HD 530
(Mesa 26.0.8, SIMD16)? Their 16-bit operands halve the bytes read, and
they compute in float32 as the float32 kernels do.

Per-dtype times on main (ms; batch 8, 3 × 3, stride 1, padding 1; float16
is 16-bit storage with float32 sums, widened by the GPU's conversion,
M173):

| op | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| mm 512 × 512 × 512 | 2.54 | 2.80 | 3.32 |
| mm 64 × 6272 × 576 (b transposed) | 5.96 | 6.49 | 7.13 |
| mm 256 × 2304 × 392 | 5.39 | 5.95 | 6.72 |
| conv 64 → 64, 28 × 28 (`conv4s`) | 4.77 | 7.08 | 6.98 |
| conv, stem 3 → 64, 56 × 56 (`conv4s`) | 1.43 | 1.85 | 1.99 |
| conv 128 → 128, 14 × 14 (im2col) | 6.75 | 7.07 | 7.12 |

So the 16-bit products are 8–12% (bfloat16) and 20–30% (float16) slower,
and `conv4s` up to 48%. The last row isn't `conv4s` (fewer than 2048
output positions): there the 16-bit route widens its inputs and runs
`gemmsg_f32` (M190 keeps that route on Intel), and the copies cost 4–5%.

## conv4s

The 16-bit instances keep the input's 4-value pieces as loaded and widen
each window per tap (M47: widening each piece as loaded was 2× slower).
The SPIR-V is what the source says: 16-bit loads through
PhysicalStorageBuffer pointers, then a convert, shift and bitcast. The
Intel compiler's output (`INTEL_DEBUG=cs`) for the 8 × 1 tile:

| instance | instructions | spills : fills |
|---|--:|--:|
| `conv4s_f32_d1_r8n1` | 1269 | 14 : 60 |
| `conv4s_bf16_d1_r8n1` | 2088 | 49 : 141 |
| `conv4s_f16_d1_r8n1` | 3723 | 51 : 147 |

The innermost loop (one group of 4 taps) is 156 instructions for float32,
128 multiply-adds and no spills. For bfloat16 it is 301: the same 128
multiply-adds, 64 moves, 61 ANDs and 8 shifts to widen the windows, and
14 accumulators spilled and refilled on every pass. The widening isn't the
cost so much as the registers it takes: with 8 rows of 4 float4
accumulators per lane, the widened windows push accumulators out to
scratch.

Tried, for bfloat16:

- **The pieces packed in 32-bit words**, each value widened from its word
  by one shift or mask: 2096 instructions, 50 : 145. No better: the
  compiler moved and masked each value as before.
- **Widened as loaded** (float4 pieces, as float32 keeps them): 2484
  instructions, 72 : 200; 64 → 64 at 28 × 28 went from 6.92 to 12.35 ms.
  As M47 found, NW float4 pieces beside 8 rows of accumulators don't fit.
- **Smaller tiles.** The tiles sum each output in the same order (channel,
  outer tap, groups of 4 inner taps), so the bits don't depend on the
  tile; only register use does. 4 rows × 1 column group (`r4n1`) halves
  the accumulators: 690 instructions and no spills for bfloat16, 1485 and
  none for float16. Float32's own 4 × 1 is 563 instructions, but slower
  than its 8 × 1 (it reuses each piece across half the rows).

## Change

`conv4s_tile(t, half_math)`: on Intel, float16 and bfloat16 storage take a
new 4 × 1 tile (`conv4s_*_r4n1`, compiled for f16 and bf16 only). Float32,
float16 arithmetic (`f16h`, 8 × 2) and Mali (4 × 2) are unchanged.
`TORCH_VK_CONV4S_TILE=r8n1`, `r4n2` or `r4n1` (16-bit storage only) picks
a tile, for comparisons.

## Results

HD 530, ms, best of 6 after a warm-up; each tile in its own process; the
outputs of every tile compared bit for bit (identical):

| convolution (batch, channels, size, outputs, taps) | float32 (8 × 1) | bfloat16 8 × 1 | bfloat16 4 × 1 | float16 8 × 1 | float16 4 × 1 |
|---|--:|--:|--:|--:|--:|
| 8, 64, 56², 64, 3 × 3 | 17.03 | 24.90 | 20.11 | 24.01 | 19.28 |
| 8, 64, 28², 64, 3 × 3 | 4.86 | 7.03 | 5.54 | 6.79 | 5.31 |
| 4, 128, 28², 128, 3 × 3 | 8.84 | 13.20 | 10.23 | 12.64 | 9.73 |
| 8, 3, 56², 64, 3 × 3 | 1.60 | 2.01 | 1.65 | 2.21 | 1.78 |
| 8, 32, 56², 48, 5 × 5 | 15.59 | 24.94 | 19.69 | 24.32 | 18.58 |
| 8, 16, 64², 16, 3 × 3 | 2.32 | 2.96 | 2.48 | 2.95 | 2.45 |
| 2, 64, 64², 64, 3 × 3 | 5.74 | 8.37 | 6.63 | 8.09 | 6.37 |
| 8, 96, 28², 96, 3 × 3 | 9.75 | 14.62 | 11.52 | 14.02 | 10.99 |
| 4, 64, 32², 32, 7 × 7 | 5.82 | 10.06 | 7.41 | 9.79 | 6.96 |
| 8, 64, 1024, 64, 3 (1-D) | 3.01 | 3.88 | 2.91 | 3.80 | 2.86 |
| 8, 64, 1024, 64, 7 (1-D) | 3.99 | 5.58 | 4.17 | 5.46 | 4.02 |
| 2, 16, 16 × 32², 16, 3³ (3-D) | 4.93 | 7.03 | 5.78 | 6.80 | 5.57 |

The 4 × 1 tile takes 16–29% less time for both 16-bit types on every shape,
and the 1-D ones are now within 5% of float32. The 2-D ones are still 3–27%
behind float32's 8 × 1.

A ResNet-18-like network (3 × 3 stem at 32 × 32, batch 16, the 8 basic
blocks, ms, two runs each):

| | forward | training step |
|---|--:|--:|
| float32 | 200–205 | 772–773 |
| bfloat16, 8 × 1 | 254–255 | 847–851 |
| bfloat16, 4 × 1 | 226–227 | 826–827 |
| float16, 8 × 1 | 257–258 | 865 |
| float16, 4 × 1 | 228–230 | 834–846 |

Its per-op profile (bfloat16 against float32) puts the remaining gap in
`convolution` (+20 ms) and `convolution_backward` (+36 ms): the 64 → 64
layers at 32 × 32 on `conv4s`, and the 4 × 4 and 8 × 8 layers, which take
im2col and a widened `gemmsg_f32` here.

Not taken: the 4 × 1 tile with bfloat16 pieces widened as loaded was 3%
faster over the 12 shapes for bfloat16 (2–9% on most 2-D ones, 6% slower
on the stem and 1-D with 3 taps) and slower for float16; not worth a
fourth set of instances.

## gemmsg

Not changed here (`gemmsg.slang`'s 16-bit instances are shared with the
16-bit products, M128, M171, and float16's conversions with M173 and M174).
What the HD 530's compiler makes of them:

| instance | instructions | spills : fills |
|---|--:|--:|
| `gemmsg_f32` | 4361 | 98 : 165 |
| `gemmsg_bf16` | 4845 | 98 : 165 |
| `gemmsg_f16` | 8896 | 97 : 307 |
| `gemmsg_f16`, with M174 | 5053 | 98 : 165 |

- **bfloat16.** The main loop is the same length as float32's (1510 lines
  of ISA against 1492; the loop staging B, 51 against 49), with the same
  spills. The extra instructions are the epilogue's rounding (a select per
  output for NaN). The loads are 16-bit scattered reads where float32's
  are untyped reads; loading each value's 32-bit word instead (an untyped
  read and a shift or mask) made no difference (512³: 2.87 ms against
  2.81). So the 8–12% isn't instruction count, spills or the load message;
  where it comes from is still open.
- **float16.** The main loop is 7% longer (the GPU's conversion plus M173's
  NaN select), and the epilogue narrows each of a thread's 64 outputs in
  software (a loop of about 110 instructions each, in `to_half`), which for
  512³ is roughly a tenth of the thread's work. With `TORCH_VK_DISABLE=f16hw`
  (widening in software) the products were 4–6% slower again.

  M174 (narrowing by the GPU's conversion where it rounds to nearest even,
  which applies on the HD 530) removed the software loops: 5053 instructions and
  float32's spills. The products, ms, best of two runs:

  | product | float32 | float16 before M174 | float16 with M174 |
  |---|--:|--:|--:|
  | 512 × 512 × 512 | 2.56 | 3.32 | 2.98 |
  | 512 × 512 × 512 (b transposed) | 2.97 | 3.67 | 3.45 |
  | 64 × 6272 × 576 (b transposed) | 6.05 | 7.13 | 6.86 |
  | 576 × 6272 × 64 | 5.06 | 6.43 | 6.04 |
  | 64 × 576 × 6272 | 4.50 | 5.66 | 5.18 |
  | 128 × 1152 × 1568 | 4.69 | 5.83 | 5.43 |
  | 256 × 2304 × 392 | 5.36 | 6.70 | 6.36 |

  So float16 takes 4–10% less time than before and is now 13–20% slower
  than float32, against bfloat16's 7–12% (unchanged by M174). The rest of
  float16's gap is presumably the main loop's conversions (M173's NaN
  select per widened value), not measured further.

## M190's question

With the 4 × 1 tile, M190's Intel comparison (bfloat16, 3 × 3, batch 8,
ms, two runs each):

| convolution | route | forward | input gradient | weight gradient |
|---|---|--:|--:|--:|
| 64 → 64, 28 × 28 | widened | 5.45 | 5.67 | 12.57 |
| | 16-bit | 5.41–5.45 | 5.50–5.52 | 13.06–13.08 |
| 128 → 128, 14 × 14 | widened | 6.98 | 7.34 | 7.92–7.93 |
| | 16-bit | 7.23–7.24 | 7.45–7.46 | 8.13 |
| 256 → 256, 7 × 7 | widened | 6.61–6.63 | 7.54–7.55 | 6.58–6.59 |
| | 16-bit | 6.96–6.97 | 7.72–7.73 | 6.47 |

The input gradient (`conv4s`) is no longer what loses; the 16-bit route
is now within 5% either way, still slower more often than not
(`gemmsg_bf16`'s 8–12%). So `conv16_gemmsg` stays AMD-only.

## Tests

`test_direct_conv_tiles_same_bits` runs four convolutions (2-D, dilated
2-D, 1-D with 7 taps, 3-D; each over 2048 output positions) in float32,
float16 and bfloat16 under `TORCH_VK_CONV=direct` with each tile, and
requires the same bits from all three. It skips where `conv4s` doesn't run
(no 16-lane subgroups). The Rust test `skipped_variants` checks that
`r4n1` is compiled for 16-bit storage only.

- HD 530: the convolution tests of `test_nn.py` (155 passed, the rest
  skipped as before), including the new test.
- AMD test GPU and CI's lavapipe: `conv4s` doesn't run there; unchanged.

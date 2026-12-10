# Float16 attention: widening without branches (M79)

Issue #144: on the H100, float16 attention is slower than bfloat16 at
every head dimension, by up to 3.5× at 256. The two 16-bit variants of
`attention.slang` differ only in how they widen an element to float32 and
round it back. bfloat16's widening is a shift. float16's,
`f16_bits_to_float`, decoded the bits with branches for zero and
subnormals, infinities and NaN, and normal numbers. In the kernel's inner
loops that put divergent control flow around every load, and the compiler
kept less of the accumulator state in registers.

## Change

`f16_bits_to_float` (`attention.slang` and `attention_aux.slang`) computes
both results and picks one with `select`:

- the normal result: the exponent rebiased by 112, or by 224 for e = 31
  (infinities and NaN map to exponent 255);
- the subnormal result: m · 2^-24, which is an exact normal float32.

The result is the same for every input bit pattern. The rounding back
(`f16_bits_rne`) is unchanged.

## Tests

`test_attention.py` passes on the H100 (74 passed). Its float16 cases
compare against the float32 kernel's result rounded to float16, at head
dimensions 64, 128 and 256.

## Measured

H100 NVL, `scaled_dot_product_attention` forward, ms. The main build and
the branch were run alternately, twice. The first round was disturbed by
warm-up, so these are the second round:

| head dim | causal, GQA | float16 main → branch | bfloat16 (both) |
|--:|:-:|--:|--:|
| 64 | no | 2.06 → 1.81 | 1.73 |
| 64 | yes | 2.41 → 2.09 | 2.00 |
| 128 | no | 3.44 → 2.88 | 2.73 |
| 128 | yes | 3.98 → 3.33 | 3.14 |
| 256 | no | 18.23 → 17.98 | 4.97 |
| 256 | yes | 19.77 → 19.23 | 5.16 |

At head dimensions 64 and 128, float16 is 12–16 % faster and within 6 %
of bfloat16. At 256 it barely changes: the remaining gap there has
another cause, probably register pressure in the 256-wide accumulators.
That stays open under #144.

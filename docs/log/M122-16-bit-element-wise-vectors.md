# 16-bit element-wise kernels, four values per access (M122)

Issue #75. float16 and bfloat16 element-wise kernels (`unary.slang`,
`binary.slang` with the `_store16.slang` loads and stores, #134) compute in
float32 and read and write one 16-bit value per thread per iteration. They
did as many memory instructions per element as float32 for half the bytes,
so they reached a fraction of float32's bandwidth.

## Change

`unary.slang` and `binary.slang` gain two more values of their T axis,
`f16v` and `bf16v`. These are `f16` and `bf16` reading and writing four
values at a time as a `uint2`, with no index arithmetic: element i of the
launch is the vector at i. `launch.cpp` picks them in place of `f16` and
`bf16` when, after merging dims:

- the operands form one contiguous run (every operand present has stride
  1; a scalar `b` is a parameter, B_SCALAR, and counts as absent);
- its length is a multiple of 4;
- every operand present starts 8-byte aligned.

Anything else (broadcasting, strided views, lengths that are not a
multiple of 4, unaligned starts such as `x[1:]`) runs the one-value
kernels as before. `TORCH_VK_VEC16=0` turns the vector kernels off, for
comparison.

The vector kernels convert on 32-bit words: `load16_bits` and
`store16_bits` in `_store16.slang`, with `_half.slang`'s
`f16_bits_rne32`, the float16 rounding returning a `uint`. They use no
16-bit types, so they declare none of the 16-bit capabilities (a Rust test
checks this), and give the bits the one-value kernels give.

The float16 rounding keeps its branches. A version without branches
(Giesen's normal case plus an integer subnormal path; it matched the CPU on
every float32 bit pattern) measured the same in the vector kernels on the
L40S, within 3 %, as M81 had found for the one-value kernels. So only its
return type changed.

## Tests

- `test_16bit_vectors_and_strided_agree` (`test_elementwise.py`): ten
  unary and binary ops on float16 and bfloat16, lengths 4, 12, 1001 and
  4100. Each is run on contiguous operands and from `x[1:]`, and checked
  bit for bit, NaN included, against the same values through a strided
  view, which runs the one-value kernels.
- `test_16bit_elementwise_one_launch` already ran 1008 contiguous values,
  so it now checks the vector kernels against the CPU's float32 op rounded
  once. The new test does not compare with the CPU. At lengths that are not
  a multiple of its vector width, the CPU's scalar tail can differ from its
  vectorised body, in the sign of `gelu(-0)` or in a fused multiply-add.
- `test_float16_narrowing_rounds_as_the_cpu`: float32 → float16 through
  the cast kernel at, just below and just above every midpoint between
  neighbouring float16 values, around the overflow threshold, and for 2^20
  random bit patterns, both signs: the CPU's bits.
- `vector16_kernels_need_no_16bit_features` (`kernels.rs`).

## Measured

L40S, 2^24 elements, GB/s counted as bytes read plus written, three
processes each with `TORCH_VK_VEC16=0` and `=1`, alternating, median:

| op | float16 off | float16 on | bfloat16 off | bfloat16 on |
|---|--:|--:|--:|--:|
| add | 1301 | 1817 | 1737 | 2170 |
| mul_ (scalar) | 1264 | 1611 | 1583 | 1624 |
| sigmoid | 611 | 748 | 745 | 939 |
| gelu | 438 | 507 | 507 | 589 |
| exp | 848 | 1119 | 1117 | 1570 |
| relu | 1233 | 1649 | 1637 | 1674 |

float32 is unchanged. 16-bit `sum` is unchanged too, because it isn't an
element-wise kernel. Arrays of this size fit in the L40S's 96 MB L2 cache,
which is why some rates exceed its memory bandwidth. At 2^20 elements,
where launch overhead counts more, float16 add went from 424 to 756 GB/s,
relu from 311 to 582, and bfloat16 exp from 303 to 524.

An AMD integrated GPU (Radeon, Windows), measured the same way:

| op | float16 off | float16 on | bfloat16 off | bfloat16 on |
|---|--:|--:|--:|--:|
| add | 56 | 70 | 57 | 68 |
| mul_ (scalar) | 54 | 67 | 55 | 67 |
| sigmoid | 29 | 38 | 32 | 49 |
| gelu | 14 | 16 | 15 | 17 |
| exp | 45 | 67 | 55 | 67 |
| relu | 53 | 67 | 57 | 68 |

About 70 GB/s is this machine's memory bandwidth (float32 reaches the same
rates), so the vector kernels take 16-bit element-wise ops to it. At 2^20
elements, float16 add went from 35 to 58 GB/s and exp from 22 to 40.

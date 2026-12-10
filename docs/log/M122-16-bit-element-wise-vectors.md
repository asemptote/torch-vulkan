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

RESULTS_ROUNDING

## Tests

- `test_16bit_vectors_and_strided_agree` (`test_elementwise.py`): ten
  unary and binary ops on float16 and bfloat16, lengths 4, 12, 1001 and
  4100, contiguous (the vector kernels), from `x[1:]` and through a
  strided view (the one-value kernels): each the bits of the float32 op
  rounded once.
- `test_float16_narrowing_rounds_as_the_cpu`: float32 → float16 through
  the cast kernel at, just below and just above every midpoint between
  neighbouring float16 values, around the overflow threshold, and for 2^20
  random bit patterns, both signs: the CPU's bits.
- `vector16_kernels_need_no_16bit_features` (`kernels.rs`).

## Measured

RESULTS

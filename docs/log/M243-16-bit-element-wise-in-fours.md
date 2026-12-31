# M243: 16-bit element-wise kernels and copies in fours

G measured on the HD 530 that 16-bit element-wise ops ran at float32's
element rate, so at half its bandwidth. A bfloat16 clone of 12.2 MB took as
long as a float32 clone of 24.5 MB, and relu, add and batch norm behaved the
same way. `unary.slang` and `binary.slang` read and write one 16-bit value
per access, and a same-dtype copy (`move.slang`'s `move_b2`) moves one
2-byte element per access.

This revisits #217 (M122). That draft read four values per `uint2` and
converted them on 32-bit words. Since then, main's 16-bit conversions have
moved to the GPU's own instructions where the device rounds and keeps
denormals as PyTorch does (M173, M174). So this change starts again from
main, and the four values keep the one-value kernels' conversions.

## The change

- `unary.slang` and `binary.slang` get `f16v` and `bf16v` instances. Each
  thread reads a `vector<S16, 4>` of each operand and writes one, applying
  the op and `load16`/`store16` to each lane. The types, and so the device
  features the kernels need, are the 16-bit kernels' own, and so are the
  bits. A scalar `b` stays a scalar.
- `launch.cpp` picks them for `unary_f16`, `unary_bf16`, `binary_f16` and
  `binary_bf16` when every operand present is one contiguous run after
  merging dims (stride 1, not broadcast or reversed), 8-byte aligned, of a
  multiple of 4 values. Anything else keeps the one-value kernels.
- A same-dtype contiguous copy (`move.slang`'s `MOVE_COPY`) of 1-, 2- or
  4-byte elements runs as the widest elements, up to 16 bytes, that its
  length and both addresses allow. So a bfloat16 clone moves eight values
  per access. This covers `clone`, `contiguous` on a contiguous source and
  `copy_` between same-dtype tensors.
- Both are on by default on Intel only, where they are measured. AMD and
  NVIDIA keep the one-value kernels until each is measured: the 680M once
  local GPU runs resume, the L40S once the cluster is back (#217 saw an
  unexplained slowdown there). `TORCH_VK_VEC16=1` (or `0`) turns them on
  (or off) on every GPU.

## Results

HD 530 (Mesa), branch 18e061d, `TORCH_VK_VEC16=0` against `=1` in the
same build (0 is main's route). GB/s moved (inputs and output), best of
two rounds, the settings alternating, each process holding the lab GPU
alone. 2^23 values:

| op | float16 off | on | bfloat16 off | on | float32 off | on |
|---|---|---|---|---|---|---|
| add | 10.9 | 19.1 | 12.3 | 19.0 | 25.1 | 24.9 |
| mul by a scalar | 8.8 | 16.6 | 9.3 | 16.5 | 21.5 | 21.5 |
| maximum | 10.5 | 19.0 | 11.9 | 18.9 | 24.6 | 24.5 |
| relu | 8.2 | 16.6 | 8.8 | 16.6 | 19.1 | 19.1 |
| exp | 3.1 | 3.8 | 3.2 | 3.9 | 6.6 | 6.6 |
| sigmoid | 2.5 | 3.0 | 2.6 | 3.1 | 5.3 | 5.3 |
| gelu | 1.3 | 1.3 | 1.3 | 1.3 | 2.6 | 2.6 |
| clone | 10.9 | 26.0 | 10.9 | 26.2 | 21.6 | 27.5 |

- Memory-bound ops run 1.5-2x as fast in 16 bits. They still run at about
  three quarters of float32's bandwidth.
- Clones of every element size now reach about 26-28 GB/s, the HD 530's
  copy rate. float32's clone gains 27 % from 16-byte elements.
- Ops bound by arithmetic (exp, sigmoid, gelu) gain up to 25 % or nothing:
  they still run at float32's element rate.
- float32's own unary and binary kernels are unchanged (same column).

At 2^20 values the gains are larger but noisier: bfloat16 add 10.5 ->
29.5 GB/s, clone 9.4 -> 35.3. The operands fit in the last-level cache.

AMD (the 680M) and NVIDIA (the L40S) are still to be measured; a
one-line change in `vector16_on` turns the kernels on for each where they
gain.

## Tests

- `test_16bit_vectors_and_strided_agree` (float16 and bfloat16) runs ten
  ops and clone in a subprocess with `TORCH_VK_VEC16=1`. Lengths 4, 12,
  1001, 4096 and 4100, contiguous and offset by one value, are checked
  against the same values through a stride-2 view (the one-value
  kernels), bit for bit, NaN included. A trace confirms that the vector
  kernels and a 16-byte copy ran.
- `test_16bit_elementwise_one_launch` (1008 contiguous values) checks the
  vector kernels against the CPU's float32 op rounded once, on Intel by
  default.

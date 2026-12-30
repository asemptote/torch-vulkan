# 16-bit comparisons in one launch, with the CPU's scalars (M124)

Issue #75. Comparisons of float16 and bfloat16 tensors (`eq`, `ne`, `lt`,
`le`, `gt`, `ge`) and their predicates (`isnan`, `isposinf`, `isneginf`,
`signbit`, `logical_not`) widened each 16-bit operand to float32 in a launch
of its own, then compared. Masks are mostly built this way, so
`where(x > 0, ...)` and `masked_fill(x > 0, ...)` still took one launch more
than in float32 after M123.

Comparing with a Python number also gave answers that differed from the
CPU's. The CPU converts the number to the tensor's dtype first, as type
promotion makes the comparison's dtype the tensor's. vk compared the widened
tensor with the number as a float32. So with `x` holding float16's nearest
value to 0.1, `x >= 0.1` was False on vk and True on the CPU, and
`x == 70000.0` missed float16's infinity, which 70000 rounds to.

`isinf` and `isfinite` are compositions in PyTorch, of `abs` and
comparisons: 2 and 4 launches in every dtype, 7 for `isfinite` in 16-bit.

## Change

- **`compare.slang`** has `f16` and `bf16` values on its T axis. They read the
  16-bit values with `_store16.slang`'s loads and compare them as float32,
  which is exact: every 16-bit value is a float32.
- **`compare_gpu`** uses them where the comparison's dtype is float16 or
  bfloat16. It rounds a scalar operand to that dtype on the host before
  passing it, as the CPU does, so the answers are the CPU's. A 0-dim CPU
  tensor operand is a scalar here too, and is rounded the same way.
- **`predicate_gpu`** uses them for the predicates.
- **`isinf` and `isfinite`** are registered for vk as the predicate kernel's
  `COMPARE_ISINF` and `COMPARE_ISFINITE`: one launch in every dtype. PyTorch
  uses a backend's own kernel over a composite one. Both have bool results,
  so autograd is unaffected.

## Tests

`test_16bit_comparisons_one_launch` checks, for float16 and bfloat16, that
each of the six comparisons (tensor with tensor, with broadcasting, and with
scalars the dtype cannot hold: 0.1, 1e-8, -0.0, 70000, 2049, inf, NaN, and a
0-dim CPU tensor) and each predicate is one launch and gives the CPU's
answers. The values include signed zeros, infinities, NaN, float16's
largest value, subnormals and values past float16's range.
`test_isinf_isfinite_one_launch` does the same for `isinf`, `isfinite` and
`isnan` in float32, int32, bool and complex64.

## Measured

AMD integrated GPU (Radeon, Windows), 4096 x 1024, ms per call, median of
five batches of 10:

| op | float32 before | float32 after | float16 before | float16 after | bfloat16 before | bfloat16 after |
|---|--:|--:|--:|--:|--:|--:|
| `x > 0` | 0.43 | 0.48 | 0.91 | 0.49 | 0.91 | 0.40 |
| `isfinite` | 1.74 | 0.46 | 3.21 | 0.45 | 3.12 | 0.43 |

A 16-bit comparison now costs what a float32 one does: it writes a byte per
value either way, and reads half as much.

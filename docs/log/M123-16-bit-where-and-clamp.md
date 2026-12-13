# 16-bit where, masked_fill and clamp in one launch (M123)

Issue #75. Some float16 and bfloat16 element-wise ops had no 16-bit kernel:
`where`, `masked_fill` and `clamp` with scalar bounds (also `clamp_min` and
`clamp_max`). `half_via_float` ran them in float32. It widened each 16-bit
operand in a launch of its own, ran the float32 kernel, and narrowed the
result back. A `clamp` took 4 launches and a `where` 5, against 1 each in
float32. On an AMD integrated GPU, both ran at 5 to 7 GB/s, a sixth of
float32's rate. Attention masks, for one, are a `masked_fill` with `-inf`.

## Change

- **`where` and `masked_fill`** (`where_gpu`) select the 16-bit values
  themselves, with a new `b2` value of `where.slang`'s T axis
  (`uint16_t`). A selection needs no arithmetic, so every bit is kept,
  NaN payloads included. A scalar operand, such as masked_fill's value, is
  converted to the tensor's dtype on the host, as the CPU converts it, and
  passed as its bits (`fill_bits`; `launch_strided4_bits`, new, is
  `launch_strided4` with raw parameter slots). `where_b2` declares 16-bit
  integer arithmetic, so it runs only where the device has `shaderInt16`.
  Elsewhere the old route stays.
- **`clamp` with scalar bounds** (`clamp_scalar_gpu`) takes `unary.slang`'s
  16-bit kernel when input and output are both float16 or bfloat16. That
  kernel compares in float32, with the bounds as float32, as the CPU's
  clamp does for these dtypes, and rounds the result once.

## Tests

`test_16bit_where_and_clamp_one_launch` (`test_elementwise.py`) runs ten
cases for both dtypes:

- `where`, with broadcasting and with a scalar on either side;
- `masked_fill`, with `-inf`, with a value that rounds, and with a
  broadcast mask;
- `clamp`, `clamp_min` and `clamp_max`, the last with the bound `-0.0`.

Each case runs over special values (signed zeros, infinities, NaN,
float16's largest value and subnormals) and 990 random ones. Each is one
launch. There are two for `masked_fill`, whose test clones first, and two
for a scalar `where`, where PyTorch's `where.ScalarSelf` makes a 0-dim
tensor of the scalar. `where` and `masked_fill` give the CPU's bits
exactly; `clamp` gives them with NaN aside.

## Measured

AMD integrated GPU (Radeon, Windows), 2^24 elements, ms per call, median
of five batches of 20, two runs each:

| op | float32 | float16 before | float16 after | bfloat16 before | bfloat16 after |
|---|--:|--:|--:|--:|--:|
| `where` | 3.75 | 11.9 | 2.22 | 11.1 | 2.27 |
| `masked_fill_` | 2.53 | 6.58 | 1.51 | 6.28 | 1.51 |
| `clamp(-1, 1)` | 2.33 | 9.34 | 1.35 | 9.71 | 1.23 |
| `clamp_min(0)` | 2.31 | 8.44 | 1.35 | 9.29 | 1.23 |

The 16-bit ops now take 0.6 of float32's time, about what their halved
memory traffic allows, against 3 to 4 times float32's time before.

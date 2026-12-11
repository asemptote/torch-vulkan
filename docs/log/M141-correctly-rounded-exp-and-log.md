# Correctly rounded float32 exp and log (M141)

Issue #54, part 3. `torch.exp` and `torch.log` on float32 tensors (and the
float16 and bfloat16 ops, which evaluate the float32 function) now return
the correctly rounded result for every input. They used Cephes' `expf` and
`logf`, about 1 ulp. The CPU's own results come from MKL's VML on x86 and
SLEEF elsewhere: about 1 ulp too, and different on each. A correctly rounded
result is within half an ulp of every one of them, and the same on every
GPU.

## Method (`shaders/_cr32.slang`)

No float64 and no FMA: float32 kernels must run on GPUs without float64,
and Vulkan does not promise fused multiply-adds. The shaders are compiled
with `-fp-mode precise`, so the error-free transformations (Knuth's
two-sum, Dekker's product) are kept as written, and Vulkan requires float32
addition and multiplication to be correctly rounded.

- **exp**: x = k ln2/64 + r with ln2/64 as four floats, the first with
  9 significant bits, so k c1 is exact and x - k c1 is exact. r is carried as
  two floats. e^r - 1 = r + r^2 (1/2 + t), t in float. The result is
  2^(k/64) (1 + q), with 2^(j/64) from a table of 64 entries.
- **log**: x = 2^e m with m in [0.75, 1.5). c is about 1/m, from a table
  indexed by m's top 7 bits. z = m c - 1 is exact as two floats (Dekker's
  product, and Sterbenz for the subtraction). ln x = e ln 2 - ln c +
  ln(1 + z). Within 2^-6 of 1, ln(1 + z) with z = x - 1 (exact) instead, so
  no table term cancels.
- **Rounding**: the fast path is accurate to about 2^-47. Ziv's test
  returns hi + lo when hi + (lo ± 2^-42 |hi|) round to the same float.
  Addition rounds monotonically, so every value in between does too.
  Otherwise, about once in 2^17 inputs, a slow path redoes the evaluation in
  triple-float arithmetic (about 2^-66) and rounds that.
- **Subnormal exp results** (x < -87.3): rounded on the grid of 2^-149
  directly, by the exact distance of y 2^(e+149) to the nearest half integer.
  They are never rounded to 24 bits first and then again to the subnormal.

The tables are `tools/dev/cr32_tables.py`'s output, written as float bits so
that no compiler parses a decimal literal: 2^(j/64) and -ln c_i to about
2^-72, plus ln 2, 1/k and 1/k!.

The `exp` and `log` ops route to `m_exp_cr` and `m_log_cr`, and so do the
activations that are written as the CPU's formulas around e^x (M69's
sigmoid, silu, softplus and mish, and logit's ln): the CPU builds them from
its own exp op, so they should use the same e^x as vk's exp op, and
`test_cpu_rounding.py` compares them bitwise against formulas built from
`torch.exp` on "vk". `m_exp` and `m_log` inside other functions (erf, the
complex functions, the normal sampler's Box-Muller, softmax) keep the faster
Cephes versions, so their results are unchanged.

## Checks

`tools/dev/cr32_check.py` runs every float32 input through `torch.exp` and
`torch.log` on "vk". The reference is numpy's float64 result rounded to
float32. Where the float64 value lies within 2^-44 of a float32 rounding
boundary, mpmath decides at 200 bits, since float64's own error could round
it the wrong way there. `tests/python/test_cr32.py` runs a sample of about
2^20 inputs and the edges of the ranges (overflow, underflow, the subnormal
boundary, around 1).

Every float32 input, on the AMD integrated GPU (RADV): exp and log both
0 wrong. The reference needed mpmath for 730 exp inputs and 2882 log
inputs; the one wrong result found on the way (exp(68.28939), a slow-path
result exactly half an ulp from a float after its second part was rounded)
is why the slow path rounds the triple with `cr32_round3` instead of
hi + (mid + lo).

The exhaustive run covers the finite positive inputs of log. The special
values (zeros, infinities, NaN, negatives, which give NaN) are in
`test_cr32.py`, which caught negative inputs returning x + x on the first
build.

## Speed

On 2^24 float32 elements (AMD integrated GPU, RADV, ms, best of 5):

| op | Cephes | correctly rounded |
|---|--:|--:|
| x * 2 (memory only) | 2.12 | 2.20 |
| exp | 2.15 | 2.69 |
| log | 2.17 | 5.00 |
| sigmoid | 2.50 | 3.62 |
| silu | 2.63 | 3.84 |
| exp, bfloat16 | 1.24 | 2.68 |

Cephes' versions run at the speed of memory on this GPU; the double-float
evaluation does not. Most of its cost is Dekker's products (17 operations
each without fused multiply-adds): about 6 in exp's fast path and 8 in
log's. A GPU with more arithmetic per byte than this integrated one hides
more of it. exp, sigmoid and silu are within 1.5x; log is 2.3x, and is
rarely a large part of a model's time. (The slow path costs nothing
measurable: about once in 2^17 inputs.)

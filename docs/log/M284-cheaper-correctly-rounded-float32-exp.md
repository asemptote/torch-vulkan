# A cheaper fast path for the correctly rounded float32 exp (M284)

Issue #54, step 2 of the activation proposal. `exp_cr32` is the
`torch.exp` op on float32 (and float16 and bfloat16 through float32), and
the inner exp of sigmoid, SiLU, mish and others. Its fast path was x =
k ln2/64 + r (|r| <= ln2/128) and e^r - 1 = r + r^2 (1/2 + r/6 + ...) with
r, r^2 and their products in double-floats, then 2^(j/64) (1 + q) as
another double-float product, against a rounding test at 2^-42: about 160
float operations, a third of them in Dekker's splits. On the HD 530 the
op took three times as long as a copy.

## Method (`shaders/_cr32.slang`)

A table four times finer makes r small enough for most of the work to be
done in float:

- x = k ln2/256 + r, |r| <= ln2/512 = 0.00135. ln2/256 is C1 + C2 + C3,
  C1 with 8 significant bits so that k C1 is exact for |k| < 2^16 (|x| <
  104 gives |k| < 38,400), k C2 an exact product, k C3 rounded (under
  2^-49); r as rh + rl by two-sums, as before.
- q = e^r - 1 = rh + (rl (1 + rh) + rh^2 (1/2 + rh/6 + rh^2/24)): the
  second part is under 2^-19, so a float carries it to about 2^-43 of the
  result (r^5/120, the first term left out, is under 2^-55).
- e^x = 2^e T (1 + q), T = 2^(j/256) as hi + lo (a new 256-row table,
  `CR32_EXP256`, 2 KB, from `tools/dev/cr32_tables.py`): T rh as an exact
  product, the rest in float, then renormalised by a fast two-sum. (The
  subnormal branch of `cr32_round` needs a normalised pair: the first
  version skipped it, and 114,737 results just under 2^-125 came out one
  ulp low.)
- The rounding test is at 2^-40; the worst error over a sample of inputs,
  emulated in float32 against float64, is 2^-41.8.

The slow path (about 2^-70) is unchanged: when the test fails, x is
reduced again with the 64-row table. exp2, sinh, cosh and erfc still use
the old fast path (`cr32_exp_tail`); the same change would apply to them.

## Checks

Every float32 input against the correctly rounded result
(`tools/dev/cr32_check.py exp`) on the Intel HD 530: 0 wrong (730 decided
by mpmath).

The same on the AMD Radeon 680M: 0 wrong (730 decided by mpmath). The
tests for the correctly rounded functions, the maths tests, the CPU
rounding tests and the element-wise tests (`test_cr32.py`, `test_math.py`,
`test_cpu_rounding.py`, `test_elementwise.py`): 441 passed, 1 skipped on
the HD 530; on the 680M, with a few more test files, 505 passed, 3 skipped.

## Speed

Over 2^24 float32 values (N(0, 9)) on the HD 530, median ms of 11, two
runs alternated with the old fast path:

| | before | after |
|---|--:|--:|
| copy (for scale) | 5.8-6.1 | 6.0-6.1 |
| exp | 17.8 | 12.0-12.2 (1.47x faster) |
| sigmoid | 22.8 | 16.9-17.1 |
| SiLU | 24.2 | 18.4-18.6 |

Sigmoid and SiLU move by the same 5.8 ms as exp: their inner exp is this
one (until step 3 gives them the fast `m_exp`).

# Correctly rounded float32 atan2 (M218)

Issue #54, after M217 (asin and acos). The `torch.atan2` op on float32 (and
float16 and bfloat16, through float32) now returns the correctly rounded
result. Before, it was Cephes' `atan2f` form (`m_atan2`, kept for the
complex kernels): atan of the rounded quotient |y/x|, then pi minus that for
x < 0.

atan2 takes two arguments, so there is no every-input check: the random and
targeted pairs below are evidence, not proof. Correctness rests on the
fast path's rounding test and the slow path behind it, as for the one-argument
functions, where every input was checked too.

## Method (`shaders/_cr32.slang`, `atan2_cr32`)

The special values follow IEEE 754 (as `m_atan2` did): NaN for a NaN; +-0
and +-pi for y = +-0 (by the sign of x); +-pi/2 for x = +-0 or y = +-inf;
+-0 and +-pi for x = +-inf; +-pi/4 and +-3pi/4 for both infinite.

Otherwise |y| = m 2^ey and |x| = n 2^ex with m, n in [1, 2) (subnormals
normalised on their bits, so no driver's flushing matters), and de = ey -
ex:

- de >= 31: +-pi/2 as a float. |x/y| < 2^-30, and pi/2 plus or minus that
  stays within half an ulp (5.96e-8) of the float nearest pi/2 (4.37e-8
  away), for either sign of x;
- de <= -31 and x < 0: +-pi as a float (the float nearest pi is 8.74e-8
  above it, half an ulp 1.19e-7);
- de <= -31 and x > 0: r = |y/x| < 2^-30 and atan r = r - r^3/3 + ...,
  rounded from (m/n) 2^de by `cr32_round` (exp's rounding with an exponent,
  subnormal results included), the quotient by `ff_div` against a rounding
  test at 2^-41, or `tf_div` if that fails. r^3/3 (under 2^-60 of r) never
  moves r across a rounding boundary: a quotient of 24-bit significands is
  either exactly on one (which can happen only for subnormal results, y/x =
  (2i + 1) 2^-150) or at least about 2^-49 of r from it. On one, atan r lies
  just below it, so the slow path takes 2^-80 of r away before rounding.
  From de <= -151, r < 2^-150 (half the least subnormal): +-0, which also
  keeps `cr32_round` within its exponent range (the first run gave +-inf
  for y = 2^-149 against x near the largest float);
- otherwise the smaller of m and n is scaled by 2^-|de| (an exact float from
  2^-30 up, so the core's products neither overflow nor leave the normal
  range) and M217's `cr32_atan2_ff` gives atan2 in [0, pi/2]; pi minus that
  for x < 0 (at least pi/2: no cancellation), the sign of y, against a
  rounding test at 2^-41, and `cr32_atan2_tf` if that fails. atan of a
  non-zero rational is transcendental, so no result lies on a boundary.

`m_atan2_cr(y, x)` is the op's call (`noinline`, as M175); `m_atan2` stays
for the complex kernels (log and the inverse functions); `torch.angle` of a
complex tensor goes through the op, so it is correctly rounded too.

## Checks

`tools/dev/cr32_atan2_check.py` (new) runs seeded sets of pairs against the
correctly rounded result: numpy's float64 arctan2 rounded to float32, with
mpmath at 256 bits where the float64 value is within 2^-44 of a rounding
boundary (and a value exactly on one rounded toward zero, as above). The sets:

- bits: both operands random bit patterns;
- core: exponents within 34 of each other (the core, and the switches at
  31), random significands and signs;
- steps: y/x at or within two ulps of the table's steps k/64, and x/y;
- tiny: |y/x| under 2^-30 with x > 0, down to subnormal and zero results, a
  quarter of them exactly halfway between two subnormals;
- edges: |y/x| or |x/y| near 2^-31 (the switches to pi and pi/2);
- special: every pair of +-0, +-inf, NaN, +-1, +-2^-149, +-FLT_MAX, +-pi.

On the Intel HD 530, pairs wrong:

| set | main (10^7 pairs) | this (pairs) | this, slow path forced |
|---|--:|--:|--:|
| bits | 3,241,957 | 0 of 2 10^7 | 0 of 2 10^6 |
| core | 4,176,528 | 0 of 4 10^7 | 0 of 4 10^6 |
| steps | 3,932,430 | 0 of 2 10^7 | 0 of 2 10^6 |
| tiny | 2,069,629 | 0 of 10^7 | 0 of 10^6 |
| edges | 2,501,402 | 0 of 10^7 | 0 of 10^6 |
| special | 20 of 169 | 0 of 169 | 0 of 169 |

That is 10^8 pairs and 10^7 with the slow path forced. As said above, they
are evidence; the argument is the rounding test and the slow path. With the
slow path replaced by a sentinel, 74 core pairs and 81 steps pairs in 10^7
(7 to 8 per million) failed the fast path's rounding test, none of the edges
pairs, and in the tiny set the exact halfway quotients (a quarter: the test
cannot decide a value on a boundary) and 22 others.

Also:

- `tests/python/test_cr32.py`: 2^16 pairs of each set (another seed) and
  float16 and bfloat16 through float32: pass on the HD 530, and with the
  slow path forced.
- PyTorch's `test_binary_ufuncs -k atan2` on the HD 530: 166 passed;
  `test_cr32.py`, `test_elementwise.py` and `test_complex_math.py`: 456
  passed.
- The 680M (the sets, normal and forced; the tests with validation; timing)
  waits until its block lifts.

## Speed

Element-wise over 2^22 float32 pairs on the HD 530 (alone, load 1.5), median
ms of three runs alternated with main:

| | main | this |
|---|--:|--:|
| atan2, y ~ N(0, 9), x ~ N(0, 1) | 3.225-3.239 | 7.557-7.569 (2.34x) |
| atan2, y near 1, x ~ U(-1, 1) | 3.223-3.236 | 7.555-7.564 (2.34x) |

The first run found results under half the least subnormal coming out as
+-inf (`cr32_round` outside its exponent range); the branch for de <= -151
fixed it, and every check above is from the fixed code.

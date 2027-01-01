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
  rounded from (m/n) 2^de by `cr32_round` (the rounding with an exponent,
  exp's, subnormal results included), the quotient by `ff_div` against a rounding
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

TODO

## Speed

TODO

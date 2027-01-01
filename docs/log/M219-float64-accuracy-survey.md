# float64 accuracy survey (M219)

Issue #54. A measurement, with no code change: how far vk's float64
transcendental ops are from the correctly rounded result, set beside the
CPU's (PyTorch's float64 ops on the same inputs), on the Intel HD 530.
Fixes are proposed separately.

## Method

- **Inputs, per op:** 10^7 of them (10^6 where mpmath is the reference). They
  come in three parts, seeded:
  - two fifths random bit patterns within the domain (every exponent);
  - two fifths uniform over a typical range;
  - one fifth near the edges: small magnitudes down to 1e-300, near 1 for
    log and acosh, near +-1 for asin, acos and atanh, near multiples of pi/2
    up to 1.6e6 for sin, cos and tan, near the poles and zeros for lgamma and
    digamma.

  atan2 takes pairs, half random bit patterns and half N(0, 9). pow takes a
  quarter each of: random positive bases with exponents in [-3, 3]; bases
  in [0, 10] with exponents in [-60, 60]; bases within 1e-3 of 1 with
  exponents up to 1e6; negative bases with integer exponents.
- **Reference:** numpy's longdouble functions (the x86 80-bit format, 64-bit
  significand) where numpy has them. Against mpmath at 128 bits, on 2 10^4
  of each op's inputs, they were within 2^-10 ulp of float64 everywhere
  (results that overflow float64 left out). erf, erfc, erfinv, lgamma and
  digamma use mpmath directly.
- **Error:** |result - reference| in ulps of the float64 nearest the
  reference.
  - "Not correctly rounded" means over 0.5 + 2^-10 ulp.
  - A NaN where the value is defined, or a finite result where it overflows,
    counts as infinite.
- **Special values:** each op at +-0, +-inf, NaN, +-2^-1074, the least
  normal, +-the largest float, +-1, +-0.5, +-2, +-3, +-1e-300, +-1e20, 710,
  -745.5 and the largest float below 1 (all pairs for atan2 and pow), compared
  bit for bit with the CPU's results.
- **Complex helpers:** complex128 ops, 2 10^5 inputs each (N(0, 9),
  U(-30, 30) and magnitudes from 1e-10 to 100 in each part), against mpmath.
  The componentwise error is in ulps of each part. The normwise error is
  |w - ref| / |ref| in units of 2^-53, which is the fairer measure where one
  part is much smaller than the other.

Measured on main at da8b377, one process at nice 19 on the lab machine.

## Real ops

| op | vk worst (ulps) | vk not CR | vk > 1 ulp | CPU worst | CPU not CR |
|---|--:|--:|--:|--:|--:|
| exp | 0.5 | 0 | 0 | 0.521 | 0.17% |
| log | 0.5 | 0 | 0 | 0.74 | 0.21% |
| exp2 | 0.5 | 0 | 0 | 0.852 | 2.6% |
| expm1 | 0.5 | 0 | 0 | 1.0 | 0.05% |
| log2 | 0.5 | 0 | 0 | 0.502 | 0.0009% |
| log10 | 0.5 | 0 | 0 | 0.512 | 0.06% |
| log1p | 0.5 | 0 | 0 | 1.0 | 0.51% |
| sinh | 0.5 | 0 | 0 | inf (overflows at -710.30) | 0.006% |
| cosh | 0.5 | 0 | 0 | inf (overflows at -710.06) | 0.00004% |
| tanh | 0.5 | 0 | 0 | 0.75 | 0.12% |
| erf | 0.5 | 0 | 0 | 0.748 | 2.9% |
| sin | 1.0e5 (x = 732431) | 12.8% | 1.4% | 0.503 | 0.0003% |
| cos | 9.5e5 (x = 871790) | 12.9% | 1.4% | 0.502 | 0.0002% |
| tan | 1.0e5 (x = -368534) | 36% | 12% | 0.517 | 0.06% |
| asin | 3.29 | 22.8% | 4.4% | 0.83 | 3.5% |
| acos | 3.16 | 20.3% | 2.7% | 0.814 | 4.1% |
| atan | 1.94 | 11.9% | 0.16% | 0.723 | 1.7% |
| atan2 | 9e15 (3.9e158, 1.6e308) | 18.2% | 1.4% | 0.977 | 1.2% |
| asinh | inf (subnormal x: NaN) | 46.7% | 40% | 0.5 | 0 |
| acosh | 2.5e7 (x = 1 + 2^-52) | 29% | 18% | 0.5 | 0 |
| atanh | inf (subnormal x: NaN) | 61.7% | 51% | 1.0 | 0.04% |
| pow | 1.9e3 (1.00098^622958) | 85.6% | 82% | 0.755 | 1.4% |
| erfc | 23.8 (x = 0.99697) | 19.3% | 8.4% | 0.788 | 1.3% |
| erfinv | 16.8 (x = -0.84088) | 31.3% | 17.6% | 0.503 | 0.0003% |
| lgamma | 1.4e14 (x = 2 + 1.1e-12) | 57.9% | 35% | 37.9 | 0.29% |
| digamma | inf (subnormal x) | 32.5% | 12% | 8.5e11 (near -3) | 36% |

**The controls behave.** exp, log, exp2, expm1, log2, log10, log1p, sinh,
cosh, tanh and erf are the float64 ops documented as correctly rounded
(#251 and after), and none was off. The CPU was not correctly rounded on
0.001-3% of the same inputs, and overflowed sinh and cosh just below
their thresholds.

**The rest, grouped by cause:**

- **sin, cos and tan:** the worst errors are at moderate arguments, 1e5-1e6
  ulps at 3.7e5-8.7e5. At 1e20 and the largest float the results are
  within an ulp of the CPU's, which points at the reduction used below some
  threshold rather than the exact one above it. Not yet isolated. The CPU
  reduces exactly.
- **asin, acos and atan:** up to 3.3 ulps, against the CPU's 0.83.
- **atan2 at the ends of the range:**
  - operands near the largest float: atan2(3.9e158, 1.6e308) is wrong by
    9e15 ulps;
  - atan2(max, max) = 0 and atan2(max, -max) = pi, where pi/4 and 3pi/4 are
    right;
  - atan2(+-2^-1074, +-2^-1074) = +-pi/2;
  - atan2(-tiny, x > 0) = +0, losing the sign.
- **asinh and atanh at small x:**
  - NaN for subnormal x, and 0 for x = 1e-300 or the least normal (where the
    result is x);
  - asinh(-0) and atanh(-0) give +0;
  - elsewhere up to a few ulps (asinh(1), asinh(2), atanh(1 - 2^-53)).
- **acosh near 1:** 2.5e7 ulps at 1 + 2^-52.
  - The formula there is log1p(t + sqrt(2t + t^2)) with t = x - 1. It is
    sound, and log1p is correctly rounded.
  - So the error comes from another piece. The candidate is the GPU's own
    float64 sqrt (the intrinsic, not the correctly rounded m_sqrt). Not yet
    isolated.
- **pow:** 86% of results over half an ulp and 82% over 1 ulp, up to 1,900
  ulps where y ln x is large. That suggests y ln x formed in plain float64
  before exp. Also, pow(+-max, -1) = +-0 where +-5.6e-309 (subnormal) is
  right.
- **erfc, erfinv:** up to 24 and 17 ulps. The float64 erfc is not the
  correctly rounded one; only float32's is (M209).
- **lgamma:**
  - near its zeros at 1 and 2 the relative error is unbounded: lgamma(1) =
    lgamma(2) = 3.6e-15, not 0;
  - lgamma(2^-1074) = 744.486, where 744.440 is right;
  - 35% of results are over 1 ulp. The CPU's worst is 38 ulps, near
    -3.96.
- **digamma:** a non-finite result at subnormal x, where the value is about
  -1/x (finite). The CPU is also poor near its poles (8.5e11 ulps near -3),
  so a fix there would beat the CPU.

## Complex helpers (complex128)

| op | vk componentwise worst (ulps) | vk normwise (2^-53) | CPU componentwise | CPU normwise |
|---|--:|--:|--:|--:|
| exp | 2.81 | 2.63 | 1.9 | 2.47 |
| log | 4.5e4 | 2.8e3 | 2.29 | 2.61 |
| sqrt | 2.73 | 3.11 | 2.03 | 1.99 |
| sin, cos | 4.8 | 5.4 | 2.8 | 3.1 |
| sinh, cosh | 4.7 | 4.9 | 2.7 | 3.2 |
| tan, tanh | 1e17 | 6.0 | 5.8 | 5.8 |
| asin, asinh | 2.9e10 | 5.5e9 | 4.2 | 5.0 |
| acos | 5.4e11 | 119 | 8.3e11 | 31.8 |
| acosh | 2.8e10 | 18.2 | 4.0 | 2.8 |
| atan, atanh | 1.6e14 | 1.4e9 | 4.8 | 5.7 |
| reciprocal | 3.16 | 2.27 | 2.45 | 1.84 |
| abs | 2.89 | 3.28 | 0.5 | 1.0 |
| angle | 2.36 | 4.03 | 0.81 | 1.29 |

- **log:** loses accuracy for |z| near 1, up to 2.8e3 x 2^-53 normwise. The
  cause is its real part, the log of a rounded |z| (`_cmath.slang`), rather
  than log1p((x - 1)(x + 1) + y^2)/2.
- **tan and tanh:** fine normwise. The componentwise error is in the part
  that is tiny when the imaginary (tan) or real (tanh) part is large.
- **asin, asinh, atan and atanh:** lose all relative accuracy for |z| near
  1e-10 (5e9 x 2^-53 normwise), where the result is about z. acos and
  acosh lose some near 1.
- **abs and angle:** abs is hypot (0.5 ulp on the CPU), and 2.9 ulps here.
  angle uses the real atan2 above.
- **exp, sqrt, sin, cos, sinh, cosh and reciprocal:** within a few ulps, a
  little over the CPU.

## Special values that differ from the CPU

Leaving out the ones where the difference is just the rounding above (and
where vk is right: exp2(0.5), sinh(710), cosh(710)), and the atan2, asinh,
atanh, pow and lgamma cases listed above:

- atan(-0) = +0;
- log1p(+-2^-1074) = +-2^-1074, where the CPU gives 0. vk is right here.

## Proposed fixes (to be proposed separately, roughly by size)

1. **Signed zeros and subnormals**, small:
   - asinh, atanh and atan of -0;
   - asinh and atanh below 2^-26 returning x;
   - atan2's sign for tiny quotients;
   - digamma's -1/x for tiny x;
   - lgamma(2^-1074).
2. **atan2's range**, small: scale y and x by a power of two before the
   quotient, as M218 does for float32. Also atan2(+-max, +-max) and
   (2^-1074, 2^-1074).
3. **acosh near 1**, small: find which piece loses accuracy (probably the
   float64 sqrt intrinsic), and use the correctly rounded m_sqrt there.
4. **sin, cos and tan at moderate arguments**, medium: isolate the
   reduction's switch point. Then either a longer Cody-Waite constant or
   the exact reduction from lower down.
5. **Complex log near |z| = 1, and complex asin/asinh/atan/atanh near 0**,
   medium: the standard formulations (Hull et al., Kahan).
6. **pow**, larger: y ln x in double-double before exp, which would bring it
   to about 1 ulp. Correct rounding would be a separate step.
7. **asin, acos, atan, erfc, erfinv and lgamma**, larger: better
   polynomials or the correctly rounded paths.

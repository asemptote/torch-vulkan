# Complex log near |z| = 1, and the inverse functions near 0 (M300)

Issue #391 (fix 5 of the float64 survey, M219). Shared by complex64 and
complex128 (`shaders/_cmath.slang`).

- **log.** The real part was log of a rounded |z|, so near |z| = 1, where
  the result is small, it lost all its relative accuracy (complex128: up to
  4e16 ulps).
- **asin, asinh, atan, atanh, acos, acosh.** These were logs of expressions
  near 1: log(z + sqrt(z^2 + 1)), and log1p(z) - log1p(-z). So for small z,
  or a small part against a normal one, they lost all relative accuracy
  (up to 3e299 ulps where one part was 1e-300). acos was pi/2 - asin z,
  which lost the real part near z = 1.

## Change

- **`c_abs2m1(x, y)` = x^2 + y^2 - 1 without cancellation.**
  - The squares are exact pairs (fma).
  - Their high parts and -1 are summed with two_sum.
  - The low parts are added last: about 2^-100 absolute in double.
- **log.** For |z|^2 in [0.5, 2] the real part is
  log1p(x^2 + y^2 - 1) / 2, with x^2 + y^2 - 1 from `c_abs2m1`.
  Elsewhere it is log|z| as before.
- **asinh (and asin = -i asinh(iz)).** Kahan's formulas ("Branch cuts for
  complex elementary functions", 1987) replace the log, on the first
  quadrant as before:
  - with u = iz, a = sqrt(1 - u) and b = sqrt(1 + u),
    asin u = atan2(Re u, Re(a b)) + i asinh(Im(conj(a) b));
  - no log of a value near 1, so small z keeps its relative accuracy.
  - The asymptotic form above |z| = 1e8 is unchanged.
- **acos** (Kahan): with a = sqrt(1 - z) and b = sqrt(1 + z),
  acos z = 2 atan2(Re a, Re b) + i asinh(Im(conj(b) a)).
  - This holds for all finite z below 1e150 (complex128) or 1e18
    (complex64), where the parts' products could overflow.
  - Infinite, NaN and larger z keep pi/2 - asin z.
- **acosh** (Kahan): with a = sqrt(z - 1) and b = sqrt(z + 1),
  acosh z = asinh(Re(conj(a) b)) + 2i atan2(Im a, Re b).
  - The real part is taken as its absolute value and the imaginary part
    takes y's sign, as before.
- **atanh**, folded to x >= 0 (atanh(-z) = -atanh(z)):
  - Re = log1p(4x / ((1 - x)^2 + y^2)) / 4, and
    Im = atan2(2y, 1 - x^2 - y^2) / 2, with the denominator from
    `c_abs2m1`.
  - Where y^2 underflows at x = 1: Re = (ln 2 - log y) / 2.
  - Where the log1p argument is above 1e30: log of it. float's `log1p32`
    overflows its Dekker split from about 8e34, a separate limit of that
    internal helper.
  - The +0 denominator at z = 1 + 0i keeps atanh(1 + i0) = inf + i0.
  - atan = -i atanh(iz), as before.

## Checks

20,000 points against mpmath, at a working precision that grows with the
smallest part. The points: near the unit circle (|z| = 1 +- 10^-16..10^-1),
small (|z| 10^-300..10^-1), near +-1 and +-i, one part tiny against the
other, and N(0, 9).

Worst error of either part, componentwise, in ulps, on the AMD Radeon 680M:

| complex128 | main | this change | CPU |
|---|--:|--:|--:|
| log | 4.1e16 | 3.84 | 1.7 |
| asin | 3.4e299 | 4.65 | 3.58 |
| acos | 3.4e299 | 4.65 | 9e15 |
| atan | 1.3e16 | 3.33 | 2.11 |
| asinh | 1.7e299 | 4.1 | 3.44 |
| acosh | 3.4e299 | 4.65 | 3.22 |
| atanh | 3.0e16 | 3.63 | 2.37 |

- **Share of results over 2 ulps (complex128):** 33-40% on main, 0.6-1.8%
  now; the CPU's is 0-0.6%, except acos at 10.6%.
- **complex64:** over 2 ulps, 21-50% on main and 3.4-11.7% now, against
  3.4-11.1% for the CPU.
  - The worst cases left are on the branch cuts (a zero imaginary part),
    where mpmath takes the other side. There vk and the CPU agree.
  - The first build gave NaN for atanh(1 + 1.1e-18i) in complex64. The
    argument 4/y^2 reached float's `log1p32`, whose split overflows from
    about 8e34. It is now log of that argument above 1e30.

Tests on the 680M:
- The new `test_complex_accuracy.py` (each op on the sets above, within 8
  ulps for complex128), `test_complex_math.py`, `test_math.py` and
  `test_elementwise.py`: 502 passed, 5 skipped.
- PyTorch's `test_unary_ufuncs.py` for complex log, sqrt, pow and the
  inverse functions: 616 passed, 10 skipped, as on main; its
  `test_binary_ufuncs.py` complex pow tests: 138 passed, 24 skipped.

## Speed

2^21 values, median ms, one process per build, two runs alternated, on
the 680M:

| | complex128 main | this change | complex64 main | this change |
|---|--:|--:|--:|--:|
| log | 5.4-5.7 | 7.3-7.5 | 0.77-0.91 | 0.82-0.87 |
| asin | 7.8 | 10.6-10.9 | 0.76-0.90 | 1.09-1.21 |
| acos | 7.8-8.1 | 11.4 | 0.76-0.78 | 1.02-1.19 |
| atan | 18.8-19.1 | 6.0-6.3 | 1.49-1.69 | 0.79-0.82 |
| asinh | 7.7-8.1 | 10.7 | 0.74-0.79 | 1.21 |
| acosh | 10.0-10.1 | 11.4 | 0.87-0.90 | 1.23 |
| atanh | 19.0-19.2 | 5.8-6.3 | 1.44-1.54 | 0.82-0.83 |

atan and atanh are 3 times faster: one log1p and one atan2 instead of two
complex log1p's. The others are slower by 13-40%: two complex square roots
and an asinh and an atan2, against one square root and one complex log.

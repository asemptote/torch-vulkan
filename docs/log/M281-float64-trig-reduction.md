# M281: float64 sin, cos and tan near multiples of pi/2

Fix 4 of the float64 accuracy survey (M219, #54): sin, cos and tan were off
by 1e5 to 1e6 ulps at arguments between 3.7e5 and 8.7e5.

## Cause

Below 1e6, float64 arguments are reduced by Cody-Waite:
k = round(x 2/pi), then r = ((x - k P1) - k P2) - k P3. The three parts
are fdlibm's `pio2_1`, `pio2_2` and `pio2_3`, 33 bits of pi/2 each. Our
comment called the third part "the next 53 bits", but it too has 33, so
P1 + P2 + P3 is pi/2 to only 99 bits. The missing 8.5e-32 times k (up to
6.4e5) is an absolute error of up to 5e-26 in r.

That is harmless while r is near pi/4. It is not harmless where x is within
1e-15 of a multiple of pi/2: there r, and so sin x (or cos x), is itself
about 1e-15, and 5e-26 of it is 1e5 ulps. The survey's worst cases are all
of this kind; for example x = 871790.3905748408 gives r = -4.0e-16 with a
relative error of 1.2e-10.

Above 1e6 the exact Payne-Hanek reduction was already in use, which is why
1e20 and the largest float were fine.

## Change

`reduce_pio2` in `_math64.slang` adds fdlibm's fourth part
`pio2_3t` = pi/2 - P1 - P2 - P3, taking pi/2 to about 150 bits, and does the
two subtractions after the first as exact two-sums:

- |k| < 2^20 below 1e6, and the three parts have 31, 32 and 28 nonzero
  bits, so k P1, k P2 and k P3 are exact. x - k P1 is exact by Sterbenz.
- (x - k P1) - k P2 and the result minus k P3 each become a sum and an
  exact error term. The two error terms and k P3T go into the tail, added
  to the head at the end.

The only rounding left that matters is that last addition. Emulated on the
CPU (float64 without FMA) at the 6 10^4 doubles nearest k pi/2 and their
neighbours, for random k, r is within 0.50 ulps of the exact reduced
argument; the old reduction was off by up to 1.3e5 ulps there.

No FMAs are needed. A driver that fuses `k * PIO2_3T` into the tail's
subtraction only makes it more accurate.

## Results

On the Intel HD 530 (Mesa), with the survey's inputs (M219: 10^7 per
function, a fifth of them near multiples of pi/2 up to 1.6e6):

| op | worst, main | worst, now | not correctly rounded, main | now | CPU |
|---|---|---|---|---|---|
| sin | 1.0e5 ulps | 1.46 ulps | 12.8% | 9.9% | 0.50 ulps |
| cos | 9.5e5 ulps | 1.47 ulps | 12.9% | 10% | 0.50 ulps |
| tan | 1.0e5 ulps | 3.98 ulps | 36% | 31.6% | 0.52 ulps |

What remains is the polynomials' own rounding, as for ordinary arguments.
The special inputs (0, +-1, 1e20, the largest float, ...) differ from the
CPU's by at most an ulp or two, as before.

Time for 2^22 float64 arguments uniform in [-1e6, 1e6), median of 10,
alternating builds: sin 10.1 -> 11.3 ms, cos 10.1 -> 11.2 ms, tan
13.6 -> 14.8 ms, about 10% more.

Tests on the HD 530: the new file fails 3 of 6 on main (the near-multiple
sets) and passes 6 of 6 with the change. The repo's
`test_elementwise.py`, `test_complex_math.py` and the new file: 398
passed. PyTorch's `test_unary_ufuncs.py -k "sin or cos or tan"`: 4434
passed, 129 skipped.

## Tests

`tests/python/test_math64_trig.py`:

- sin, cos and tan at the survey's three worst arguments and the 2000
  doubles nearest k pi/2 for random k < 6.3e5, either sign, within 4 ulps
  of mpmath. Main fails all three.
- The same over 2000 log-uniform arguments in [1e-3, 1e6), to show
  ordinary arguments are where they were.

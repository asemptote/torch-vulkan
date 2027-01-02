# Fast float32 erf and erfc without loops (M283)

Issue #54, step 1 of the activation proposal (after M209 and M210). The
`torch.erf` and `torch.erfc` ops are correctly rounded (M208, M209); the
fast `erf32` and `erfc32` (`m_erf`, `m_erfc`) serve everything else:
gelu's backward, `erfinv`'s Newton steps, `special.log_ndtr` and the
incomplete gamma's asymptotic series. They were loops:

- erf below 2 by its power series, up to 60 terms with a division each;
- erfc from 0.5 by its continued fraction, evaluated backwards, with up to
  120 terms (10 + 50/x^2), each a division, then a float e^(-x^2).

Their cost depended on x, so a wave waited for its slowest lane, and the
float e^(-x^2) made erfc inaccurate for large x: x^2's rounding (up to 2^-24
of x^2) becomes a relative error of x^2 2^-24 in the result, 65 ulps near
x = 8 (emulated in float32 on a sample; erf's worst was 8 ulps).

## Method (`shaders/_math32.slang`)

Straight-line code, one exp, no loops:

- |x| < 0.75: erf x = x + x Q(x^2), Q of degree 6 fitted to erf(a)/a - 1
  on a in [0, 0.921875] (near-minimax by Lawson's iteration, relative error
  4e-10). Writing it as x plus a correction keeps the last rounding in x's
  binade: x Q(x^2), with Q in [1, 1.13], rounds in a binade twice as coarse
  as erf's near erf = 0.5 and cost up to 2.8 ulps.
- x >= 0.46875: erfc x = e^(-x^2) R(u) / (1 + 2x), u = (x - 4)/(x + 4), R of
  degree 10 (the form of Juffa's `erfcf`, refitted to [0.46875, 10.1];
  relative error 1.9e-9).
- erf = 1 - erfc from 0.75 (erfc below 0.29 there, so its error shrinks),
  and 1 from 3.92; erfc = 1 - x - x Q(x^2) between -0.921875 and 0.46875
  (1 - x as a two-sum), 2 - erfc(-x) below, 2 below -4 and 0 above 10.1.

Each of erfc's three factors rounds once in float arithmetic, and each
rounding can cost up to an ulp of the result (a factor whose significand is
near 1 rounds relatively twice as coarsely as a result near 2), so the
first version, with plain floats, reached 4.7 ulps. Now:

- e^(-x^2) = 2^k e^r: x^2 as an exact product (Dekker), r = -x^2 - k ln 2
  with x^2's low part and ln 2's low part folded in as rh + rl (two-sum),
  e^rh by Cephes' polynomial (error 1.1e-9) as 1 + w, and the pair (1 + w,
  its rounding error + rl e^rh); 2^k is applied last, in two halves, so the
  subnormal results round once at the end.
- u as uh + ul: x + 4 = gh + gl (two-sum), and x - 4 = (gh - 8) + gl
  exactly (Sterbenz: gh is in [4, 16]); R's sensitivity to u cost up to 0.6
  ulp otherwise. R(u) = R0 + u S(u), with R0 as a float pair and R'(uh) ul
  from a degree-4 fit of the derivative (absolute error 0.006 of 0.56).
- q = R / (1 + 2x) with one correction step (the residual by Dekker's
  product), 1 + 2x as a two-sum.
- e q = eh qh (exact product) + (eh ql + el qh), rounded once.

About 120 float operations, the same for every x.

## Checks

Every float32 input, emulated on the CPU in float32 (NumPy, unfused, as
Vulkan does not promise a fused multiply-add) against SciPy's float64 erf
and erfc, in ulps of the true value:

| | worst | over 1 ulp |
|---|--:|--:|
| erf, (0, 4] | 0.886 (x = 0.74999696) | 0 |
| erfc, (0, 10.1] | 1.011 (x = 3.0585673) | 9 |
| erfc, [-4, 0) | 0.854 (x = -0.92094082) | 0 |

On the Intel HD 530, every input through a measurement-only build that
routes the `erf` and `erfc` ops to `m_erf` and `m_erfc`, against libm's
float64 erf and erfc:

| | worst | over 1 ulp |
|---|--:|--:|
| erf, (0, 4] and [-4, 0) | 0.886 (x = +-0.74999696) | 0 |
| erfc, (0, 10.1] | 1.042 (x = 6.5790734) | 12 |
| erfc, [-4, 0) | 0.854 (x = -0.92094082) | 0 |

The worst cases of erf, and of erfc below 0, are the emulation's; erfc's
above 0 differ slightly (the driver may fuse some multiply-adds). The
special values are right: erf(-0) = -0 (the old code gave +0), erf and
erfc of +-inf and NaN, and subnormal x.

Also:

- `tests/python/test_math.py`: a new test holds gelu's backward to 1e-6
  relative (1e-7 absolute) of the float64 result over [-6, 6].

## Speed

Over 2^24 float32 values (N(0, 9); erfinv's over (-0.99, 0.99)) on the HD
530, median ms of 11, two runs alternated with the old loops:

| | loops | this |
|---|--:|--:|
| copy (for scale) | 5.9-6.1 | 5.9-6.2 |
| gelu backward | 49.7 | 22.6 (2.2x faster) |
| erfinv | 227.6-227.9 | 50.5 (4.5x) |
| special.log_ndtr | 138.4 | 42.6-42.7 (3.2x) |
| m_erf as an op (measurement build) | | 17.8 |
| m_erfc as an op (measurement build) | | 33.7 |

For comparison, the correctly rounded erf and erfc ops take 61.4 and 77.4
ms: making them cheaper, still correctly rounded, is step 2.

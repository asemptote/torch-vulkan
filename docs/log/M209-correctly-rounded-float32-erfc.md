# Correctly rounded float32 erfc (M209)

Issue #54, after M149 (float32 erf). `torch.erfc` on float32 (and float16
and bfloat16, through float32) now returns the correctly rounded result for
every input, which completes float32's exp, log, hyperbolic and error
function families. It was 1 - erf above -1/2 and below 1/2, and otherwise
a continued fraction (up to 120 terms) times a float e^(-x^2): a few ulps,
and more in the tail, where e^(-x^2)'s error grows with x^2.

## Method (`shaders/_cr32.slang`)

erf and erfc are one function, `erfx_cr32(x, comp)`, so that the unary
module inlines one body for both (and for the exact gelu, which is the
CPU's formula over erf): the Taylor series, the exponential and the
rounding each appear once. For erfc:

- x > 10.054194 (0x4120ddfb, the largest x with erfc x >= 2^-150): 0;
  x < -3.8325067 (beyond, 2 - erfc x = erfc |x| < 2^-24, under half an ulp
  of 2): 2.
- x <= 1/2: 1 - erf x (x > 0) or 1 + erf |x|, with erf |x| from erf's
  series (M149) as a double-float, or a triple on the slow path. The result
  is at least 0.4795, so the subtraction loses nothing.
- x > 1/2: e^(-x^2) erfcx(x), where erfcx(x) = e^(x^2) erfc(x) is smooth
  and slowly varying (from 0.62 at 1/2 to 0.056 at 10.05). erfcx comes from
  its Taylor series at the nearest i/8 (i = 4..80, |t| <= 1/16), in the same
  layout as erf's (33 floats a row; rows 32..108 of `CR32_ERF`). The
  coefficients follow from erfcx' = 2 x erfcx - 2/sqrt(pi):
  (k + 1) f_(k+1) = 2 c f_k + 2 f_(k-1). Truncation is under 2^-54 of the
  result for the fast path's 11 terms and under 2^-82 for the slow path's
  16, at every c.
- e^(-x^2): x^2 is exactly hi + lo (Dekker's product), reduced as exp_cr32
  reduces its argument, -x^2 = k ln2/64 + r with lo added into r exactly,
  then 2^(j/64) e^r as in exp_cr32 (double-float, or triple on the slow
  path). There is no cancellation anywhere, and the result's exponent,
  down to the subnormals, is k's: the product is scaled into [1, 2) and
  rounded by `cr32_round` with that exponent.

The fast path is about 2^-46 relative; the rounding test is M141's at
2^-42, and the slow path (about 2^-66) rounds as exact.

## Where it is used

`torch.erfc`. erfc's backward, and the special functions in
`_special.slang` that call erfc (`special.log_ndtr` from x = -1 up, the
incomplete gamma functions' asymptotic series), keep the old float erfc
(`m_erfc`); float64 erfc is unchanged.

## Checks

On the AMD Radeon (Windows), unless stated, with b2072dd (before main's
M175, which made the correctly rounded wrappers calls; after merging it,
`test_cr32.py` and the other elementwise test files pass again):

- every float32 input (`tools/dev/cr32_check.py erfc`, all 256 chunks):
  0 wrong. The reference is the CPU's float64 `math.erfc` rounded to
  float32, with mpmath deciding the 692 inputs near a rounding boundary.
  erf, now sharing the body, was checked again the same way: 0 wrong;
- the slow paths alone (both rounding-test bounds set to 1): `test_cr32.py
  -k erf` passes, and every input from 0x30000000 to 0x4fffffff and from
  0xb0000000 to 0xcfffffff is correct for erfc (all of both series, both
  saturations and the subnormal results), and the former for erf;
- on the Intel HD 530 (Linux, Mesa; tree b2072dd, built 30 Dec 23:33),
  every float32 input again, for erfc and for erf: 0 wrong; the erf, erfc
  and gelu tests pass;
- `test_cr32.py` samples erfc on either side of 1/2, where it reaches 2
  and 0, and around its smallest normal result (x = 9.1945), with the
  ends of the ranges as edge cases.

## Speed and first use

AMD Radeon (Windows), float32, 2^24 elements, ms, best of 6 rounds of 10,
three alternating runs (the first and last runs' range):

| | before (M149) | after |
|---|--:|--:|
| erfc, x uniform in (-4, 4) | 35.1-36.6 | 7.3-7.9 |
| erfc, x uniform in (0, 10) | 17.4-18.2 | 7.9-8.0 |
| erfc, x ~ N(0, 1) | 40.6-43.3 | 7.3-7.7 |
| erf, x uniform in (-4, 4) | 4.3-4.4 | 4.5-4.6 |
| gelu, x ~ N(0, 1) | 4.3-4.5 | 4.8-4.9 |

erfc is about five times faster (the continued fraction's loop is gone).
erf and gelu pay 5 and 11 % for the shared body: the call (M175 made the
correctly rounded wrappers calls), erfc's branches and x^2's product,
which erf does not need.

The float32 unary module is 1.55 MB of SPIR-V with main's M175 calls. First
use with the disk cache off and a new module (so the driver's cache
missed): erfc 1.1 s, erf 1.1 s, exp 1.5 s, abs 1.4 s, tanh 1.6 s.

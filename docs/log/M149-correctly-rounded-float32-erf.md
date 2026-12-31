# Correctly rounded float32 erf (M149)

Issue #54, after M147 (float32 sinh, cosh and tanh). `torch.erf` on float32
(and float16 and bfloat16, through float32) now returns the correctly
rounded result for every input. It was a power series below 2 and a
continued fraction above, in float (a few ulps, and loops of up to 60 and
120 terms).

## Method (`shaders/_cr32.slang`)

erf is odd; for a = |x|:

- a > 3.9192057 (0x407ad444, the largest a with erf a below 1 - 2^-25,
  half an ulp under 1): 1.
- a < 2^-13: (2/sqrt(pi)) a (1 - a^2/3); the next term, a^4/10, is under
  2^-54 of the result. a is taken as m 2^e (subnormal a scaled by 2^24
  first), so the result's rounding, subnormal or not, is `cr32_round`'s.
- Otherwise, erf's Taylor series at the nearest c = i/8 (i < 32), in
  t = a - c, |t| <= 1/16. The terms fall by about 2^-7.3 a degree
  (relative to the result), so:
  - fast path: f_10..f_6 in float Horner, f_5..f_0 in double-float (about
    2^-47 relative), then M141's rounding test at 2^-42;
  - slow path: f_15..f_11 in float, f_10..f_6 double-float, f_5..f_0
    triple-float (about 2^-70).

The coefficients, f_k = 2/sqrt(pi) (-1)^(k-1) H_(k-1)(c) e^(-c^2) / k! for
k >= 1 and f_0 = erf(c), come from `tools/dev/cr32_tables.py` (mpmath at
300 bits): 33 floats per interval, 1056 in all, one table that both paths
read.

i is (int(16 a) + 1) / 2, from 16 a (exact). round(8 a) would put a just
under 1/16 in interval 1: 8 a + 0.5 rounds up to 1 there, and t = a - 1/8
then needs one bit more than a float has. The first version did that, and
erf(0x3d7fffff) came out an ulp off (t's rounding, about 2^-24 relative,
against the 2^-42 the rounding test assumes).

## Where it is used

`torch.erf` and `F.gelu` (the exact form), which is the CPU's formula over
vk's own ops (M69): 0.5 x (1 + erf(x / sqrt(2))), with x times the float
1/sqrt(2). `test_cpu_rounding.py` checks gelu bitwise against that formula.
gelu's backward and erfc, erfinv keep the old erf (`m_erf`); float64 erf is
unchanged.

## Checks

On the AMD Radeon (Windows), unless stated:

- every float32 input (`tools/dev/cr32_check.py erf`, all 256 chunks of
  2^24): 0 wrong. The reference is the CPU's float64 `math.erf` rounded to
  float32, with mpmath (200 bits) deciding the 4,000 or so inputs whose
  float64 value lies within 2^-44 of a rounding boundary;
- the slow paths alone (a build with both rounding-test bounds set to 1,
  so every input but NaN and |x| > 3.92 takes them): `test_cr32.py -k erf`
  passes, and every float32 input from 0x30000000 to 0x4fffffff (the small-a
  path from 2^-31 up, all of the series intervals and the saturated range)
  is correct;
- on the Intel HD 530 (Linux, Mesa), the same check of every float32
  input: 0 wrong; `test_cr32.py -k erf` and the gelu tests pass;
- `test_cr32.py` samples erf around the interval edges, 2^-13, the
  saturation point and the subnormals, and `test_cpu_rounding.py` checks
  `F.gelu` bitwise against the CPU's formula.

## Speed and first use

AMD Radeon (Windows), float32, 2^24 elements, ms (`torch.erf`; `F.gelu`):

| | before | after |
|---|--:|--:|
| erf, x uniform in (-4, 4) | 8.33 | 4.27 |
| erf, x ~ N(0, 1) | 7.09 | 4.41 |
| gelu | 4.73 | 4.44 |

The old loops (up to 60 and 120 terms) cost more than a 16-term
polynomial and one table row, so erf got faster as well.

The float32 unary module grows from 2.03 to 2.25 MB of SPIR-V (the table
and one inlined body, called once). First use with the disk cache off
(`TORCH_VK_CACHE_DIR=`) and the driver's cache missed (one table entry's
lowest bit changed, as in M146): erf 1.1 s, against 2.0 s for exp, 1.9 s
for abs and 2.0 s for tanh in the same build.

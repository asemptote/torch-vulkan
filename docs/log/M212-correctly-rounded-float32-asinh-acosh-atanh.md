# Correctly rounded float32 asinh, acosh and atanh (M212)

Issue #54, after M147 (sinh, cosh and tanh). The `torch.asinh`,
`torch.acosh` and `torch.atanh` ops on float32 (and float16 and bfloat16,
through float32) now return the correctly rounded result for every input.
Before, each was a float32 formula over Cephes' log1pf or logf, with
several roundings before the log:

| op | inputs | not correctly rounded | worst |
|---|--:|--:|--:|
| asinh | 4,278,190,080 (every finite float) | 394,904,124 (9.2%) | 2 ulps |
| acosh | 1,073,741,824 (x >= 1) | 165,342,034 (15.4%) | 2 ulps |
| atanh | 2,130,706,434 (abs(x) <= 1) | 105,077,842 (4.9%) | 2 ulps |

(`tools/dev/cr32_check.py --ulps` on the Intel HD 530, main's code.) From
10^18, asinh and acosh were log x + ln 2 in float32: 26% of the inputs
above 2^65 were 1 ulp off.

## Method (`shaders/_cr32.slang`)

Each function is ln(1 + z), atanh's halved, for a positive z:

- **asinh** a = ln(1 + z), z = a + a^2 / (1 + sqrt(1 + a^2)), a = |x|.
- **acosh** x = ln(1 + z), z = t + sqrt(t (t + 2)), t = x - 1 (exact for
  x < 2^24).
- **atanh** a = ln(1 + z) / 2, z = 2a / (1 - a), with 1 - a as an exact
  pair (two-sum).

Every term is positive, so there is no cancellation, and z's relative
error carries over to ln(1 + z) no larger (the factor is
z / ((1 + z) ln(1 + z)) <= 1). The fast path forms z in double-float:
a^2 by Dekker's product, the root by `ff_sqrt` (the GPU's root, then two
Newton steps on exact residuals, about 2^-47) and the quotient by `ff_div`
(M147). `cr32_ln1p_ff` then takes ln(1 + z) as log1p_cr32 does (M143), with
z a pair rather than exact: 1 + z = s + r, s = 1 + z.hi rounded and r its
rounding error plus z.lo (exact), so ln(1 + z) = ln s + d - d^2/2,
d = r / s, |d| <= 2^-23. The error is about 2^-44 in all, against a
rounding test at 2^-41. The slow path redoes the same formulas in
triple-float, with `tf_sqrt` (one more Newton step on a triple-float
residual), `tf_div` and `cr32_ln1p_tf` (d - d^2/2 + d^3/3).

The ends:

- asinh and atanh of |x| < 2^-12 are x: a^3/6 and a^3/3 are under half an
  ulp of a.
- acosh(1) = 0; acosh's smallest other result is about 2^-11 (from
  x = 1 + 2^-23), so the general path covers the rest.
- asinh and acosh of a >= 2^12 are ln a + ln 2 + 1/(4a^2) - 3/(32a^4) and
  ln a + ln 2 - 1/(4a^2) - 3/(32a^4) (the next term is under 2^-75 of a
  result above 9). The slow path drops the 1/a^2 terms from 2^40, where
  they are under 2^-82 and `ff_div`'s products would overflow near the
  largest float.
- atanh(+-1) = +-inf; outside the domain, NaN.

The three share one call (`m_ahyp_cr(x, kind)`, not inlined) for the
reason M175 gives: the unary kernels reach it from one switch, and each
inlined copy of a slow path costs compile time and memory. float64 asinh,
acosh and atanh are unchanged (about 1 ulp); `m_asinh`, `m_acosh` and
`m_atanh` stay for any other callers.

## Checks

On the Intel HD 530 (Linux, Mesa; f87ae5a, built 31 Dec 14:38, the forced
build 14:45) and the AMD Radeon (Windows; the same code, built 14:08 and
14:14):

- every input in each function's domain (`tools/dev/cr32_check.py`, at
  most 2^22 inputs a dispatch): 0 wrong on both GPUs. mpmath decided the
  inputs where the float64 reference was too close to a rounding boundary
  to call: 3,250 for asinh, 1,480 for acosh and 254 for atanh;
- every input again with the slow path forced (the rounding test set to 1,
  at most 2^20 inputs a dispatch): 0 wrong on both;
- `test_cr32.py`'s new tests (a sample of 2^20, the edges of each branch,
  the special values, float16 and bfloat16) pass, also with the slow path
  forced, and the whole file passes;
- PyTorch's `test_unary_ufuncs.py -k "asinh or acosh or atanh"`: 820
  passed, 24 skipped (HD 530).

Fast-path failures over every input (a build whose slow path returns a
sentinel, HD 530): asinh 18,034 of 4,278,190,080 (4.2 in a million), acosh
8,235 of 1,073,741,824 (7.7), atanh 1,492 of 2,130,706,434 (0.7). The slow
path is rare enough that its cost does not show.

## Speed

TBD

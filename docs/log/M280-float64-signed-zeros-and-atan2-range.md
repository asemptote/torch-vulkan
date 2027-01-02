# M280: float64 signed zeros, subnormals and atan2's range

Fixes 1 and 2 of the float64 accuracy survey (M219, #54). Measured on the
Intel HD 530 (Mesa), against the CPU and the survey's references.

## What was wrong on main

- **atan, asinh and atanh at small x:**
  - NaN for subnormal x (asinh, atanh);
  - 0 at 1e-300 and at the least normal, where the answer is x;
  - +0 for -0.
- **atan2 at the ends of the range:**
  - atan2(max, max) = 0 and atan2(max, -max) = pi, where pi/4 and 3pi/4 are
    right;
  - atan2(+-2^-1074, +-2^-1074) = +-pi/2;
  - atan2(-tiny, x > 0) = +0, losing the sign;
  - 9e15 ulps at (3.9e158, 1.6e308).

  The GPU may divide as y (1/x). 1/x flushes to 0 for x near the largest
  float and overflows for subnormal x, so the quotient was 0 or inf.
- **lgamma and digamma at tiny x:** lgamma(2^-1074) went through the
  reflection formula, which loses sin(pi x) for subnormal x. digamma gave a
  non-finite result for subnormal x.

## Change

All in `_math64_ext.slang`:

- **atan, asinh and atanh:** return x itself below 2^-28, where
  x -+ x^3/3 (or x^3/6) rounds to x. That covers subnormals and keeps -0.
- **atan2:**
  - operands more than 2^60 apart in magnitude give +-pi/2, +-pi, or for
    x > 0 the correctly rounded quotient `m_div(y, x)`, since
    atan r = r - r^3/3 and r^2 < 2^-118;
  - otherwise both are scaled by the larger one's power of two (the new
    `scale2_64`, two exact steps), so the quotient is of numbers near 1.
- **lgamma below 2^-60:** -log|x|, the correctly rounded `log_cr64`. The
  term -gamma x is below half an ulp there.
- **digamma below 2^-60:** -1/x, with x scaled by 2^64 before the
  reciprocal and the result scaled back. That overflows to -+inf exactly
  where -1/x does.

## Results

`tests/python/test_math64_edges.py` (new): all six tests fail on main and
pass with the change.

Survey, with the change (10^7 random inputs per function, as in M219; vk's
worst error, then the share not correctly rounded):

| op | main | now | CPU |
|---|---|---|---|
| atan | 1.94 ulps, 11.9% | 1.94 ulps, 11.9% | 0.72 ulps, 1.7% |
| atan2 | 9e15 ulps, 18.2% | 2.69 ulps, 15.8% | 0.98 ulps, 1.2% |
| asinh | NaN, 46.7% | 1.3e8 ulps, 7.8% | 0.5 ulps, 0 |
| atanh | NaN, 61.7% | 6.7e7 ulps, 22.8% | 1.0 ulps, 0.04% |

The special values listed above are fixed; the new tests check each of
them. Among the survey's special inputs, the differences from the CPU it
still prints for these functions are of an ulp or two. lgamma(1) and lgamma(2)
still give 3.6e-15 instead of 0; that is fix 7 of the survey, not this one.

**What's left for asinh and atanh.** Once subnormals no longer give NaN,
the worst case is just above 2^-28: 1.3e8 ulps at x = -5.7e-9 (asinh) and
6.7e7 at 5.4e-9 (atanh). That is exactly the error of log(1 + x) with 1 + x
rounded, as if the correction in the internal `log1p64` (Goldberg's
log(u) x / (u - 1)) were lost on the GPU. The same code, run in float64 on
the CPU, is within an ulp. acosh near 1 (fix 3, 2.5e7 ulps) goes through
the same `log1p64` with an argument of the same size, so it is probably
the same cause rather than the GPU's sqrt, as M219 guessed. Both are left
for M282.

Tests on the HD 530: the repo's `test_elementwise.py`,
`test_complex_math.py` and the new file, 398 passed; PyTorch's
`test_unary_ufuncs.py -k "atan or asinh or atanh or lgamma or digamma"`,
1568 passed and 52 skipped; `test_binary_ufuncs.py -k atan2`, 166 passed.

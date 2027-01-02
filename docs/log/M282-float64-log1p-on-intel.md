# M282: float64 log1p on Intel's driver

Fix 3 of the float64 accuracy survey (M219, #54): acosh near 1 was off by
2.5e7 ulps. The cause is not acosh's formula or the GPU's sqrt, as M219
guessed, but the internal `log1p64` that acosh, asinh and atanh share. It
is specific to Intel's driver.

## What was wrong

`log1p64` was Goldberg's log1p: with u = 1 + x,
log1p(x) = log(u) x / (u - 1), or x itself where u rounds to 1. The
quotient corrects for the rounding of 1 + x. Without it the result is off
by up to half an ulp of 1, which is 1e8 ulps of a result near 1e-9.

On the Intel HD 530 (Mesa 26.0.8), every caller lost that correction near
0:

| function | worst, HD 530 | median | llvmpipe, same build |
|---|---|---|---|
| asinh, x in [4e-9, 1e-5] | 1.3e8 ulps | 1.5e6 | 3 ulps |
| atanh, same | 6.7e7 ulps | 7.0e5 | 3 ulps |
| acosh, x in 1 + [2^-52, 1e-11] | 2.5e7 ulps | 6.0e5 | 3 ulps |
| xlog1py(1, x) | 1.3e8 ulps | 1.4e6 | 3 ulps |

(4000 or 2000 inputs each, against mpmath.) Where 1 + x rounds to 1 it
returned 0 instead of x: logaddexp(-60, 0) gave 0 instead of 8.8e-27, and
PyTorch's `test_log1p_complex` failed on log1p(1e-19). `torch.log1p` itself
was right all along, as it uses the correctly rounded `log1p_cr64`
(M145). But `log1p64` also backs `m_log1p` for float64, so xlog1py, logaddexp,
logaddexp2, softplus and complex log1p had the same faults.

## Where it goes wrong

- **Not slangc.** In the SPIR-V, u = 1 + x, u - 1, x / (u - 1) and the test
  u == 1 are all present, and every operation is decorated NoContraction
  (`-fp-mode precise`).
- **The driver.** The same SPIR-V is right on llvmpipe and wrong on the HD
  530. The HD 530's results are exactly log(u), as if (u - 1) had been
  replaced by x, and 0 where u = 1, as if the test u == 1 had become
  x == 0. Both are rewrites that hold for real numbers, not for rounded
  ones, and that NoContraction should forbid.
- **Shape-dependent.** A diagnostic build returning the pieces
  ((u - 1) - x, x / (u - 1), log(u)) got them right, and log1p64 there too.
  Two other forms of the correction failed the same way in asinh and
  atanh: log(u) - ((u - 1) - x) / u, and a correctly rounded division of x
  by (u - 1).
- **A standalone repro.** A 30-line Slang shader with log1p64 behind its
  usual guards (NaN, inf, x <= -1, u == 1), run by a 100-line Vulkan
  program, gives 62 of 64 inputs wrong on the HD 530, by 2e5 to 6e15 ulps,
  and none on llvmpipe. Without the guards it is right, and so are
  hand-written GLSL versions with `precise`. It is kept outside the
  repository, for a possible Mesa report.

**The two-sums are not affected**, as far as their tests show.
`log1p_cr64` starts with the two-sum of 1 and x, and it is correctly
rounded on the HD 530 (10^7 survey inputs, and the tests here). A two-sum
also survives this particular rewrite: if (1 + x) - 1 becomes x, its error
term (1 - (s - x)) + (x - x) is still the rounding error of 1 + x. So no
source-wide change is called for beyond the NoContraction already there.

## Change

`log1p64` in `_math64_ext.slang` keeps Goldberg's formula but takes u - 1
from u's bits, where no floating-point rewrite can reach it:

- For u in [1, 2) (exponent field 0x3ff), u - 1 = m 2^-52, with m the
  fraction bits. For u in [1/2, 1) (0x3fe), u - 1 = (m - 2^52) 2^-53. Both
  are exact, as the subtraction is (Sterbenz).
- The exit for u = 1 tests that value (d = 0) rather than u == 1.
- Outside [1/2, 2) it returns log(u): there 1 + x is exact (below 1/2) or
  its rounding moves log(u) by less than an ulp (above 2). That also
  drops the quotient where it went wrong on its own: for u near the
  largest float the GPU's 1 / (u - 1) is subnormal and flushed, so
  xlog1py(-1, 1e308) gave -0 instead of -709.
- log64 is called once, on a selected correction factor. A version with
  an early `return log64(u)` for the outer range ran 30% slower than this
  on the HD 530 (two inlined copies of log64).

**Alternative measured and not taken:** `log1p64` returning `log1p_cr64`.
It is correctly rounded and right on the HD 530, but 4 to 6 times slower
there: asinh of 2^22 float64 went from 15 to 82 ms, xlog1py from 11 to
69 ms. Taking u - 1 from the bits costs about 10% (below).

## Results

On the HD 530, 4000 inputs each near where log1p64's argument is small
(as in the table above):

| function | worst, main | worst, now | llvmpipe, now |
|---|---|---|---|
| asinh | 1.3e8 ulps | 3 ulps | 3 ulps |
| atanh | 6.7e7 ulps | 3 ulps | 3 ulps |
| acosh | 2.5e7 ulps | 4 ulps | 3 ulps |

Survey inputs (10^7 per function, M219), HD 530:

| function | worst, main | worst, now | not correctly rounded, main | now |
|---|---|---|---|---|
| acosh | 2.5e7 ulps | 4.57 ulps | 29% | 21.7% |
| asinh | 1.3e8 ulps (with M280) | 4.42 ulps | 7.8% (with M280) | 7.9% |
| atanh | 6.7e7 ulps (with M280) | 4.48 ulps | 22.8% (with M280) | 14.7% |

The "with M280" entries are from M280's survey (PR #362), which fixed the
NaN for subnormal x in asinh and atanh by returning x below 2^-28. This
branch is off main, without M280, and its survey has no NaN either: those
NaN came from the same fault (the u == 1 exit not taken), and log1p64 now
returns x there. The -0 cases are still M280's.

Special values: logaddexp(a, b) with b far below a (the 8 cases on main
that gave 0 or b itself instead of e^(b - a)), and xlog1py at tiny and
huge arguments (36 cases on main), now all match the CPU. logaddexp2 still
differs at one point, (-1, -1): vk gives 0, which is right, and the CPU
-4.8e-17. Complex log1p still differs from the CPU for huge |z| (60
cases, overflowing to -inf); that is fix 5 of M219, not this one.

Time for 2^22 float64 arguments, HD 530, median of 10, alternating builds:

| op | main | now | log1p_cr64 instead |
|---|---|---|---|
| asinh | 15.3 ms | 16.9 ms | 82.1 ms |
| atanh | 24.0 ms | 27.0 ms | 127.1 ms |
| acosh | 25.9 ms | 27.3 ms | 100.3 ms |
| xlog1py | 11.3 ms | 12.7 ms | 68.6 ms |

Tests on the HD 530: the new file fails 7 of 8 on main and passes 8 of 8
with the change, on the HD 530 and on llvmpipe. The repo's
`test_elementwise.py`, `test_complex_math.py` and the new file: 400
passed. PyTorch's `test_unary_ufuncs.py -k "asinh or atanh or acosh or
log1p or softplus"`: 1194 passed, 32 skipped; on main
`test_log1p_complex` fails (log1p(1e-19 + 0j) gave 0). PyTorch's
`test_binary_ufuncs.py -k "xlog1py or logaddexp"`: 320 passed, 84
skipped.

## Tests

`tests/python/test_math64_log1p.py`, against mpmath: asinh and atanh at
|x| in [4e-9, 1e-3], acosh at 1 + [2^-52, 1e-4], xlog1py(1, x) there and
at |x| in [1e-300, 1e-16] (where 1 + x rounds to 1) and over
(-1, -1/2] and [1, 1.6e308] (outside [1/2, 2)), and logaddexp with the
smaller operand 8 to 80 below, all within 4 ulps; the real part of complex
log1p at small z within 1e-14 relative.

# Correctly rounded float64 pow, and the slow paths as loops (M288)

Issue #391 (fix 6 of the float64 survey, M219). float64 `torch.pow` was
`exp64(y log64(x))` with an fma correction, and repeated squaring for
integer exponents. Both lose accuracy in proportion to |y ln x|: on the
survey's inputs the worst result was 1,759 ulps off (x = 0.99901,
y = -682137.5), 77% of results were not correctly rounded and 68% were
more than an ulp off. pow(2, 0.5) and pow(3, 0.5) were an ulp off, and
pow(max, -1) underflowed to 0 where the CPU gives 5.6e-309.

## Change (`shaders/_cr64.slang`, `_fmath.slang`)

- `pow_cr64(x, y)` for finite x > 0 and finite y != 0: e^(y ln x) on the
  correctly rounded exp and log of M144.
  - ln x as a double-double from `cr64_ln`'s fast path (about 2^-78
    relative), and t = y ln x as a double-double (y ln x.hi exact by
    fma). For |t| <= 745, t is within 2^-68 absolute, so e^t is within
    about 2^-67 relative.
  - e^t from t.hi, reduced as `exp_cr64` reduces x, with t.lo added to r,
    then M144's tail (2^(k/4096) (1 + q)). Rounding test at 2^-64.
  - Slow path: ln x as a triple-double, t = y ln x as a triple, and
    M144's triple-double exp tail (`pow_cr64_slow`).
  - Overflow and underflow by t (above 709.79 and below -745.2, where the
    result is inf or under half the smallest subnormal), and |y| > 2^70
    decided by whether x > 1. x = 1 (and (-1)^y for even y) returns 1.
- `m_pow` for float64 keeps its special cases (x = 0, inf, NaN, negative
  x with an integer y) and sends everything else to `pow_cr64`; the
  squaring path and the `log64`/`exp64` path are gone. float32 is
  unchanged.
- **The slow paths' loops stay loops.** The first build ran pow 8 times
  slower than before on the Intel HD 530 (155 against 19.6 ms): the fast
  path alone took 36 ms, and the slow path's unrolled series (20 terms of
  triple- and double-double Horner in `cr64_log1p_slow`, `cr64_exp_w`)
  slowed the whole kernel, though it runs for about 1 value in 1,000.
  `[ForceUnroll]` on those loops and on `cr64_expm1_slow`'s became
  `[loop]`: same operations in the same order, so the same bits. That
  also sped up every float64 function with those slow paths (below).
  `erf_cr64`'s loops are its fast path and stay unrolled (rolled, erf was
  7% slower).

## Checks

pow against mpmath (200 bits) on 500,000 inputs as M219's (random bases
with y in [-3, 3], bases in [0, 10] with y in [-60, 60], bases within 1e-3
of 1 with |y| up to 1e6, negative bases with integer y, integer y in
[-64, 64]):

| | before | after | CPU |
|---|--:|--:|--:|
| worst | 1,759 ulps | 0.5 ulp | 0.74 ulp |
| not correctly rounded | 77.1% | 0 | 1.45% |
| over 1 ulp | 68.2% | 0 | 0 |
| bitwise equal to the CPU | 22.9% | 98.5% | |

The same 500,000 inputs on the HD 530 and 200,000 on the AMD Radeon 680M
(Windows): worst 0.5 ulp and none wrong on both; the 680M's vk results
match the CPU's bitwise on 98.5%.

Special values (all pairs of M219's 18 values): 2 of 324 differ from the
CPU, against 10 before. pow(0.5, 0.5) and pow(max, 0.5): vk gives the
correctly rounded value, 0.7071067811865476 and 1.3407807929942596e154,
and the CPU is an ulp off.

Tests on the HD 530: the maths, CPU-rounding, element-wise, float64
correctly rounded and complex maths tests, 536 passed; PyTorch's
`test_binary_ufuncs.py -k pow`: 767 passed, 27 skipped, 15 expected
failures, with 3 tests left out that fail on main too (complex half pow
isn't implemented, and a CPU-tensor-to-vk-scalar case); `test_unary_ufuncs.py`
for float64 log, exp, sinh, cosh, tanh and expm1: 640 passed, 7 skipped.

## Speed

2^22 float64 values on the HD 530, median ms of 11, each build in its own
process, two runs alternated with main's build:

| | before | after |
|---|--:|--:|
| copy (for scale) | 4.7-5.2 | 2.8-4.0 |
| pow, x in (0.01, 100), y in (-20, 20) | 19.6 | 80.0 |
| log | 54.5 | 20.7 |
| log2 | 60.2 | 24.4 |
| log1p | 67.4 | 29.5 |
| exp | 22.9 | 17.6 |
| expm1 | 30.2 | 23.7 |
| sinh | 42.8 | 32.9 |
| tanh | 35.0 | 29.5 |
| erf | 44.3 | 44.3 |

pow is 4 times slower there, for correct rounding; the fast path alone
ran in 36 ms, so about 44 ms is still the slow path's presence in the
kernel. Moving it into a `[noinline]` function made no difference (the
driver inlines it anyway), nor did a rounding bound scaled by |t| (2%).

On the 680M (2^22 float64 values, one process per build, two runs
alternated), pow went from 4.6-4.8 ms to 14.2 ms, 3 times slower; log (6.5
against 6.6 ms), exp, expm1, sinh, tanh and erf didn't move: the AMD
compiler wasn't slowed by the unrolled slow paths.

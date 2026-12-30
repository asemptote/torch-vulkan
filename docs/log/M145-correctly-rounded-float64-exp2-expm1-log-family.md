# Correctly rounded float64 exp2, expm1, log2, log10 and log1p (M145)

Issue #54, after M144 (float64 exp and log). The rest of the float64 exp and
log family is now correctly rounded too, by default, as the maintainer
decided for float64 as well as float32. They reuse M144's pieces in
`shaders/_cr64.slang`: the reduction, tables and fast and slow paths of exp
(now `cr64_exp_reduce`, `cr64_exp_tail` and `cr64_exp_tail_slow`), and the
two-step ln (`cr64_ln`). The old functions (`exp2_64`, `expm1_64`,
`log2_64`, `log10_64`, `log1p64`) stay in `_math64.slang` and
`_math64_ext.slang`; going back is a one-line change per function to the
`m_*_cr` definitions in `_fmath.slang`'s float64 section.

## Method

- **exp2**: x = k/4096 + r', r' exact (|r'| <= 2^-13), and 2^x =
  2^(k/4096) e^(r' ln 2), with r' ln 2 as a double-double (a triple on the
  slow path) going into exp's tail. Integers give exact powers of 2: there
  r' = 0, and Ziv's test passes on the exact value. x >= 1024 gives inf,
  x <= -1075 gives 0 (2^-1075 is half of 2^-1074, and ties go to even).
- **expm1**: exp's reduction, then e^x - 1 = 2^e (T (1 + q) - 2^-e), with
  T - 2^-e an exact two-sum, as M143 does for float32. Here q must be
  accurate relative to itself, not only next to 1, so r^2/2 is a
  double-double (one Dekker product) and the rest of the series is in double.
  The result is rounded before the scaling by 2^e (as two normal factors),
  which is exact because it is never subnormal. x < -37.5 gives -1 and
  |x| < 2^-54 gives x. The slow path takes the series on x itself in
  triple-double for |x| < 2^-10, where T e^r - 1 has too little accuracy
  relative to a small result.
- **log1p**: 1 + x = a + b exactly, ln(a + b) = ln a + ln(1 + d), d = b/a
  (|d| <= 2^-53) as a double-double, ln(1 + d) = d - d^2/2; ln a is M144's.
  One fast path for every x (M143's reason: no divergence). The slow path
  takes the series on x itself for |x| < 2^-7.
- **log2, log10**: ln x times 1/ln 2 or 1/ln 10, a double-double product on
  the fast path and a triple one on the slow path. Exact results (log2 of a
  power of 2, log10 of 10^k) pass Ziv's test on the exact value.

## Checks

`tools/dev/cr64_check.py` covers all seven functions: random samples against
mpmath at 200 bits, over each function's range by value and by bit pattern,
plus the regions near the special cases.

- 10^6 random inputs for each of the seven functions (after the final
  changes; 2 x 10^6 each for the five new ones on an earlier build): 0
  wrong.
- Every input forced down the slow path (the rounding-test bounds set to 1
  in a local build), 4 x 10^5 per function: 0 wrong. This found one bug on
  the way: expm1's slow path for |x| < 2^-10 scaled its result by 2^e as the
  fast path does, which halved it for small negative x (k = -1).

`tests/python/test_cr64.py` adds the five functions' samples and edges
(overflow and underflow limits, -37.5 for expm1, near -1 for log1p, powers
of 2 and 10 for log2 and log10). It is float64-only, like M144's. The
special-value test now compares finite results with mpmath, not the CPU:
the CPU's float64 `log1p(-2^-1074)` is 0, not -2^-1074. It also ignores the
sign of a NaN.

## Speed

2^22 float64 elements on the AMD Radeon (Windows), ms, best of three
alternations of the two builds (each best of 8 rounds of 5). Float64 runs
at a small fraction of float32's rate on this GPU, so the double-double
arithmetic shows (a multiply, bound by memory, takes about 1.0 ms).

| | exp | exp2 | expm1 | log | log2 | log10 | log1p |
|---|--:|--:|--:|--:|--:|--:|--:|
| old (`_math64`) | 1.88 | 1.74 | 2.78 | 2.19 | 2.09 | 2.23 | 2.76 |
| correctly rounded | 4.56 | 4.68 | 6.41 | 5.80 | 6.63 | 6.66 | 8.49 |

(exp and log are M144's, for comparison.) Two final additions are the
one-two-sum `dd_add_quick` rather than `dd_add`, since their terms cancel
by at most a factor of about 3 (expm1's T - 2^-e and T q) or 2 (log1p's
ln a and d): expm1 7.05 to 6.41 ms.

The first use of each function compiles its pipeline: 0.8 to 1.6 s on this
GPU, with the tables as `static` arrays (M146). One reduction step for ln
in place of M144's two (no 257-entry second table, a longer series) also
compiled fast but ran 6 to 8% slower, so ln keeps both steps.

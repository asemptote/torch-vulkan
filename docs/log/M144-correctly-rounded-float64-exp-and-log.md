# Correctly rounded float64 exp and log (M144)

Issue #54, after the float32 functions (M141 to M143). `torch.exp` and
`torch.log` on float64 now return the correctly rounded result. Before, they
were range reduction plus a Taylor or atanh series (`exp64`, `log64` in
`_math64.slang`), within about 1.1 to 1.3 ulp. On 20,000 samples each, those
were not correctly rounded for 10.3% of exp's inputs and 0.03% of log's; the
CPU's (MKL's) were not for 0.5% and 0%, and differed from vk's for 10.2% and
0.03%. Item 2 of #54, pinning CI's CPU reference, was already done
(`ATEN_CPU_CAPABILITY=avx2` and `MKL_CBWR=AVX2` in `ci.yml`, M69).

## Method (`shaders/_cr64.slang`)

The same structure as the float32 functions, one level up: a fast path in
double-double arithmetic, Ziv's rounding test, and a slow path in
triple-double arithmetic for the inputs the test cannot decide. No FMA
(Dekker's products, as for float32: `-fp-mode precise` keeps them intact,
and Vulkan's float64 addition and multiplication are correctly rounded).
The constants are `tools/dev/cr64_tables.py`'s, written as bit patterns.

- **exp**: x = k ln2/4096 + r, |r| <= ln2/8192 (2^-13.5), with ln2/4096 in
  four parts (the first two with 30 bits, so k C1 and k C2 are exact for
  |k| < 2^23). 2^(k/4096) = 2^e 2^(j1/64) 2^(j2/4096) from two tables of 64
  entries, multiplied as double-doubles. e^r - 1 = r + p with
  p = r^2/2 + ... + r^5/120 in plain double: p < 2^-28, so its rounding is
  under 2^-80. The result T + T q is rounded with Ziv's test at 2^-74 (the
  error is under 2^-78); subnormal results are rounded on their own grid,
  as in M141.
- **log**: x = m 2^e, m in [0.75, 1.5). Two steps of reduction: c1 ~ 1/m
  from m's top 7 bits, z1 = m c1 - 1 (exact, |z1| < 2^-7), then c2 ~ 1/(1 + z1)
  from z1's bin of width 2^-14, 1 + z = (1 + z1) c2 (exact, |z| < 2^-14.9).
  c1 and c2 have 26 significant bits, so each product needs only one operand
  split. ln x = e ln 2 - ln c1 - ln c2 + ln(1 + z), and with |z| that small,
  ln(1 + z) = z - z^2/2 + z^3 (1/3 - z/4 + z^2/5 - z^3/6) needs only z^2/2 as
  a double-double. Near 1, c1 = c2 = 1 and e = 0, so ln x = ln(1 + z) alone,
  accurate relative to itself (as M143 did for float32). Rounding test at
  2^-72 relative.
- **Slow paths**: e^r to 1/9! and ln(1 + z) to z^21, with the low-order
  coefficients in triple-double, and the reductions redone as triples
  (about 2^-135). Rounding of a triple to the nearest double, ties
  included, as `cr32_round3`.

The first version used one table of 64 for each function, as float32 does
(|r| < 0.0055, |z| < 2^-7), with double-double series. It took 6.4 ms (exp)
and 10.2 ms (log) on the timing below; the second reduction step, the short
series and the 26-bit table values brought them to 4.6 and 5.9 ms. Removing
the slow paths altogether changed neither (6.32 against 6.39 ms for exp): the
cost is the fast path's float64 arithmetic, which this GPU runs at 1/16 of
the float32 rate, not register pressure from the slow path.

## Checks

Float64's inputs cannot all be checked, so `tools/dev/cr64_check.py` checks
random samples against mpmath at 200 bits (rounded once, subnormals on their
own grid): even over the bit patterns (every exponent alike) and over
values, plus the regions near the special cases (tiny |x|, the overflow and
underflow limits, subnormal results and inputs, x near 1).

| check | exp | log |
|---|--:|--:|
| random samples (two seeds of 10^6) | 0 wrong of 2,000,000 | 0 wrong of 2,000,000 |
| samples with the slow path forced for every input | 0 wrong of 400,000 | 0 wrong of 400,000 |

The forced run sets the rounding test's bound to 1 (every input fails it),
so the slow path, which real inputs reach about once in 2^19 (log) to 2^21
(exp), is checked on as many inputs as the fast one. `tests/python/test_cr64.py` checks 20,000 samples
per function plus the edges: the overflow and underflow limits, the
normal/subnormal boundary, and inputs whose e^x lies within 2^-106 of a
rounding boundary next to 1 (x = 2^-53 - 2^-106, for example), which only the
slow path decides.

## Speed

2^22 float64 elements on the AMD Radeon (Windows), ms, best of 8 rounds of 5
launches, the builds alternated in the same session:

| op | before | after |
|---|--:|--:|
| x * 2 (reference) | 1.04 | 1.07 |
| exp (-700 to 700) | 1.87 | 4.65 |
| log (e^-700 to e^700) | 2.20 | 5.88 |

These are now compute-bound at 2.5 and 2.7 times the old functions' time.
The old functions stay in `_math64.slang` (`exp64`, `log64`); going back is a
one-line change to `m_exp_cr` and `m_log_cr` in `_fmath.slang`'s float64
section. The float64 versions of SiLU, mish, softplus and logit go through the
same functions.

# Correctly rounded float64 erf (M210)

Issue #54, after M149 (float32 erf) and M144, M145 and M148 (float64's exp,
log and hyperbolic families). `torch.erf` on float64 now returns the
correctly rounded result for every input. It was a power series below 2.5
and 1 - erfc above (a continued fraction), not correctly rounded.

## Method (`shaders/_cr64.slang`)

M149's method in double-double and triple-double: a Taylor series about the
nearest i/8, from a table. `erf_cr64(x)`, for a = |x| (erf is odd):

- a > 5.9215871957945065 (0x4017afb48dc96626, the largest double with erf
  below 1 - 2^-54, the midpoint under 1): 1.
- a < 2^-27: erf a = (2/sqrt(pi)) a (1 - a^2/3 + a^4/10 - ...), with a
  written as m 2^e (a subnormal a scaled by 2^53 first, exactly) so that
  the product keeps its precision down to the subnormal results and rounds
  with e's exponent (M144's `cr64_round`). The fast path stops at a^2/3
  (a^4/10 is under 2^-108 of the result), the slow path adds a^4/10.
- Otherwise the series about c = i/8, i = (a 16 + 1) / 2 <= 47, in
  t = a - c (exact, |t| <= 1/16). Its coefficients are
  f_0 = erf c and f_k = (2/sqrt(pi)) (-1)^(k-1) H_(k-1)(c) e^(-c^2) / k!,
  and term k is under 2^-(5.5 k) of the result or so (2^-35 at k = 8, 2^-83
  at 17, 2^-141 at 27, over every interval). The table `CR64_ERF` has 48
  rows of 53 doubles: f_0..f_7 as triples, f_8..f_17 as pairs and f_18..f_26
  as single doubles (2,544 entries, `tools/dev/cr64_tables.py`).
  - The fast path is Horner's rule in doubles for k = 16 down to 8 (the
    pairs' leading parts), then in double-double for k = 7 down to 0: about
    2^-82 relative, mostly the truncation. M144's rounding test (2^-74)
    decides it.
  - The slow path takes every coefficient, in doubles for k = 26 down to 18,
    double-double for 17 down to 8 and triple-double for 7 down to 0: about
    2^-139, rounded as exact (`cr64_round3`). Its loops are left as loops
    (see "First use"); the fast path's are unrolled.

`unary_op`'s erf and the exact gelu call it through `m_erf_cr`, which is
`[noinline]` like the other float64 wrappers (M175). erf's backward and
`_special.slang` keep the old erf (`m_erf`); float64 erfc is unchanged.

## Checks

With 3bbf660's shaders (merging main afterwards changed none of erf's
code):

- `tools/dev/cr64_check.py erf` (mpmath at 200 bits): 2 x 10^6 samples, two
  seeds (by value over (-6.5, 6.5), by magnitude from 2^-1074, around 2^-27
  and the first intervals, and where erf reaches 1), 0 wrong on the AMD
  Radeon (Windows) and 0 wrong on the Intel HD 530 (Linux, Mesa; a43c013,
  built 31 Dec 05:41, run under the lab's shared lock). A dispatch of
  2 x 10^6 takes milliseconds on either GPU, far under the 0.5 s limit.
- Every input forced down the slow path (both rounding-test bounds set to 1
  in a local build): 4 x 10^5 samples, 0 wrong, and `test_cr64.py -k erf`
  passes.
- `tests/python/test_cr64.py` adds 20,000 samples and the edges: 2^-27 and
  its neighbours, the interval edges at 1/16 and 3/16, 5.9375, the largest x
  with erf x below 1 and the next double, subnormals, the smallest normal,
  1e-300 and the largest double, either sign. It passes on both GPUs, with
  `test_math.py` and `test_cpu_rounding.py`'s erf and gelu tests (the exact
  gelu is the CPU's formula over vk's erf, so it follows bit for bit).
  After merging main, `test_cr64`, `cr32`, `cpu_rounding`, `math`,
  `elementwise`, `fusion` and `nn` give 1075 passed, 184 skipped on AMD.

## Speed and first use

2^22 float64 elements on the AMD Radeon, ms, the median of 25 rounds of 10,
three alternating runs (each run's median agreed to 0.05 ms); a multiply
takes 1.06:

| | erf, x uniform in (-4, 4) | erf, x ~ N(0, 1) | gelu, x ~ N(0, 1) |
|---|--:|--:|--:|
| main | 51.5 | 30.9 | 19.2 |
| correctly rounded | 15.1 | 15.1 | 15.2 |
| every input on the slow path | 71.1 | 71.1 | 71.3 |

The old erf summed a power series times e^(-x^2) below 2.5 (dozens of
terms near 2.5, each with a division) and used 1 - erfc above, by a
continued fraction of 24 to 45 terms, so its time depended on x; the new
one is a fixed 17-term polynomial at every x.

## First use

The float64 unary module grows from 1.07 to 1.24 MB of SPIR-V (erf's body
and the table). First use with the disk cache off and a module the driver
had not seen (a constant changed in each build), after the device is up, s:

| float64 | abs | erf | exp | tanh | log |
|---|--:|--:|--:|--:|--:|
| main | 1.7 | 0.7 | 1.8 | 1.6 | 0.8 |
| correctly rounded | 1.2-1.3 | 2.1 | 1.3 | 1.4 | 0.7-0.8 |

(two builds for the second row.) erf's pipeline is the largest of the
module's now, like tanh's in M148. With the slow path unrolled as well it
was 2.7 s and the module 1.30 MB; as loops, the slow path runs at the same
speed (71.1 ms above).


Leaving the fast path's loops rolled too was tried afterwards and is not
done: it gains nothing measurable. Builds A (the double-double loop,
k = 7..0, rolled) and B (both of the fast path's loops rolled) against
the unrolled loops above:

| | unrolled | A | B |
|---|--:|--:|--:|
| Intel HD 530: erf's first use, s | 1.59 | 1.61 | 1.55 |
| Intel HD 530: erf, 2^20, ms | 11.01 | 10.92 | 10.92 |
| AMD Radeon: erf, 2^22, ms (three rounds) | 15.01-15.03 | 15.03-15.06 | 15.05-15.06 |

(AMD: medians of 15 rounds of 10, the builds alternated in each round,
with no builds and under 2% CPU load on the machine at the start.)

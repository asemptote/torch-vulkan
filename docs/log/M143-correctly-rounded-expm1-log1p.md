# Correctly rounded float32 expm1 and log1p (M143)

Issue #54, after M141 (exp, log) and M142 (exp2, log2, log10).
`torch.expm1` and `torch.log1p` on float32 (and float16 and bfloat16, through
float32) now return the correctly rounded result for every input. They were
Cephes-style approximations of about 1 ulp. The activations written as the
CPU's formulas around them (softplus and mish's log1p(e^x), elu's e^x - 1)
use the same functions, so that they stay the CPU's formulas over vk's own
ops (M69).

## Method (`shaders/_cr32.slang`)

- **log1p**: |x| < 2^-25 gives x (x - x^2/2 rounds to it). Otherwise
  1 + x = a + b exactly (a two-sum) and ln(a + b) = ln a + ln(1 + d),
  d = b / a (|d| <= 2^-24) as a double-float from Dekker's product, and
  ln(1 + d) = d - d^2/2. ln a is M141's, now `cr32_ln(a, slow)`, which
  `log_cr32` shares. Above 2^60 the second part of d is dropped (|d| < 2^-60,
  and the split in Dekker's product would overflow). The fast path is the
  same for every x; the slow path takes the series on x itself for
  |x| < 2^-6, where d - d^2/2 is not accurate enough relative to the result.
- **expm1**: |x| < 2^-25 gives x; x < -17.5 gives -1 (e^x < 2^-25); x above
  exp's overflow threshold gives inf. Otherwise exp's reduction
  x = k ln2/64 + r, and e^x - 1 = 2^e (T (1 + q) - 2^-e), T = 2^(j/64) from
  the table as three floats: T - 2^-e by a two-sum is exact, so the
  cancellation near 0 costs nothing (for k = 0 the result is q itself), and
  the remaining terms are small next to the result. The result is rounded
  before the scaling by 2^e (as two normal factors), which is exact because
  it is never subnormal. q = e^r - 1 is r + r^2 (1/2 + r/6 + r^2 v) with r/6
  as a double-float: exp's q rounds r/6 to a float, about 2^-41 relative to
  q for |r| near 0.0054, which is fine next to e^r but not when the result
  is as small as r. The slow path takes the series on x itself (triple-float)
  for |x| < 2^-5.

Both use the same rounding test (2^-42) and triple-float slow paths as M141.

**One fast path for all x.** The first version had a separate fast path for
small |x| (the series on x itself). On a GPU a wave of 32 or 64 lanes runs
both branches when its inputs straddle the threshold, and an activation's
inputs often do: with N(0, 1) inputs, 55% of 32-lane waves and 80% of
64-lane waves have a lane under 2^-5. So the mixed case is the one that
counts. Making the fast paths branch-free took expm1 on mixed small inputs
from 4.70 to 3.07 ms and log1p from 6.48 to 4.73 ms (table below).

**ln near 1 without a branch.** M141's ln had a branch for |x - 1| < 2^-6,
where e ln 2 - ln c + ln(1 + z) cancels. The table's two bins either side of
1 (i = 0 and 127) now take c = 1 instead of 1 / (the bin's centre), so there
e = 0, ln c = 0 and ln x = ln(1 + z) on the exact z = x - 1 (|z| < 2^-7), which
is accurate relative to itself; in the next bins out the cancellation is at
most a factor of about 2. That removes the branch from log, log2, log10 and
log1p alike.

## Checks

`tools/dev/cr32_check.py` now covers expm1 and log1p, and was run over every
float32 input of all seven functions (AMD Radeon, Windows), since the shared
ln and e^r and the table change touch the other five too. expm1, log1p and
the logs were checked on the final version, exp and exp2 on the first (their
code has not changed since):

| function | inputs | wrong | decided by mpmath |
|---|---|--:|--:|
| expm1 | all 2^32 | 0 | 744 |
| log1p | x > -1 | 0 | 2089 |
| exp | all 2^32 | 0 | 730 |
| exp2 | all 2^32 | 0 | 803 |
| log | x > 0 | 0 | 2882 |
| log2 | x > 0 | 0 | 3593 |
| log10 | x > 0 | 0 | 2878 |

"Decided by mpmath" counts the inputs where float64 alone could not tell the
correct rounding, so the checker asked mpmath at 200 bits.

`tests/python/test_cr32.py` adds both functions to its sampled and edge-case
tests. The special-value test now compares against float64 rounded once to
float32: the CPU's float32 `log1p(2^-149)` is 0, which is wrong (the answer
is 2^-149), and vk's is right.

## Speed

2^24 float32 elements on the AMD Radeon (Windows), ms, best of 8 rounds of 10
launches, the builds alternated in the same session. "Before" is main before
this change (Cephes-style expm1 and log1p; exp and log already correctly
rounded, M141 and M142); "first version" had the separate small-|x| fast
paths.

| op (inputs) | before | first version | this change |
|---|--:|--:|--:|
| x * 2 (reference) | 2.20 | 2.17 | 2.19 |
| expm1 (-10 to 10) | 2.20 | 3.08 | 3.07 |
| expm1 (-0.1 to 0.1) | 2.19 | 4.70 | 3.13 |
| log1p (-0.5 to 99.5) | 2.66 | 4.62 | 4.63 |
| log1p (-0.1 to 0.1) | 2.67 | 6.48 | 4.74 |
| elu (-10 to 10) | 2.28 | 3.10 | 3.21 |
| softplus (-10 to 10) | 5.26 | 9.43 | 7.54 |
| mish (-10 to 10) | 5.76 | 9.70 | 7.91 |
| log (0 to 100) | 3.88 | | 3.81 |
| log2 (0 to 100) | 4.17 | | 4.15 |
| log10 (0 to 100) | 4.17 | | 4.10 |

x * 2 is the memory-bound floor. The correctly rounded versions cost about
0.9 ms (expm1) and 2 ms (log1p) more per 2^24 elements than before, and
softplus and mish, which call both exp and log1p, about 2.2 ms.
Taking the near-1 branch out of ln left log, log2 and log10 as they were.

The old functions stay in `_fmath.slang` (`m_expm1`, `m_log1p`); going back
is a one-line change to `m_expm1_cr` and `m_log1p_cr`, as for M141 and M142.

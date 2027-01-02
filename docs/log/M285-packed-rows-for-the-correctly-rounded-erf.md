# The correctly rounded float32 erf's fast path from packed rows (M285)

Issue #54, step 2 of the activation proposal, after M284 (exp). `erf_cr32`
and `erfc_cr32` are the `torch.erf` and `torch.erfc` ops on float32 (and
float16 and bfloat16 through float32). Their fast path is a Taylor series
at the nearest i/8 (M149): f_10..f_6 in float, f_5..f_0 in double-float,
against a rounding test at 2^-42. On the Intel HD 530 erf took 61 ms over
2^24 values, ten times a copy, and erfc 77 ms.

## Where the time went

Two measurements on the HD 530 (2^24 float32 values, N(0, 9)):

- Cheaper double-float steps (below) alone: no change (61.2 ms).
- The same code with the row index fixed at 0, so that the compiler folds
  the table loads into constants: 19.1 ms.

So about 42 ms of the 61 were the table loads: 17 scalar loads per value
(six hi/lo pairs and five floats) from `CR32_ERF`, a 33-float row per i,
with addresses that differ between lanes.

## Method (`shaders/_cr32.slang`, `tools/dev/cr32_tables.py`)

- A second table, `CR32_ERF4` (109 rows, 5 `uint4` each, 8.7 KB): a row
  holds the fast path's f_0..f_5 as hi, lo pairs, then f_6..f_10 as
  floats, then three zeros. The fast path reads its row as 5 vector loads
  instead of 17 scalar ones. The rows start on 16-byte boundaries, as
  `uint4` elements are.
- The double-float steps of the series use a float t: y t as one exact
  product plus y's low part times t (`ff_mul_f`), and the sum as Dekker's
  add without the exact sum of the low parts (`ff_add_fast`). Its error
  bound is 2^-47 of |a| + |b| rather than of |a + b|; in this series each
  sum is dominated by the coefficient or damped by later powers of t, so
  the result still passes the rounding test at 2^-42 as often.
- The slow path (about 2^-70) is unchanged and still reads `CR32_ERF`.

## Checks

Every float32 input against the correctly rounded result
(`tools/dev/cr32_check.py erf` and `erfc`) on the HD 530: 0 wrong for erf
(3,884 decided by mpmath) and 0 wrong for erfc (692).

The same on the AMD Radeon 680M: 0 wrong for erf (3,884) and for erfc
(692). Tests (`test_cr32.py`, `test_math.py`, `test_cpu_rounding.py`,
`test_elementwise.py`, `test_fusion.py`): 687 passed on the HD 530; 684
passed, 3 skipped on the 680M.

## Speed

Over 2^24 float32 values (N(0, 9)), median ms of 11, two runs alternated
with the cheaper double-float steps alone ("before"; the same speed as
main):

| HD 530 | before | after |
|---|--:|--:|
| copy (for scale) | 5.9-6.0 | 5.8-6.0 |
| erf | 61.2 | 22.9-23.0 (2.7x faster) |
| erfc | 77.2 | 42.8 (1.8x faster) |

On the 680M, five runs each alternated in fresh processes (its times move
by up to 2x between runs of the same build), median and range in ms:

| 680M | before | after |
|---|--:|--:|
| copy (for scale) | 2.2-2.4 | 2.2-2.3 |
| erf | 7.1 (5.0-8.0) | 6.1 (4.3-6.6) |
| erfc | 7.7 (7.5-8.4) | 7.3 (6.7-10.6) |

The vector loads cost the 680M nothing measurable; the gain there is
within its noise.

erfc stays slower than erf: above 0.5 it also forms e^(-x^2) with the old
exp tail (`cr32_exp_tail`, not M284's), which is the next thing to move.

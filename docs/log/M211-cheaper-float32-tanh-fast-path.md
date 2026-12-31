# A cheaper fast path for float32 tanh (M211)

Issue #54, after M147 (correctly rounded float32 sinh, cosh and tanh). Once
correctly rounded tanh became the default, an eager `tanh(x) * w` on the
AMD Radeon went from 4.57 to 5.98 ms and its fused form from 3.78 to
4.19 ms. tanh x = u / (u + 2), u = e^2|x| - 1, and its fast path computed
u to about 2^-47 (expm1's fast path) and the quotient to about 2^-45
against a rounding test at 2^-42: more than the test needed.

## Method (`shaders/_cr32.slang`)

The fast path now aims at what its rounding test needs, and the test is
looser; the slow path (triple-float, M147) is unchanged, so every input is
still correctly rounded.

- u by `cr32_tanh_u`: expm1's fast path (`cr32_expm1_ff`) with exp's q
  (`cr32_exp_q`, r/6 rounded to a float) in place of expm1's (r/6 as a
  double-float). q = e^r - 1 is then about 2^-41.5 relative to itself for
  |r| near ln2/128, which matters where u is q itself (|2x| < ln2/128) and
  is smaller elsewhere.
- The quotient by `ff_div1`: the reciprocal of the divisor's leading float,
  one correction from the exact residual, the correction kept as the low
  part (ff_div's second correction dropped): about 2^-42.4 relative with a
  reciprocal 2.5 ulps off, as Vulkan allows.
- A float32 emulation of the new path (round-to-nearest float32 operations,
  Dekker products from float64, the reciprocal exact or perturbed by
  +-2.5 ulps) over 200,000 inputs across the range and 150,000 more where
  the error peaks (x from 0.0015 to 0.02: |r| near ln2/128), against
  mpmath, gives at most 2^-40.3. The rounding test is 2^-39.

## How often the fast path fails

Every float32 input, counted with the slow path replaced by a NaN:

| | rounding test | inputs to the slow path |
|---|--:|--:|
| before | 2^-42 | 984 |
| after | 2^-39 | 7,806 |

out of the 253,965,108 that reach the fast path (2^-12 <= |x| < 9.1): 31
in a million, against 3.9 before. The slow path costs about 1.7 times the
fast one (one 2^20 dispatch on the HD 530: 8.2 ms forced, 4.9 ms not), so
the extra failures cost nothing measurable.

## Checks

On the Intel HD 530 (Linux, Mesa; a17dbe9, built 31 Dec 06:57, under the
lab's shared lock):

- every float32 input (`tools/dev/cr32_check.py tanh`, all 256 chunks of
  2^24, at most 2^22 inputs a dispatch, about 20 ms): 0 wrong;
- every input again with the fast path's test set to 1, so that all of
  them take the slow path (at most 2^20 a dispatch, 8 ms): 0 wrong;
- `test_cr32.py`'s sinh, cosh and tanh tests pass, and its tanh tests pass
  with the slow path forced.

`cr32_check.py` has a `--split N` option for this: at most 2^N inputs a
dispatch (default 24, one chunk), to keep each dispatch short on a slow GPU
or with a slow path forced.

On the AMD Radeon (Windows; a17dbe9, built 31 Dec 08:29, the forced
build 08:31):

- every float32 input, at most 2^22 inputs a dispatch: 0 wrong (mpmath
  decided 414 inputs where the float64 reference was too close to call);
- every input again with the slow path forced, at most 2^20 a dispatch:
  0 wrong;
- `test_cr32.py`'s sinh, cosh and tanh tests pass, and its tanh tests pass
  with the slow path forced.

## Speed

Intel HD 530 (Linux, Mesa), float32, 2^22 elements, ms, the median of 15
rounds of 10, three alternating runs. tanh's medians agreed to 0.03 ms;
tanh(x) * w is from the first two runs, since the third's memory-bound ops
(a multiply alone: 2.16 ms, then 2.86) were slowed by something else on
the shared machine:

| | tanh, x ~ N(0, 1) | tanh(x) * w |
|---|--:|--:|
| before M147 (Cephes, about 1 ulp) | 4.32 | 6.45 |
| main (correctly rounded) | 7.45 | 9.58 |
| this note's fast path | 6.76 | 8.88 |

exp takes 5.31 and expm1 6.32. The new fast path
gives back 0.69 ms of the 3.13 ms that correct rounding cost (22 %): what
remains is u itself, expm1's reduction and table step, which tanh cannot
do without. Taking more back would need tanh's own polynomial (a Taylor
table, as erf's); on the HD 530 float32 erf, which is one, costs three
times exp (15.2 ms), so that is not done here.

AMD Radeon (Windows), float32, 2^24 elements, ms, the median of 15 rounds
of 10, three rounds with the builds alternated in each (main's tanh at
3bbf660, this note's at a17dbe9, Cephes' at main before M147), with no
builds and 1% CPU load on the machine at the start:

| | tanh, x ~ N(0, 1) | tanh(x) * w |
|---|--:|--:|
| before M147 (Cephes, about 1 ulp) | 2.37 | 5.53 |
| main (correctly rounded) | 3.81-3.86 | 7.00-7.05 |
| this note's fast path | 3.48-3.49 | 6.66-6.69 |

A multiply alone takes 3.19-3.25, exp 2.72 and expm1 3.10-3.31. Here the
fast path gives back 0.36 ms of the 1.48 ms (24 %). A Taylor table for
tanh is not worth it on this GPU either: float32 erf, which is one, takes
4.39-4.59 ms, more than tanh does now.

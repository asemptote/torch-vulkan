# exp2, sinh, cosh and erfc on the cheaper exp (M287)

Issue #54, after M284. M284 gave `exp_cr32` a fast path on a 256-row
table whose reduced argument is small enough for most of e^r - 1 to be
evaluated in float. Four other correctly rounded float32 functions still
used the old 64-row fast path (`cr32_exp_tail`: e^r - 1 in double-floats,
then 2^(j/64) (1 + q) as a double-float product):

- `exp2_cr32` (`torch.exp2`), the whole fast path;
- `sinh_cr32` and `cosh_cr32` above 17.5 (`cr32_exp_half`: e^|x| / 2);
- `erfc_cr32` above 0.5, for the e^(-x^2) factor.

## Change (`shaders/_cr32.slang`)

- M284's fast path becomes two helpers: `cr32_exp256_reduce` (x = k ln2/256
  + r, r as hi + lo) and `cr32_exp256_y` (2^(j/256) e^r as a normalised hi
  + lo, within 2^-41.8 relative). `exp_cr32` calls them; its code is
  otherwise unchanged.
- exp2: x = k/256 + r (r exact, |r| <= 2^-9), then e^(r ln 2) with r ln 2
  as hi + lo from the 3-float ln 2; exact powers of two are still returned
  directly.
- sinh and cosh above 17.5: e^|x| from the helpers, with e - 1 for the
  half.
- erfc: -x^2 = -(s_hi + s_lo) reduced from s_hi, with -s_lo added to r
  (so |r| <= ln2/512 plus under 2^-18).
- Each caller's rounding test is 2^-40, as exp's; erfc's was 2^-42 and
  stays so below 0.5, where no exp is involved. The slow paths (64-row,
  triple-float) are unchanged, and `cr32_exp_tail` is gone.

## Checks

Every float32 input against the correctly rounded result
(`tools/dev/cr32_check.py`) for exp2, sinh, cosh, erfc and exp:

| function | HD 530 | AMD Radeon 680M | decided by mpmath (each) |
|---|--:|--:|--:|
| exp2 | 0 wrong | 0 wrong | 803 |
| sinh | 0 wrong | 0 wrong | 450 |
| cosh | 0 wrong | 0 wrong | 386 |
| erfc | 0 wrong | 0 wrong | 692 |
| exp | 0 wrong | 0 wrong | 730 |

The tests for the correctly rounded functions, the maths, CPU rounding,
element-wise and fusion tests: 692 passed on the HD 530; on the 680M
(Windows) 687 passed and 5 were skipped, in two runs.

## Speed

Over 2^24 float32 values on the Intel HD 530, median ms of 15, each in its
own process, two runs alternated with M285's build ("before"):

| | before | after |
|---|--:|--:|
| copy (for scale) | 5.8-6.0 | 5.8-5.9 |
| exp (unchanged) | 17.8 | 12.2 |
| exp2, x in (-140, 120) | 18.3-18.4 | 12.9 (1.42x) |
| sinh, \|x\| in (17.5, 89) | 18.3 | 12.5 (1.46x) |
| cosh, \|x\| in (17.5, 89) | 18.3 | 12.4 (1.48x) |
| sinh, x in (-89, 89) | 35.6 | 35.3 |
| cosh, x in (-89, 89) | 35.3 | 34.9 |
| erfc, N(0, 9) | 42.8 | 37.4 (1.14x) |

("exp" is before and after M284, which this branch includes, for scale.)
Over (-89, 89) sinh and cosh barely move: a fifth of the values are under
17.5 and take the expm1 path, and a wave with both kinds of lane runs both
paths, so the expm1 path sets the time.

On the 680M, 2^24 values, one process per op, three rounds alternating
the builds, median ms of each process: exp2 3.6-5.5 before against 3.0-4.2
after, sinh over |x| in (17.5, 89) 3.1-5.3 against 2.5-4.7, and erfc
6.5-7.4 against 5.9-9.0. Runs on that GPU vary by up to twice between
processes, so these show no slowdown rather than a measured gain; the
HD 530 numbers above are the measurement.

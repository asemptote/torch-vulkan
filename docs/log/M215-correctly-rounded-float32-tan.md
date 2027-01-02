# Correctly rounded float32 tan (M215)

Issue #54, after M213 (sin and cos) and M214 (the fast functions'
reduction). The `torch.tan` op on float32 (and float16 and bfloat16, through
float32) now returns the correctly rounded result for every input. Before,
it was `m_tan`: the fast float32 sin and cos polynomials after Cephes'
reduction, divided with a correctly rounded quotient. Over every input on the
Intel HD 530 that left 1,169,879,703 results (27%) not correctly rounded,
the worst 757 ulps at +-252.898 (M214 brings that worst down to 4 ulps;
`m_tan` stays for the kernels that use it).

## Method (`shaders/_cr32.slang`)

tan x = sin x / cos x, both from M213's reduction and table: |x| = j pi/64
+ r, then sin x from rows j and cos x from rows j + 32, sharing sin r and
cos r - 1.

- **Fast path** (double-floats): the two reconstructions A + (B sin r + A
  v) as in M213's `trig_cr32`, each accurate relative to itself (about
  2^-44: where A = 0 the result is B sin r). Their quotient comes from
  `ff_div` (about 2^-45) with the denominator made positive, against a
  rounding test at 2^-40. The sign is sin's (with tan's odd symmetry)
  times cos's.
- **Slow path** (triple-floats, about 2^-65): Payne-Hanek's reduction,
  the two reconstructions as in `cr32_trig_slow`, and `tf_div`.
- Below 2^-12, tan x = x + x^3/3 + ... rounds to x (x^2/3 < 2^-25.5 of
  x), which also keeps the sign of zero. NaN gives NaN and +-inf gives NaN.

The sin and cos code is unchanged: tan has its own copy of the reduction and
the polynomials, behind its own `[noinline]` call, `m_tan_cr` (as M175).

## Checks

Every finite float32 input, against the correctly rounded result
(`tools/dev/cr32_check.py tan`), on the Intel HD 530:

| | HD 530 | 680M |
|---|---|---|
| tan | 0 wrong | waiting (local GPU blocked) |
| tan, slow path forced | 0 wrong | waiting |

mpmath decided 3,292 inputs. With the slow path replaced by a sentinel,
35,500 inputs (8.3 per million) failed the fast path's rounding test,
about twice sin's and cos's 4.1 per million, as the test is twice as wide
(2^-40 against 2^-41).

Also:

- `tests/python/test_cr32.py`: tan over M213's sample (every magnitude,
  near multiples of pi/64, around the 2^-12 shortcut) and its edges (pi/2
  and its neighbours, the largest results below 2^12; main's worst at
  252.898), the special values, and float16 and bfloat16: pass on the HD
  530, and with the slow path forced.
- PyTorch's `test_unary_ufuncs -k tan` on the HD 530: 1,476 passed, 36
  skipped; `test_cr32.py`, `test_elementwise.py` and `test_complex_math.py`:
  412 passed.
- The 680M (every input, normal and forced; the tests with validation;
  timing) waits until its block lifts.

## Speed

Element-wise over 2^22 float32 on the HD 530 (alone, load 2.7), median ms
of three runs alternated with main:

| | main | this |
|---|--:|--:|
| tan, N(0, 9) | 5.641-5.643 | 10.321-10.323 (1.83x) |
| tan, +-500 | 5.640-5.641 | 10.321-10.324 (1.83x) |

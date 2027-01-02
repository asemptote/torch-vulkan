# Correctly rounded float32 atan (M216)

Issue #54, after M215 (tan). The `torch.atan` op on float32 (and float16 and
bfloat16, through float32) now returns the correctly rounded result for
every input. Before, it was Cephes' `atanf` (`atan32`, kept as `m_atan`):
over every input on the Intel HD 530, 194,700,299 results (4.6%) were not
correctly rounded, the worst 3 ulps at +-0.41430 (just above tan(pi/8),
where Cephes switches to (a - 1)/(a + 1)); and atan(-0) was +0.

## Method (`shaders/_cr32.slang`)

For a = |x|:

- below 2^-12, x: atan x = x - x^3/3 + ... rounds to x (x^2/3 < 2^-25.5
  of x), which also keeps the sign of zero;
- from 2^26 (and for +-inf), pi/2 as a float: atan a = pi/2 - 1/a + ...,
  and the float nearest pi/2 is 4.37e-8 above it, so for 1/a under 1.5e-8
  the result is within half an ulp (5.96e-8) of that float;
- otherwise u = a, or 1/a above 1 (atan a = pi/2 - atan(1/a)); c = k/64,
  the nearest step to u (k = 0..64); atan u = atan(k/64) + atan t with t =
  (u - c) / (1 + u c), |t| <= 2^-7.

**The fast path**, in double-floats: t = (p - q c) / (q + p c) with (p, q) =
(a, 1), or (1, a) for u = 1/a, so that 1/a itself is never needed (a float
1/a only picks k). The products are exact (Dekker), the sums two-sums, and
the quotient `ff_div` (about 2^-45). Then atan t = t + t w, w = -z/3 + z^2/5
- z^3/7 (z = t^2, -z/3 in double-floats), plus the table's atan(k/64) (a new
65-row triple-float table, `CR32_ATAN64`; at least twice |atan t| for k >=
1, and 0 for k = 0), and pi/2 minus that above 1 (at least pi/4, so no
cancellation): about 2^-44, against a rounding test at 2^-41.

**The slow path**, in triple-floats (about 2^-66): 1/a by `tf_div`, t by
`tf_div`, atan t through t^11/11, the table's three parts, and pi/2 as 32
times M213's pi/64.

The fast `m_atan` stays, unchanged.

## Checks

Every finite float32 input against the correctly rounded result
(`tools/dev/cr32_check.py atan`, atan added), on the Intel HD 530:

| | HD 530 | 680M |
|---|---|---|
| atan | 0 wrong | waiting (local GPU blocked) |
| atan, slow path forced | 0 wrong | waiting |

mpmath decided 1,238 inputs. With the slow path replaced by a sentinel,
6,534 inputs (1.5 per million) failed the fast path's rounding test.

Also:

- `tests/python/test_cr32.py`: atan over a sample (every magnitude, the
  table's steps k/64 and their reciprocals and neighbours, around 2^-12,
  up to 1e8) and its edges (2^-12, 1/128, 1, 2^26 and their neighbours,
  the extremes, either sign), the special values, and float16 and
  bfloat16: pass on the HD 530, and with the slow path forced.
- PyTorch's `test_unary_ufuncs -k atan` on the HD 530: 544 passed, 16
  skipped; `test_cr32.py`, `test_elementwise.py` and `test_complex_math.py`:
  412 passed.
- The 680M (every input, normal and forced; the tests with validation;
  timing) waits until its block lifts.

## Speed

Element-wise over 2^22 float32 on the HD 530 (alone, load 1.9), median ms of
three runs alternated with main:

| | main | this |
|---|--:|--:|
| atan, N(0, 9) | 2.329-2.330 | 6.126-6.127 (2.63x) |
| atan, +-1e3 | 2.336-2.346 | 6.124-6.131 (2.63x) |

A first version, with 1/a as a double-float (its own `ff_div`) before t,
took 6.580-6.583 (2.82x). What else could cut the cost, not tried:

- w from a float z (z's second part matters only for -z/3's);
- a smaller `ff_div` (one correction, as `ff_div1`, with a tighter
  rounding test), or the reciprocal of the denominator shared;
- a coarser table (k/32) with one more series term, or a finer one (k/128)
  with one fewer;
- keeping the slow path out of line if the driver allocates registers for
  it in the fast path's kernel.

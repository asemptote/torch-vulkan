# sin, cos and tan near multiples of pi, and the sign of zero (M214)

Issue #54, after M213. The float32 `m_sin`, `m_cos` and `m_tan` in
`shaders/_fmath.slang` stay the fast functions behind the backward, complex
and special-function kernels, and behind `torch.tan`; M213 made the
`torch.sin` and `torch.cos` ops correctly rounded but left these alone.
Their reduction to [-pi/4, pi/4] below 800 was Cephes': x - k pi/2 with
pi/2 as three floats, the first two of 8 and 11 bits so that k c1 and k c2
are exact. The third was a full float, so k c3 was rounded, about 2^-38 of
k pi/2 at the largest k. That is nothing next to most reduced arguments,
but where x is within about 10^-8 of a multiple of pi the reduced argument
is itself about 10^-8, and the error was hundreds of ulps of the result.

## The change

pi/2 in four parts: 8, 11 and 15 bits, then a full float (0x3fc90000,
0x39fda000, 0x33a22200, 0xab973dcb). Below 800, |k| <= 509 < 2^9, so k c1,
k c2 and k c3 are all exact, and the four parts leave 2.5e-20 of pi/2
(against 2^-38 of k pi/2 before). It costs one more multiply-subtract.
Payne-Hanek above 800 is unchanged.

## The sign of zero

sin(-0) and tan(-0) were +0, in float32 and float64, because the
reduction's -0 - (-0) c1 is +0. They now return x for x = 0, so sin(-0) =
tan(-0) = -0, as IEEE and the CPU. The float64 `sinh64` and `tanh64` (used
by the complex kernels and a few gradients, not by the real sinh and tanh
ops, which are correctly rounded) had the same fault through `x < 0 ? -r : r`, and now
keep the sign too. On main, the new tests below failed for:

- the `sin` and `tan` ops of -0, in all four floating types;
- the gradient of `cos` at -0 (-sin(-0) times the incoming gradient);
- `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh` and `expm1` of the signed
  complex zeros, in complex64 and complex128 (each built on these real
  functions).

All pass now.

## Every input, before and after

Every finite float32 input against the correctly rounded result
(`tools/dev/cr32_check.py --ulps`, with tan added for the measurement) on
the Intel HD 530:

| op | main: not correctly rounded | main: worst | this: not correctly rounded | this: worst |
|---|--:|--:|--:|--:|
| sin | 543,118,165 | 478 ulps, at +-505.796 | 543,188,110 | 3 ulps |
| cos | 547,769,484 | 478 ulps, at +-252.898 | 547,840,832 | 3 ulps |
| tan | 1,169,879,703 | 757 ulps, at +-252.898 | 1,169,972,734 | 4 ulps |

(These are fast functions, not correctly rounded ones, so the counts are
large: below 2 in magnitude the worst is 2 ulps for sin and cos and 3 for
tan, above 800 3 and 4, as before.) In the range the reduction covers
(chunks 64:96, 2 up to about 3.7e19, which takes in everything from 2 to
800), the worst fell from 478 ulps to 3 for sin and cos and from 757 to 4
for tan. The number of inputs one or more ulps off rose by 0.02-0.03%
(sin: 132,914,200 to 132,949,173; cos: 132,608,638 to 132,644,312; tan:
273,954,976 to 274,001,492): away from multiples of pi the float
polynomials' own error dominates, and which inputs land an ulp off shifts
a little with any change to the reduced argument. The worst error is what
this fixes.

The zero chunks (every input under 2^-63 in magnitude, both signs) were
measured again with the signed-zero change: 0 wrong for sin, cos and tan.
Before, -0 was the one input wrong there for sin and tan.

## Tests

- `test_elementwise.py::test_trig_signed_zero`: sin, cos and tan of +-0 in
  float32, float64, float16 and bfloat16, values and signs as the CPU.
- `test_elementwise.py::test_trig_signed_zero_backward`: their gradients
  at +-0 with gradients of +-1 (cos' is -sin, so its sign follows sin's).
- `test_complex_math.py::test_complex_signed_zeros`: sin, cos, tan, sinh,
  cosh, tanh, exp and expm1 of the four signed complex zeros, each part's
  sign as the CPU's.

On the 680M, `every_kernel_builds` with validation reports only main's six
known shared-memory errors, the signed-zero tests pass with validation, and
`test_elementwise.py`, `test_complex_math.py`, `test_math64.py` and
`test_graphs.py` pass. On the HD 530, PyTorch's `test_unary_ufuncs -k "sin
or cos or tan"` gives 4,434 passed and 129 skipped, and the first three
files pass (398 tests).

## Speed

Element-wise over 2^22 float32 (HD 530, alone, load 1.7) and 2^24 (680M,
quiet: no builds, 1-9% CPU), median ms, three runs each alternated with
main:

| | HD 530 main | HD 530 this | 680M main | 680M this |
|---|--:|--:|--:|--:|
| sin, N(0, 9) | 2.665-2.678 | 2.733-2.745 (+2.5%) | 2.391-2.405 | 2.391-2.401 (0%) |
| cos | 2.690-2.701 | 2.721-2.730 (+1.1%) | 2.388-2.395 | 2.390-2.404 (+0.3%) |
| tan | 5.641-5.649 | 5.706-5.710 (+1.2%) | 3.360-3.367 | 3.388-3.390 (+0.7%) |
| sin, +-1e4 | 5.013-5.014 | 5.078-5.090 (+1.4%) | 2.980-2.981 | 2.988-3.010 (+0.6%) |

(Without the signed-zero select the HD 530's sin was 2.698-2.711, +1.3%.)

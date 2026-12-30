# Correctly rounded float32 sinh, cosh and tanh (M147)

Issue #54, after M141 to M143 (the float32 exp and log family). The
`torch.sinh`, `torch.cosh` and `torch.tanh` ops on float32 (and float16 and
bfloat16, through float32) now return the correctly rounded result for every
input. They were Cephes' sinhf, coshf and tanhf, about 1 ulp.

## Method (`shaders/_cr32.slang`)

All three start from u = e^a - 1, a = |x|, as expm1's fast path computes it
(M143): 2^e (T (1 + q) - 2^-e) as a double-float, accurate relative to u
itself, here scaled by 2^e before rounding (`cr32_expm1_ff`, a <= 20). Then,
in double-float:

- **sinh** a = (u + u / (1 + u)) / 2: both terms positive, so there is no
  cancellation for small a, where (e^a - e^-a) / 2 would lose bits.
- **cosh** a = (w + 1 / w) / 2, w = 1 + u.
- **tanh** a = u' / (u' + 2), u' = e^2a - 1.

Each ends with M141's rounding test (2^-42, against an error of about
2^-44.5: u and w to about 2^-47, the division to about 2^-45). The slow path
redoes the same formulas in triple-float, with u from expm1's slow path
(`cr32_expm1_tf`: the series on a below 2^-5, T e^r - 2^-e above) and a
triple-float division (`tf_div`, four quotient terms from exact-enough
residuals).

The division `ff_div` takes one reciprocal of the divisor's leading float
(Vulkan allows 2.5 ulp for it), corrects the quotient once by its exact
residual (Dekker's product), and adds a second term from the residual left.
A first version divided three times instead; one reciprocal and
multiplications are about 7% faster for tanh, and both passed the
exhaustive check.

The ends:

- |x| < 2^-12 gives x for sinh and tanh (x^3/6 and x^3/3 are under half an
  ulp of x) and 1 for cosh (x^2/2 is under half an ulp of 1).
- tanh: |x| >= 9.1 gives +-1; 1 - tanh x falls under 2^-25 (half an ulp
  below 1) from 9.0109, and the general path rounds to 1 in between.
- sinh and cosh above 17.5 are e^a / 2 to within e^-2a < 2^-50, taken by
  exp's own paths with the exponent one less (`cr32_exp_half`), so the
  overflow threshold (89.41599, where e^a / 2 passes the largest float
  plus half an ulp) comes from exp's rounding. The fast path leaves
  e^-a / 2 inside its rounding test's margin; the slow path adds it, since a
  value of e^a / 2 that close to a rounding boundary is not ruled out
  beforehand. Above 89.5, inf.

## Where the correctly rounded tanh is used

The `tanh`, `sinh` and `cosh` ops, and the tanh inside `mish`,
`gelu(approximate="tanh")` and the LSTM and GRU cells. Those are the CPU's
formulas over vk's own ops (M69): `F.mish(x)` gives the bits of
`x * torch.tanh(torch.log1p(torch.exp(x)))` on vk, and the fused cells the
bits of their composites (`test_cpu_rounding.py`, `test_rnn.py`), so their
tanh is the op's. The activations' own backward kernels (gelu-tanh's,
mish's) keep Cephes' tanhf (`m_tanh`), as they keep the faster exp. float64 sinh, cosh and tanh are unchanged (about
1 ulp). docs/api.md lists the correctly rounded ops.

## Checks

Every finite float32 input of each function (all 2^32 bit patterns but the
infinities and NaNs, which `test_cr32.py` checks) against the correctly rounded result: float64 numpy rounded once,
with mpmath at 200 bits deciding the inputs whose float64 value lies within
2^-44 of a rounding boundary. 0 wrong for each, with the final division
helper and with the first one (mpmath decided 414 inputs for tanh, 450
for sinh and 386 for cosh). `tests/python/test_cr32.py`
adds samples of about 10^6 inputs per function and the edges above (2^-12,
2^-5, 17.5, 89.5, the overflow threshold, 9.0109 and 9.1, either sign);
they also pass with every input forced down the slow path (the rounding
test's bound set to 1 in a local build).

## Speed

2^24 float32 elements on the AMD Radeon (Windows), ms, best of three
alternations (each best of 6 rounds of 10); a multiply takes 2.1:

| | tanh | sinh | cosh | mish | gelu (tanh) |
|---|--:|--:|--:|--:|--:|
| Cephes | 2.28 | 2.13 | 2.12 | 7.70 | 2.38 |
| correctly rounded | 3.79 | 4.16 | 4.08 | 9.62 | 4.04 |

The work is expm1's fast path and the double-float division: tanh takes
about 1.7 ms beyond a multiply's 2.1 at this size, Cephes' about 0.2. The
division with three GPU divisions instead of one reciprocal took 4.05 ms
for tanh.

# Correctly rounded float64 sinh, cosh and tanh (M148)

Issue #54, after M147 (the same three in float32) and M144 and M145 (the
float64 exp and log family). The `torch.sinh`, `torch.cosh` and `torch.tanh`
ops on float64 now return the correctly rounded result. They were Cephes'
sinh, cosh and tanh, about 1 ulp.

## Method (`shaders/_cr64.slang`)

M147's formulas, one level up: double-double for the fast path, triple-double
for the slow one. All three start from u = e^a - 1, a = |x|, as expm1's fast
path computes it (M145): 2^e (T (1 + q) - 2^-e) as a double-double, accurate
relative to u itself, here scaled by 2^e before rounding
(`cr64_expm1_dd`, a <= 40). Then:

- **sinh** a = (u + u / (1 + u)) / 2: no cancellation for small a.
- **cosh** a = (w + 1 / w) / 2, w = 1 + u.
- **tanh** a = u' / (u' + 2), u' = e^2a - 1.

Each ends with M144's rounding test (2^-74, against an error of about
2^-77: u to about 2^-78, the division to about 2^-100). The slow path redoes
the formulas in triple-double, with u from expm1's slow path
(`cr64_expm1_td`: the series on a below 2^-10, T e^r - 2^-e above) and a
triple-double division (`td_div`, four quotient terms from exact-enough
residuals). The double-double division `dd_div` is `ff_div`'s (M147): one
reciprocal of the divisor's leading double, the quotient corrected once by
its exact residual.

The three are one function, `hyp_cr64(x, kind)`, as P + N / D (halved for
sinh and cosh): P = u, N = u, D = w for sinh; P = w, N = 1, D = w for cosh;
N = u', D = u' + 2 for tanh. unary_op calls it once for sinh, cosh, tanh,
mish and gelu's tanh form, with the argument (mish's log1p(e^x), gelu's
inner polynomial) and the result's use chosen around the call. See "First
use" for why.

The ends:

- |x| < 2^-27 gives x for sinh and tanh and 1 for cosh (x^3/6, x^3/3 and
  x^2/2 are under half an ulp).
- tanh: |x| >= 19.1 gives +-1; tanh x rounds to 1 from 19.0615 (0x40330fc1931f09c9 is
  the largest x with tanh x below 1), and the general path rounds to 1 in
  between.
- sinh and cosh above 40 are e^a / 2 to within e^-2a < 2^-115, taken by
  exp's own paths with the exponent one less (`cr64_exp_half`), so the
  overflow threshold (710.47586, 0x408633ce8fb9f87d the largest finite)
  comes from exp's rounding. As in float32, the slow path adds e^-a / 2
  (for e <= 80, below which it matters to the triple). Above 711, inf.

## Where it is used

As in float32 (M147): the ops, and the tanh inside float64 `mish`,
`gelu(approximate="tanh")` and the LSTM and GRU cells, which are the CPU's
formulas over vk's own ops (M69). `test_cpu_rounding.py` now checks float64
mish and gelu-tanh bitwise against their formulas; `test_rnn.py` already
checks the float64 cells against their composites. The backward kernels keep
Cephes' tanh (`m_tanh`).

## Checks

`tools/dev/cr64_check.py` (mpmath at 200 bits): 2 x 10^6 samples per
function, two seeds (by value, by magnitude from 2^-60, either side of 40
for sinh and cosh, near 0), 0 wrong; and 4 x 10^5 per function with every input forced down the slow
path (the rounding test's bound set to 1 in a local build), 0 wrong.
`tests/python/test_cr64.py` adds 20000 samples per function and the edges
above (2^-27, 40, the overflow threshold, 711, 19.0615 and 19.1, either
sign), which also pass forced.

## Speed

2^22 float64 elements on the AMD Radeon (Windows), ms, best of three
alternations (each best of 6 rounds of 10); a multiply takes 1.05:

| | tanh | sinh | cosh | mish | gelu (tanh) |
|---|--:|--:|--:|--:|--:|
| Cephes | 3.09 | 3.40 | 3.65 | 15.8 | 4.03 |
| correctly rounded | 8.73 | 9.48 | 9.35 | 20.9 | 9.07 |
| every input on the slow path | 65.3 | 68.1 | 67.9 | 113.0 | 65.9 |

About 2.8 times Cephes, as for the float64 exp and log family (M145: 2.3
to 3 times). Three separate bodies ran at the same speed as the shared one.
float32 (M147's functions, now called through the same single call) is
unchanged within 1 to 2%.

## First use

unary.slang's float64 module is one function (every helper inlined), its op
a specialisation constant, and the AMD driver's compile time grows with the
whole module whichever op a pipeline runs. With a call per case (sinh, cosh,
and tanh in three places) the module grew from 1.49 to 2.07 MB of SPIR-V and
the first use of every float64 unary op took about twice as long: abs 4.3 to
5.9 s, neg 4.2, sqrt 2.4, against 2.5, 1.7 and 1.0 before. With the one
call it is 1.62 MB, and cold first use (driver cache missed, no disk cache)
is back where it was:

| float64 | abs | neg | sqrt | log | exp | sinh | cosh | tanh |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| s | 2.2 | 1.6 | 0.8 | 0.9 | 1.8 | 1.4 | 1.2 | 1.9 |

(The first op of a process also starts the device.) The float32 module
shrank from 2.03 to 1.82 MB with the same change; its cold first use is 1.4
to 2.1 s (abs 1.6, tanh 2.1, exp 1.5).

## Recording the build

A comparison of "main" with another branch once reported float64 exp2,
log2, log10, expm1 and log1p wrong on main. The "main" that ran it was a
three-week-old extension left in another worktree, from before these
functions were correctly rounded. A fresh main build gave bit-identical
results to the other branch, and its SPIR-V was byte-identical to the one
inspected. Correctness checks now record the commit and build date of the
torch_vulkan that ran them (`tests/python/test_cr64.py`'s docstring).

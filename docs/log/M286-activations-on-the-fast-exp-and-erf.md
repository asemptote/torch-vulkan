# Sigmoid, SiLU and GELU on the ~1-ulp exp and erf (M286)

Issue #54, step 3 of the activation proposal (after M283, M284 and M285).
Sigmoid, SiLU and GELU follow the CPU's formulas (1 / (1 + e^-x),
x / (1 + e^-x), 0.5 x (1 + erf(x / sqrt 2))), and until now their inner exp
and erf were the correctly rounded ones of the `torch.exp` and `torch.erf`
ops (`m_exp_cr`, `m_erf_cr`). That bought nothing the user could see: the
formula rounds again after the inner function, the CPU's own inner
functions (SLEEF's exp, a polynomial erf) are not correctly rounded, and the
correctly rounded functions cost two to three times as much. The maintainer
approved the change for every dtype.

## Change

- `m_sigmoid(float)` uses `m_exp` (`exp32`, about 1 ulp); `UNARY_SILU`
  uses `m_exp`, and `UNARY_GELU` uses `m_erf` (M283's straight-line erf,
  under 0.9 ulp). float64 follows: SiLU and GELU now use `exp64` and
  `erf64`, as float64 sigmoid already did. float16 and bfloat16 go through
  the float32 functions.
- Unchanged: the `exp`, `erf` and `tanh` ops stay correctly rounded;
  softplus, mish and GELU's tanh form keep their correctly rounded inner
  functions; the backward kernels already used the fast ones.
- The tests that held sigmoid, SiLU and GELU bitwise to formulas built from
  vk's correctly rounded exp and erf now hold them to float64: sigmoid and
  SiLU within 2 ulps (and bitwise to the CPU where e^-x overflows), GELU
  within 2 ulps plus 0.5 |x| times 1.5 ulps of 1 for the cancellation in
  1 + erf below zero.

## Accuracy against the CPU

`cpu_match.py`: 1.18 million float32 inputs (N(0, 9), N(0, 10^-6) and
N(0, 144)), on the AMD Radeon 680M against this machine's CPU:

| | vk equal to the CPU, before | after | max ulps from float64, after (CPU) |
|---|--:|--:|--:|
| sigmoid | 96.25% (4 ulps apart at most) | 99.38% (2) | 2 (2) |
| SiLU | 96.13% (4) | 99.37% (3) | 2 (2) |
| GELU | 40.11% | 40.10% | as the CPU's |

Sigmoid and SiLU now agree with the CPU more often, because both use a
~1-ulp exp. GELU's agreement doesn't move: the CPU's erf is a different
polynomial, and in the far negative tail 1 + erf cancels on both devices
(vk's result equals the float64 formula rounded once for 52% of inputs,
the CPU's for 29%).

## Speed

Over 2^24 values (N(0, 9)), median ms of 15, each op in its own process,
two runs alternated with the branch before this change. Intel HD 530:

| | float32 before | after | float16 before | after |
|---|--:|--:|--:|--:|
| copy (for scale) | 6.0 | 5.8-6.1 | 3.6-4.2 | 3.6-3.9 |
| sigmoid | 22.8 | 11.5 (2.0x) | 24.7-24.8 | 13.4 (1.8x) |
| SiLU | 24.2-24.3 | 13.0 (1.9x) | 26.0-26.2 | 14.9 (1.8x) |
| GELU | 67.2-67.3 | 18.2 (3.7x) | 67.0 | 21.5 (3.1x) |

AMD Radeon 680M (noisier: its times move by up to 2x between runs of the
same build):

| | float32 before | after | float16 before | after |
|---|--:|--:|--:|--:|
| copy (for scale) | 2.2 | 2.2-2.3 | 1.4 | 1.4-2.7 |
| sigmoid | 3.7-4.0 | 2.6-3.6 | 6.4-8.5 | 3.7-4.4 |
| SiLU | 4.5-6.7 | 4.0 | 4.6-7.4 | 4.2-4.3 |
| GELU | 7.1-7.6 | 5.9-6.0 | 5.7-7.8 | 6.1-6.5 |

The float16 rows include the casts to and from float32.

## Checks

Intel HD 530: the CPU-rounding, maths, element-wise, RNN and fusion tests
(`test_cpu_rounding.py`, `test_math.py`, `test_elementwise.py`,
`test_rnn.py`, `test_fusion.py`), 758 passed, 1 skipped; PyTorch's
`test_unary_ufuncs.py -k "sigmoid or silu or gelu or logit"`, 579 passed,
7 skipped; `test_nn.py -k "gelu or silu or sigmoid"`, 14 passed, 7
skipped. AMD Radeon 680M: the same repository tests, 755 passed, 4 skipped.

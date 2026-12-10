# Activations and integer powers as the CPU computes them (M69)

Issue #54, part 1: where a float32 result differs from the CPU's in its last
bits only because vk evaluates a different formula, use the CPU's formula.
Parts 2 and 3 of the issue are not in this change: CI's CPU reference was
already pinned (`ATEN_CPU_CAPABILITY=avx2` and `MKL_CBWR=AVX2` in
`ci.yml`), and correctly rounded `exp` and `log` are a project of their own.

## What the CPU computes

x86 ATen's vectorised kernels (the ones a pinned AVX2 reference runs):

| op | CPU formula |
|---|---|
| `sigmoid` | `(1 + exp(-x)).reciprocal()` |
| `silu` | `x / (1 + exp(-x))` |
| `softplus` | `b*x > threshold ? x : log1p(exp(b*x)) / b` |
| `mish` | `x * tanh(log1p(exp(x)))` |
| `logit` | `log(z / (1 - z))` |
| `gelu(approximate="tanh")` | `inner = k_beta * (x + k_kappa * (x * x * x))` |
| `x ** -0.5` | `rsqrt`, that is `1 / sqrt(x)` |
| `x ** -2` | `1 / (x * x)` |
| `x ** 2`, `x ** 3`, `x ** -1`, `x ** 0.5` | `x*x`, `x*x*x`, `reciprocal`, `sqrt` |
| other `x ** y` | SLEEF or MKL `pow`, correctly rounded about 98% of the time |

The divisions are IEEE divisions, correctly rounded. vk's shaders had
several of these as products with a reciprocal (`x * (1 / (1 + e))`), or in
another order, and Vulkan's own `/` on float32 is only required to be within
2.5 ulp.

## Changes

- `unary.slang`: `silu`, `mish`, `softplus`, `logit` and `gelu_tanh` use the
  formulas above, with `m_div` (correctly rounded) for every division.
- `_fmath.slang`: `m_sigmoid`, and the quotients inside `m_tan`, `m_tanh` and
  `m_atanh`, use `m_div32`. `m_tan` and `m_tanh` differ from the CPU's
  SLEEF versions for other reasons too, so their share of identical results
  barely moved; the change only removes vk's own extra error.
- `x ** -0.5` and `x ** -2` (`pow_scalar_out`, `ops.cpp`) are routed to
  `rsqrt` and `reciprocal(x * x)`, as `0.5` already was to `sqrt`.
- Other integer exponents with 4 ≤ |n| ≤ 64 (and n ≤ -3) in float32:
  `ipow32`, a power by squaring in double-float (`two_prod32`, so no FMA or
  float64 is needed), with the mantissa and the exponent kept apart
  (`frexp`) so nothing overflows on the way. Its result is correctly rounded
  except for subnormal results, which are rounded twice and can be one
  subnormal ulp out. The previous `exp2(y * log2(x))` route lost several
  ulps at large exponents.

## Effect

Share of float32 results bitwise identical to the CPU's, uniform inputs on
an AMD integrated GPU (Windows):

| op | before | after |
|---|--:|--:|
| `silu` | 79.2% | 99.4% |
| `softplus` | 93.7% | 98.8% |
| `mish` | 91.3% | 91.8% |
| `gelu(approximate="tanh")` | 98.75% | 98.86% |
| `x ** -2` | 48% | 100% |
| `x ** -0.5` | 65% | 100% |
| `x ** 4`, `x ** 5`, `x ** 7` | 50%, 48%, 34% | about 98.2% |

For the integer powers the remaining 1.8% are the CPU's `pow` rounding the
wrong way: against float64, vk's results are now correctly rounded on all of
them. `mish`, `softplus` and the rest are now limited by `exp`, `log1p` and
`tanh` themselves, which is part 3 of the issue.
`tests/python/test_cpu_rounding.py` checks the activations bitwise against
the CPU's formulas applied to vk's own `exp`, `log1p` and `tanh`, so that
they stay right when those improve.

# Correctly rounded float32 exp2, log2 and log10 (M142)

Issue #54, after M141's exp and log. `torch.exp2`, `torch.log2` and
`torch.log10` on float32 (and on float16 and bfloat16, which evaluate the
float32 function) now return the correctly rounded result for every input.
exp2 and log2 were the GPU's own `exp2` and `log2`, which Vulkan only
requires to be within 3 ulp (and log2 within 2^-21 absolute near 1, so its
results there had few correct bits); log10 was Cephes' log times 1/ln 10.

## Method (`shaders/_cr32.slang`, on M141's parts)

- **exp2**: x = k/64 + r, r = x - k/64 exact (|r| <= 1/128 is a multiple of
  x's ulp). r ln 2 is a double-float from Dekker's product with ln 2's
  leading float; then M141's fast tail (e^r by its polynomial, times
  2^(j/64) and 2^e, Ziv's test) and, if the test fails, its slow tail with
  r ln 2 as a triple. 2^e itself (x an integer) is returned exactly, so the
  subnormal powers of 2 are exact too. x >= 128 overflows; x <= -150
  underflows to 0 (2^-150 is half of 2^-149, a tie, which goes to even).
- **log2 and log10**: M141's ln x, multiplied by 1/ln 2 or 1/ln 10 as a
  double-float on the fast path (about 2^-46 in all, inside the rounding
  test's 2^-42) and as a triple on the slow path. log2 of a power of 2
  (subnormals included) is returned exactly. log10's exact results (10^k,
  k = 0..10) are floats, far from any rounding boundary, so the rounding test
  passes for them, as for every other result: log2 x and log10 x are never
  exactly halfway between two floats.

`exp_cr32` and `log_cr32` share their code with these (`cr32_exp_tail`,
`cr32_exp_tail_slow`, `cr32_log_k`); their results are unchanged.

## Checks

`tools/dev/cr32_check.py` takes the new functions; every float32 input on the
AMD integrated GPU (RADV):

| function | inputs | wrong | decided by mpmath |
|---|---|--:|--:|
| exp2 | every float32 | 0 | 803 |
| log2 | every finite positive float32 | 0 | 3593 |
| log10 | every finite positive float32 | 0 | 2878 |

`tests/python/test_cr32.py` runs a sample, the special values (negative
inputs of the logs give NaN) and the edges for all five functions.

## Speed, and a cheaper log

On log's fast path, e ln 2 was a triple-float sum (two of Dekker's products
and two triple-float additions) only to be cut to a double-float. It is now
ln 2 in two 16-bit parts (exact products for |e| < 2^8) and a rounded third,
added by one two-sum; the triple stays for the slow path. The exhaustive
check of log, log2 and log10 was rerun after the change (0 wrong).

On 2^24 float32 elements (AMD integrated GPU, RADV, ms, best of 8 rounds of
10, the three builds alternated in one run):

| op | before (Cephes, GPU exp2/log2) | correctly rounded (M141) | with the cheaper log |
|---|--:|--:|--:|
| x * 2 (memory only) | 2.11 | 2.09 | 2.13 |
| exp | 2.10 | 2.58 | 2.60 |
| log | 2.13 | 4.82 | 3.87 |
| exp2 | 2.09 | 2.59 | 2.54 |
| log2 | 2.14 | 5.04 | 4.16 |
| log10 | 2.14 | 5.07 | 4.19 |
| sigmoid | 2.43 | 3.55 | 3.58 |
| silu | 2.51 | 3.86 | 3.82 |

The previous functions stay in `_fmath.slang` (`m_exp`, `m_log`, `m_exp2`,
`m_log2`, `m_log10`, used inside other functions); the unary ops reach the
correctly rounded ones through `m_exp_cr` and the like, so going back is a
change to those one-line definitions.

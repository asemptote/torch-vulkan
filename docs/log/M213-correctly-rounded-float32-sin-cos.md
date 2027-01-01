# Correctly rounded float32 sin and cos (M213)

Issue #54, after M212 (asinh, acosh and atanh). The `torch.sin` and
`torch.cos` ops on float32 (and float16 and bfloat16, through float32) now
return the correctly rounded result for every input. Before, each was a
Cephes-style float32 polynomial after a reduction to [-pi/4, pi/4]: a
three-term float Cody-Waite reduction below 800 and Payne-Hanek above.
The Cody-Waite reduction was not accurate enough near multiples of pi:

| op | inputs | not correctly rounded | worst |
|---|--:|--:|--:|
| sin | 4,278,190,080 (every finite float) | 543,118,165 (12.7%) | 478 ulps, at +-505.796 (0x43fce5f1) |
| cos | 4,278,190,080 | 547,769,484 (12.8%) | 478 ulps, at +-252.898 (0x437ce5f1) |

(`tools/dev/cr32_check.py --ulps` on the Intel HD 530, main's code.) Below
2 in magnitude the worst was 2 ulps (sin: 1,972,098 inputs off, cos:
4,613,381); above 800 (Payne-Hanek), 3 ulps. The 478-ulp results are where
x is within about 10^-8 of a multiple of pi and the reduced argument keeps
only the bits the three float parts of pi/2 leave: 505.796 (the float) is
161 pi plus 8.4e-9, and 252.898 is 80.5 pi plus 4.2e-9.

## Method (`shaders/_cr32.slang`)

x = j pi/64 + r, |r| <= pi/128, j mod 128. cos x is sin(x + pi/2): j + 32.
With q = j / 32 (mod 4) and i = j mod 32,

    sin(q pi/2 + i pi/64 + r) = +-(A cos r + B sin r),

(A, B) = (S_i, C_i) for even q and (C_i, -S_i) for odd q, S_i =
sin(i pi/64) and C_i = cos(i pi/64) = S_(32 - i) from a 33-row table of
triple-floats, negated for q >= 2 (and for sin of a negative x).

**The reduction.**

- Below 2^14, k = |x| 64/pi rounded (under 2^19) and r = |x| - k pi/64
  with pi/64 as four floats (96 bits): each k P_i exact by Dekker's
  product, |x| - k P_1 exact (Sterbenz), the rest summed in double-floats.
  r is good to about 2^-47 relative plus 2^-81 absolute; an r under 2^-32
  (none occurs) goes to the slow path.
- From 2^14, and on the slow path, Payne-Hanek (`cr32_trig_reduce`):
  |x| 64/pi mod 128 in fixed point, from the 160 bits of 64/pi that x's
  exponent picks (bits of weight 2^7 and over in the product are multiples
  of 128), as 128 bits with 121 after the point. That is exact except for
  the 64/pi bits left out (under 2^-120). The fraction is normalised (its
  leading word, then its leading bit) and split into three 24-bit floats,
  so r keeps 72 bits whatever its size. float32's closest approach to a
  multiple of pi/64 is about 2^-32 of it. All in 32-bit words, because Mali
  GPUs have no 64-bit integers.

**The fast path** (double-float, about 2^-44 in all, against a rounding
test at 2^-41):

- cos r = 1 + v, v = -r^2/2 + r^4/4! - r^6/6!, the first term as a
  double-float and the rest in float.
- sin r = r + r w, w = -r^2/3! + r^4/5! - r^6/7!, likewise.
- A cos r + B sin r = A + (B sin r + A v). Each sum has its larger term
  first. A = 0 for the sin r of i = 0, which are the only results under
  sin(pi/128), so they are accurate relative to themselves. Otherwise
  A >= sin(pi/64) > |B sin r + A v|, and |A v| <= |B sin r| / 4 where
  B != 0. So `ff_add_small` (one two-sum fewer than `ff_add`) serves.

**The slow path** redoes this in triple-float from Payne-Hanek's
reduction, adding r^8/8! and r^8/9!, and rounds with `cr32_round3`.

**The ends.**

- |x| < 2^-12: sin x is x (x^3/6 is under half an ulp) and cos x is 1
  (x^2/2 is under half an ulp below 1).
- inf and NaN: NaN.

sin and cos share one call (`m_trig_cr(x, kind)`, not inlined: M175).
float64 sin and cos are unchanged, and so are `m_sin` and `m_cos` (about
1 ulp), which the backward, complex and special-function kernels keep.

## Checks

SPEED_AND_CHECKS_TBD

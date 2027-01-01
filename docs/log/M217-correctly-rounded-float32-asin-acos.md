# Correctly rounded float32 asin and acos (M217)

Issue #54, after M216 (atan). The `torch.asin` and `torch.acos` ops on
float32 (and float16 and bfloat16, through float32) now return the correctly
rounded result for every input. Before, they were Cephes' `asinf` (`asin32`,
kept as `m_asin`) and acos from it (`m_acos`). Over every input on the Intel
HD 530:

- asin: 8,655,187 results (0.41% of the 2,130,706,434 in [-1, 1]) were not
  correctly rounded, the worst 2 ulps at +-0.50019 (just above 1/2, where
  Cephes switches to 2 asin(sqrt((1 - a)/2))); and asin(-0) was +0;
- acos: 162,638,638 (7.6%), the worst 2 ulps at 0.59188, and 1 ulp at
  -5.96e-8 (pi/2 + x rounded twice).

## Method (`shaders/_cr32.slang`)

M216's atan is now one case of a shared core, `cr32_atan2_ff(p, q)`: atan(p/q)
in [0, pi/2] for double-floats p, q >= 0. With (n, d) = (p, q), or (q, p) for
p > q (atan(p/q) = pi/2 - atan(q/p)), c = k/64 the step nearest n/d, and t =
(n - d c) / (d + n c), the rest is M216's: atan(k/64) from the table plus
atan t, and pi/2 minus that for p > q. What cancels in the numerator's high
parts is exact (Dekker products, two-sums); the low parts' rounding is about
2^-48 of d, against atan(n/d) >= atan(1/64) for k >= 1 (and no cancellation
for k = 0). atan x is atan2(|x|, 1), as before. The slow path,
`cr32_atan2_tf`, is the same in triple-floats.

For a = |x| < 1 and s = sqrt(1 - a^2):

- asin a = atan2(a, s), acos a = atan2(s, a), and acos x = pi - acos a for
  x < 0 (at least pi/2: no cancellation);
- 1 - a^2 is exact as three floats: a^2 as two by an exact product, 1 minus
  its high part exact for a^2 >= 1/2 (and a two-sum below). The fast path
  keeps two of them (the third's rounding is under 2^-48 of 1 - a^2), s by
  `ff_sqrt` (about 2^-47; an error e in s moves atan2 by at most a s e,
  relatively no more than e); then the core, against a rounding test at
  2^-41. The slow path: `tf_sqrt`, then `cr32_atan2_tf`;
- asin x rounds to x below 2^-12 (asin x = x + x^3/6 + ...), which keeps
  the sign of zero; acos x rounds to pi/2 below 2^-26 (the float nearest
  pi/2 is 4.37e-8 above it, half an ulp 5.96e-8); asin +-1 = +-pi/2, acos 1
  = +0, acos -1 = pi; NaN outside [-1, 1].

asin and acos of non-zero floats are transcendental, so no result lies
exactly on a rounding boundary. One call does both (`m_acs_cr(x, kind)`, as
M175); the fast `m_asin` and `m_acos` stay for the backward and complex
kernels.

## Checks

TODO

## Speed

TODO

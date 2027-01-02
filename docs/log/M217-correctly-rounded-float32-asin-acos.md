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
  -5.96e-8 (pi/2 - asin x, rounded twice).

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
  `ff_sqrt1`, a new `ff_sqrt` with one Newton step instead of two (about
  2^-43; an error e in s moves atan2 by at most a s e, relatively no more
  than e); then the core, against a rounding test at 2^-41. The slow path:
  `tf_sqrt`, then `cr32_atan2_tf`;
- asin x rounds to x below 2^-12 (asin x = x + x^3/6 + ...), which keeps
  the sign of zero; acos x rounds to pi/2 below 2^-26 (the float nearest
  pi/2 is 4.37e-8 above it, half an ulp 5.96e-8); asin +-1 = +-pi/2, acos 1
  = +0, acos -1 = pi; NaN outside [-1, 1].

asin and acos of non-zero floats are transcendental, so no result lies
exactly on a rounding boundary. One call does both (`m_acs_cr(x, kind)`, as
M175); the fast `m_asin` and `m_acos` stay for the backward and complex
kernels.

## Checks

Every float32 input against the correctly rounded result
(`tools/dev/cr32_check.py`, asin and acos added, NaN outside [-1, 1]), on
the Intel HD 530:

| | HD 530 | 680M |
|---|---|---|
| asin | 0 wrong | waiting (local GPU blocked) |
| acos | 0 wrong | waiting |
| atan (on the shared core) | 0 wrong | waiting |
| all three, slow path forced | 0 wrong | waiting |

mpmath decided 318 inputs for asin, 574 for acos and 1,238 for atan. With
the slow path replaced by a sentinel, 1,572 inputs failed the fast path's
rounding test for asin (0.74 per million of those in [-1, 1]), 3,140 for
acos (1.47) and 6,534 for atan (1.53, as in M216).

Also:

- `tests/python/test_cr32.py`: asin and acos over a sample (around 0, 1/2,
  1/sqrt 2 and 1, and the inputs whose a / sqrt(1 - a^2) or its reciprocal
  is a table step k/64) and their edges (2^-12, 2^-26, 1/2, 1/sqrt 2, the
  largest float below 1, their neighbours, subnormals, +-1), the special
  values, and float16 and bfloat16: pass on the HD 530 (with atan's), and
  with the slow path forced.
- PyTorch's `test_unary_ufuncs -k "asin or acos or atan"` on the HD 530:
  1640 passed, 48 skipped; `test_cr32.py`, `test_elementwise.py` and
  `test_complex_math.py`: 449 passed.
- The 680M (every input, normal and forced; the tests with validation;
  timing) waits until its block lifts.

## Speed

Element-wise over 2^22 float32 on the HD 530 (alone, load 1.7), median ms of
three runs alternated with main:

| | main | this |
|---|--:|--:|
| asin, U(-1, 1) | 2.479-2.485 | 7.192-7.193 (2.90x) |
| asin, 1 - U(0, 1e-3) | 2.479-2.487 | 7.189-7.190 (2.89x) |
| acos, U(-1, 1) | 3.231-3.240 | 7.302-7.303 (2.26x) |
| acos, 1 - U(0, 1e-3) | 2.680-2.686 | 7.299-7.300 (2.72x) |
| atan, N(0, 9) | 2.339-2.345 | 6.134-6.137 (M216: 6.131-6.139) |

atan on the shared core costs what M216's did. With `ff_sqrt` (two Newton
steps) asin took 7.536-7.541 (3.04x) and acos 7.650-7.653; one step cut
0.35 ms, with the fast path failing as often (1,574 and 3,140 inputs with two
steps). The cost ideas in M216 apply to the core here too.

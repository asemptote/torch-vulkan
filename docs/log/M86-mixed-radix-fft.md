# Mixed-radix FFTs of short smooth lengths (M86)

Issue #55. FFTs of lengths that are not a power of two went through
Bluestein's algorithm. That is a convolution with a chirp, done with
power-of-two FFTs of length m >= 2n - 1 (2048 for n = 1000): a forward and
an inverse transform of m, a zeroed padded copy and three multiplications.
Lengths such as 60, 100, 360 or 1000 are common (sample rates, image sizes),
and they have only small prime factors.

## Change

`fft.slang` has a new phase, FFT_MIXED. It holds rows of n = 2^a 3^b 5^c 7^d
up to LOCAL_MAX (2048 complex64 values, 1024 complex128) in shared memory
and runs Stockham passes of radix 4, 2, 3, 5 and 7. Each pass is a direct
r-point DFT:

    v_q = x[j + q n/r] w^(q k n/(s r)),  k = j mod s
    y[(j - k) r + k + q' s] = sum_q v_q W_r^(q q')

Here s is the product of the radices before. This is the radix-2 pass
FFT_LOCAL already ran, generalised. The radices are packed 4 bits each into
the `ns` push constant, so no lengths are compiled in. The twiddles come
from a host table of w^t for every t < n, computed in float64 as the others
are (`roots_full`). A workgroup takes several short rows (up to LOCAL_MAX
values) while that still leaves at least 128 workgroups.

`fft_rows` takes this path before Bluestein's. Even-length real transforms
run at half length, so `rfft` and `irfft` of 2000 or 720 use it too
(lengths 1000 and 360). Longer smooth lengths, and lengths with a prime
factor above 7, still use Bluestein's. A global-memory mixed-radix pass for
longer rows (rocFFT's 10^6) is the next step.

## Tests

`test_fft_mixed_radix` covers 18 lengths from 3 to 2016 in both precisions,
forward and inverse, with batches of 1, 5 and 700: one row and several per
workgroup, and a partial last block. It also covers lengths that still go
to Bluestein's (1001; complex128 from 1536). `test_real_transforms_mixed_radix`
covers rfft and irfft. On the L40S, `test_complex_fft.py` passes (199 tests).

## Measured

L40S, main against this branch, run alternately twice; the two runs agreed
to 1 % (ms):

| length | batch | complex64 | complex128 |
|--:|--:|--:|--:|
| 60 | 4096 | 0.061 → 0.016 | 0.132 → 0.055 |
| 100 | 4096 | 0.082 → 0.020 | 0.232 → 0.092 |
| 360 | 4096 | 0.253 → 0.053 | 1.056 → 0.340 |
| 1000 | 1024 | 0.193 → 0.048 | 0.626 → 0.326 |
| 1000 | 1 | 0.047 → 0.014 | 0.060 → 0.049 |
| 49 | 65536 | 0.621 → 0.078 | 2.036 → 0.698 |
| 1536 | 1024 | 0.307 → 0.067 | (Bluestein's) |
| 2000 | 1024 | 0.314 → 0.088 | (Bluestein's) |
| rfft 2000 | 1024 | 0.201 → 0.056 | 0.655 → 0.351 |
| rfft 720 | 4096 | 0.261 → 0.063 | 1.090 → 0.375 |

Complex64 is 3.4–8 times as fast and complex128 1.2–3.1 times. The direct
r-point DFTs cost r^2 multiplications per r values. That matters little in
complex64, where the pass is bound by shared memory. In complex128 it is
most of the time (49 = 7 · 7: 2.9 times, not 8), so radix-specific
butterflies would be the next gain there.

Other GPUs were not measured.

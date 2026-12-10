# Four-step FFTs of long smooth lengths (M87)

Issue #55, after M86. M86 runs lengths 2^a 3^b 5^c 7^d in shared memory, up
to 2048 complex64 values (1024 complex128). Longer smooth lengths (3000,
10^4, 44100, 10^6) still went through Bluestein's convolution with
power-of-two transforms of 2n or more.

## Change

`fft_four_step` in `csrc/fft.cpp` splits such a length into n = n1 n2, with
n1 the largest divisor of n up to sqrt(n). With x[n2 j1 + j2]:

    X[k1 + n1 k2] = sum_j2 W_n2^(j2 k2) w^(j2 k1) sum_j1 x[n2 j1 + j2] W_n1^(j1 k1)

It runs a transposing copy, rows of n1, a multiplication by the [n2, n1]
twiddles w^(j2 k1 mod n), a transposing copy, rows of n2 and a last
transposing copy. Each row length goes back through `fft_rows`: one
FFT_MIXED or power-of-two launch where it fits in shared memory, otherwise
split again. 10^6 is 1000 × 1000. The twiddles are computed on the host in
float64 and cached per (n, n1, dtype, direction).

This takes 3 copies, 2 transforms and a multiplication, all over n values.
Bluestein's took 2 transforms and 4 elementwise passes over m >= 2n - 1
values. The copies are ordinary strided copies. Fusing them into the
transforms (reading columns directly, as rocFFT's row and column kernels
do) is the next step.

## Tests

`test_fft_four_step` runs 1050, 2187 = 3^7, 2500, 6144, 10^4, 44100 and
3^9 · 5 in both precisions, forward and inverse. In complex64, 1050 and
1536 still fit in shared memory; in complex128 they don't, so they take
the four-step path. On the L40S, `test_complex_fft.py` passes (213 tests).

## Measured

L40S, main against this branch with M86 under it, run alternately twice;
the two runs agreed to 1 % (ms):

| length | batch | complex64 | complex128 |
|--:|--:|--:|--:|
| 3000 | 1024 | 0.934 → 0.259 | 3.072 → 1.339 |
| 10^4 | 256 | 0.908 → 0.251 | 2.823 → 1.277 |
| 44100 | 64 | 0.886 → 0.334 | 3.073 → 1.559 |
| 10^5 | 16 | 0.334 → 0.207 | 1.523 → 0.970 |
| 10^6 | 1 | 0.242 → 0.164 | 0.994 → 0.754 |
| 10^6 | 8 | 3.839 → 1.213 | 8.939 → 6.414 |
| 1536 | 1024 | (M86) | 1.338 → 0.426 |
| rfft 96000 | 16 | 0.173 → 0.123 | 0.741 → 0.467 |

Other GPUs were not measured.

# FFT radices 11 and 13 (M140)

Issue #55, after M86 and M87. Lengths with only the prime factors 2, 3, 5
and 7 ran as mixed-radix passes in shared memory (M86), or as two shorter
transforms where they were longer (M87). A factor of 11 or 13 sent the
whole length to Bluestein's convolution, with power-of-two transforms of
2n or more: 1001 = 7 · 11 · 13, 143000 = 2^3 · 5^3 · 11 · 13.

## Change

FFT_MIXED's passes are direct r-point DFTs with the radix in 4 bits of the
push constant, so 11 and 13 fit without a new kernel. The per-thread array
of inputs grows from 7 to 13 values. `mixed_radices` and `smooth` in
`csrc/fft.cpp` accept 11 and 13, so the four-step split (M87) also takes
longer 13-smooth lengths: its shorter rows come back through `fft_rows`.
Lengths with a prime factor past 13 keep Bluestein's.

A radix-r pass does r^2 complex multiply-adds per r outputs, so radix 13
does 13 per output against 7 for radix 7. Specialised butterflies with
fewer multiplications, as in rocFFT, would be faster, but each pass is
memory-bound at these lengths.

## Measurements

AMD Radeon integrated GPU (Windows), the fastest of 15 blocks of 10 calls,
ms per `torch.fft.fft`:

| shape | dtype | before (Bluestein) | after |
|---|---|--:|--:|
| 256 × 1001 | complex64 | 1.06 | 0.33 |
| 256 × 1001 | complex128 | 2.01 | 1.25 |
| 64 × 1859 | complex64 | 0.56 | 0.21 |
| 16 × 14300 | complex64 | 1.06 | 0.67 |
| 4 × 143000 | complex64 | 4.66 | 1.69 |
| 4 × 143000 | complex128 | 11.6 | 4.99 |
| 256 × 143 | complex64 | 0.24 | 0.21 |

Lengths with factors up to 7 (1000, 1050, 2000, 44100) take the same time
within this GPU's noise, so the larger array did not slow the other radices.

## Tests

`test_fft_mixed_radix` adds 11, 13, 121, 143 and 169;
`test_fft_four_step` adds 1859, 11^3 · 13, 13^4 and 143000; `test_fft_sizes`
adds 17, 1009 and 17 · 13 for Bluestein's.

## Not done

Specialised radix-11 and radix-13 butterflies, and more rows per workgroup
for short lengths. At 143, a radix-11 pass has 26 outputs per two rows for
256 threads.

# M181: The QR panel in one dispatch per column

#52. After M180, `geqrf`'s panel (`shaders/geqrf.slang`) still takes two
dispatches per column: DOT forms column k's reflector and the products
`s_c = v^H a_c` for the panel's later columns, and UPD sums those and
updates the rows. On the HD 530 a dispatch and its barrier cost tens of
microseconds whatever the work, so square QR, with 64 columns per panel,
was mostly waiting.

## One dispatch

As LU's STEP (M137), the column's sums now travel to the next dispatch:

- START, once per panel, leaves for column 0, per workgroup, its part of
  the column's norm (its largest |entry| m and the sum of squares scaled
  by m), the products `s_c` over its rows, and row 0 of the panel.
- STEP j sums every workgroup's parts in a fixed order, forms beta, tau and
  `w_c = conj(tau)(a_jc + conj(s_jj) s_c)` (thread 0, then shared), updates
  its rows a chunk at a time, writes v and beta into column j, and leaves
  the same sums for column j + 1.

The sums are double-buffered by the column's parity, so STEP j reads
column j's while writing column j + 1's. Row j is read from the copy START
or the previous STEP left (`prow`), not from the matrix, which the workgroup
that owns row j may be overwriting. `TORCH_VK_QR_STEP=0` takes DOT and UPD.

## Each part's norm

A workgroup's part of the next column's norm is its largest |entry| m and
its sum of squares scaled by 1/m, which STEP merges across the parts in a
fixed order. The first version kept both per thread, rescaling as a larger
entry came along, with a division per entry. That gave a NaN in
`test_svd_bidiagonal` (complex64, 2 x 64 x 64, a rank-deficient case) on
the HD 530 only: after six reflectors the rest of column 6 below the
diagonal held only subnormals, so a part's largest entry was subnormal, and
where subnormals are flushed to zero the scaled squares came out 0/0. The
per-entry divisions also made float64 square QR 6 to 10% slower than DOT
and UPD there.

Each part now takes two passes, as DOT does for the whole column: its
largest entry first (a workgroup reduction), then the squares scaled by one
reciprocal formed by thread 0 (per-lane float64 divisions came out infinite
in partly active SIMD threads on the UHD 620). A part whose largest entry
is subnormal counts as zero, as DOT counts such a column.
`test_qr_subnormal_columns` builds such columns directly; it gave NaNs with
the first version on the HD 530.

## Measurements

`geqrf`, ms, two dispatches per column (`TORCH_VK_QR_STEP=0`) against one,
the better of three runs alternating the two, both on M180's workgroup
limits.

HD 530 (Linux, Mesa):

| matrices | size | float32, two | float32, one | float64, two | float64, one |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 5.35 | 4.76 | 6.13 | 6.09 |
| 1 | 4096 x 64 | 10.4 | 8.18 | 13.7 | 12.2 |
| 1 | 16384 x 64 | 39.8 | 29.9 | 55.4 | 47.6 |
| 1 | 65536 x 64 | 209 | 154 | 272 | 227 |
| 1 | 256 x 256 | 15 | 14.3 | 21.8 | 21 |
| 1 | 512 x 512 | 38.9 | 38.9 | 59.3 | 61.4 |
| 1 | 1024 x 1024 | 107 | 101 | 203 | 204 |
| 1 | 2048 x 2048 | 393 | 362 | 1009 | 984 |
| 16 | 4096 x 64 | 163 | 133 | 241 | 219 |
| 4 | 1024 x 1024 | 235 | 215 | 553 | 535 |

AMD iGPU (Windows):

| matrices | size | float32, two | float32, one | float64, two | float64, one |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 2.93 | 2.22 | 4.89 | 3.62 |
| 1 | 4096 x 64 | 5.88 | 3.96 | 11.5 | 9.47 |
| 1 | 16384 x 64 | 24.7 | 16.3 | 56 | 42.3 |
| 1 | 65536 x 64 | 116 | 74.3 | 244 | 170 |
| 1 | 256 x 256 | 8.68 | 8.1 | 12 | 10 |
| 1 | 512 x 512 | 23.4 | 19.8 | 32.1 | 28.4 |
| 1 | 1024 x 1024 | 64.1 | 52.9 | 94.9 | 80.6 |
| 1 | 2048 x 2048 | 202 | 160 | 411 | 353 |
| 16 | 4096 x 64 | 82.8 | 66.7 | 190 | 143 |
| 4 | 1024 x 1024 | 142 | 133 | 253 | 227 |

On the AMD iGPU every case gains, 7 to 36%. On the HD 530 panels of 4096
rows and more gain 9 to 26%, and 1024 x 64 up to 11%; square matrices
change by at most 4% (float64 512 x 512 is the slowest, 61.4 against 59.3
ms).

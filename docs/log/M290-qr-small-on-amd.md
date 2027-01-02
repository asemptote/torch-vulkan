# M290: QR's one-dispatch route on AMD GPUs, by batch and columns

#52 item 3, after M228. M228's SMALL (the whole QR of a matrix of up to
64 rows and 64 columns in one dispatch, 64 lanes a matrix, four matrices a
workgroup) was timed on the AMD iGPU (680M) only while that GPU's fast
memory had run out (M266), and those timings were mixed. Re-timed with its
memory fast again (a copy check first: 62 to 65 GB/s with up to 768 MB
held), quiet, a fresh process for each route, the two alternating, two
rounds, `qr` of B matrices of n x n (ms, the two rounds):

| dtype | B x n | panels | SMALL |
|---|---|--:|--:|
| float32 | 64 x 64 | 3.9, 4.5 | 3.1, 3.6 |
| float32 | 256 x 48 | 8.0, 7.3 | 5.5, 5.6 |
| float32 | 256 x 64 | 12.9, 17.1 | 12.9, 13.0 |
| float32 | 512 x 48 | 13.3, 15.5 | 11.9, 15.3 |
| float32 | 512 x 64 | 22.3, 21.3 | 24.8, 23.6 |
| float32 | 1024 x 32 | 9.2, 10.3 | 6.4, 6.2 |
| float32 | 1024 x 48 | 24.2, 22.8 | 22.5, 22.6 |
| float32 | 1024 x 64 | 40.3, 40.2 / 41.8, 40.9 | 46.3, 46.5 / 46.4, 46.9 |
| float64 | 256 x 48 | 15.5, 16.3 | 16.4, 15.9 |
| float64 | 512 x 48 | 30.3, 30.8 | 30.8, 30.8 |
| float64 | 512 x 64 | 56.8, 57.1 | 59.4, 59.8 |
| float64 | 1024 x 48 | 58.3, 58.6 | 60.4, 60.1 |
| float64 | 1024 x 64 | 110.9, 108.6 | 116.6, 116.2 |

(1024 x 64 float32 was timed in two separate series.) SMALL is faster
for few matrices, or few columns, where the panels leave that GPU idle,
and slower for many matrices of 48 columns or more, where they do not:
by 11 to 15% in float32 at 64 columns and 512 or 1024 matrices, by 3 to 6%
in float64. On the HD 530 M228 found SMALL faster (QR within `lstsq` of
1024 of 64 x 64 float32, traced: 60 ms against 157), so the rule is for
AMD GPUs only.

On AMD GPUs `geqrf` now takes the panels for matrices of 48 columns or
more when the batch has at least 2^15 columns in all (512 of 64 columns,
683 of 48), and SMALL otherwise, as before; `TORCH_VK_QR_SMALL=1` takes
SMALL for every batch there, and `=0` the panels for every batch, on any
GPU. The bound leaves SMALL where it was faster or the same (64 or 256
matrices, and 32 columns at any batch) and takes the panels where they
were faster (float32 512 and 1024 of 64 columns) or within a few per cent
(1024 of 48: float32 the same, float64 3% faster by panels).

## Tests

`test_qr_panel_routes` runs the QR tests again with
`TORCH_VK_QR_SMALL=1` (SMALL for every batch, which on AMD GPUs is not
the default for the 257 and 300 matrices of 64 x 64 in `test_qr_small`),
beside `=0`.

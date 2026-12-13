# M180: The QR panel on few workgroups

#52. `geqrf`'s panel (#62, `shaders/geqrf.slang`) takes two dispatches per
column, DOT and UPD, on a workgroup per 256 rows. Every DOT workgroup forms
the column's reflector from all of the column's rows (its largest part,
then its scaled norm), and every UPD workgroup adds up every workgroup's
partial sums. Both grow with the number of workgroups times the rows, so a
panel's time grew with the square of its rows: on the HD 530 a 16384 x 64
matrix took 113 ms and a 65536 x 64 one 1.9 s.

## Chunks

As LU's STEP in M137: DOT and UPD now take `chunks` chunks of 256 rows per
workgroup, on at most as many workgroups per matrix as LU's (the GPU's
compute units, at least 16, for fewer than 4 matrices and no limit for
more; 8 shared by the batch where the count is unknown);
`TORCH_VK_QR_GROUPS=n` sets n per matrix. A workgroup forms v for one chunk
of its rows at a time in shared memory and keeps one running sum per column
over its chunks; UPD updates its rows a chunk at a time. The reflectors are
the same; a workgroup's partial sums now cover more rows, so the order of
the additions, and the last bits of the result, can change with the limit.

The best limit was the same as LU's: 8 on the HD 530 (65536 x 64: 208 ms at
8, 271 at 16, 309 at 4) and 16 on the AMD iGPU (65536 x 64: 113 ms at 16,
133 at 8, 129 at 64). Square matrices up to 2048 had at most 8 workgroups
already and do not change.

## Measurements

`geqrf`, ms, the limit off (`TORCH_VK_QR_GROUPS=1000000`) against the
default, the better of two runs alternating the two.

HD 530 (Linux, Mesa):

| matrices | size | float32, off | float32, default | float64, off | float64, default |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 5.95 | 5.44 | 5.89 | 5.77 |
| 1 | 4096 x 64 | 12.5 | 10.4 | 16.2 | 13.1 |
| 1 | 16384 x 64 | 110 | 40 | 146 | 57.4 |
| 1 | 65536 x 64 | 1869 | 232 | 2445 | 280 |
| 1 | 1024 x 1024 | 106 | 106 | 200 | 200 |
| 1 | 2048 x 2048 | 387 | 402 | 1006 | 1006 |
| 16 | 4096 x 64 | 187 | 166 | 277 | 248 |
| 4 | 1024 x 1024 | 229 | 230 | 560 | 555 |

AMD iGPU (Windows; the better of three runs, as another program was
loading the GPU at times):

| matrices | size | float32, off | float32, default | float64, off | float64, default |
|--:|--|--:|--:|--:|--:|
| 1 | 1024 x 64 | 3.65 | 2.97 | 5.14 | 4.85 |
| 1 | 4096 x 64 | 9.24 | 5.93 | 11.8 | 11.4 |
| 1 | 16384 x 64 | 33 | 24.8 | 94.2 | 56.3 |
| 1 | 65536 x 64 | 369 | 111 | 985 | 226 |
| 1 | 1024 x 1024 | 67.1 | 65.7 | 101 | 101 |
| 1 | 2048 x 2048 | 211 | 206 | 442 | 418 |
| 16 | 4096 x 64 | 87.3 | 83.1 | 206 | 191 |
| 4 | 1024 x 1024 | 149 | 140 | 266 | 253 |

Tall panels gain 1.3x to 8x; square matrices, whose panels have at most
8 workgroups already, are unchanged within the noise (2048 x 2048 float32
on the HD 530, 387 against 402 ms, is within its run-to-run spread).

# M183: Small eigh in one kernel: only for 3 x 3

#52, item 3, after M182. `eigh` of 2 x 2 and 3 x 3 matrices uses Jacobi
(`shaders/factor.slang`'s EIG_COLS and EIG_ROWS): two dispatches per round
and a host read after every sweep. From 4 x 4 up it uses the tridiagonal
reduction and QL, and Jacobi again only if QL does not converge.

## One kernel

EIG_SMALL does for Jacobi eigenvalues what M182's SVD_SMALL does for the
one-sided Jacobi SVD:

- One workgroup per matrix.
- Each round's pairs run at once, with barriers between the column and row
  halves of a round.
- Up to 8 sweeps run in the kernel. The kernel tests for convergence as the
  host loop does: once the off-diagonal part is below eps |A|_F, one more
  sweep. It then writes the matrix's status, and later dispatches skip it.
- A dispatch takes at most about 2^28 entry updates.

## Where it lost

It was slower than the tridiagonal reduction and QL from 8 x 8 up on the
HD 530. Each round takes three barriers and reads and writes the whole
matrix in memory, while QL works on two vectors. `eigh`, ms:

| matrices | size | float32, QL | float32, EIG_SMALL | float64, QL | float64, EIG_SMALL |
|--:|--|--:|--:|--:|--:|
| 256 | 8 x 8 | 15.4 | 18.8 | 21.9 | 25.2 |
| 256 | 16 x 16 | 30.0 | 51.9 | 55.7 | 159 |
| 256 | 32 x 32 | 89.7 | 164 | 173 | 434 |
| 1 | 32 x 32 | 15.7 | 16.2 | 15.8 | 26.0 |

So the routes stay as they were. EIG_SMALL takes 3 x 3 matrices, which
used Jacobi already, and the fallback when QL does not converge, up to
32 x 32. It does not take 2 x 2: there a single round converges at once,
and large batches were faster with a dispatch per half round (60000
matrices in float32: 55.6 against 82.6 ms). `TORCH_VK_EIGH_SMALL=0` takes
the dispatches per half round.

## Measurements

`eigh` of 3 x 3 matrices, ms, `TORCH_VK_EIGH_SMALL=0` (a dispatch per half
round) against the default, the better of three runs alternating the two.

HD 530 (Linux, Mesa):

3168 passed, 176 skipped, 55 warnings in 409.23s (0:06:49)
| matrices | size | float32, half rounds | float32, one kernel | float64, half rounds | float64, one kernel |
|--:|--|--:|--:|--:|--:|
| 1 | 3 x 3 | 3.06 | 1.35 | 3.92 | 1.34 |
| 256 | 3 x 3 | 10 | 4.75 | 22.7 | 7.55 |
| 4096 | 3 x 3 | 33.2 | 20.9 | 78.2 | 57.8 |
| 60000 | 3 x 3 | 3329 | 305 | 8389 | 840 |

AMD iGPU (Windows):

| matrices | size | float32, half rounds | float32, one kernel | float64, half rounds | float64, one kernel |
|--:|--|--:|--:|--:|--:|
| 1 | 3 x 3 | 1.06 | 0.612 | 1.21 | 0.647 |
| 256 | 3 x 3 | 1.41 | 0.777 | 2.27 | 1.51 |
| 4096 | 3 x 3 | 6.12 | 3.58 | 21.6 | 17.9 |
| 60000 | 3 x 3 | 257 | 34.1 | 1394 | 157 |

Every case gains, 1.2x to 11x; most for large batches, where each sweep
by half rounds waited for the host.

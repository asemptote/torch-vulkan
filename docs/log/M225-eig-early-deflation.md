# M225: aggressive early deflation in eig's multishift QR

#52, after M224. M224's chains of shifts deflated little a pass: at 512
rows about four passes of 32 shifts for each 30 or so eigenvalues, so about
seven shifts an eigenvalue. Aggressive early deflation (Braman, Byers and
Mathias; LAPACK's `zlaqr3`) finds a pass's converged eigenvalues at the
bottom of the active block before the chain runs, so fewer passes and
fewer windows each.

## What a pass does now

Before each chain (`eig_multishift_qr` in `dense.cpp`), on the active block
[l, hi] of N rows with m shifts:

1. The trailing window of nw = min(N - 1, 3 m / 2) rows (48 at 32 shifts)
   is copied to T, with V = I, and reduced to Schur form by QR's
   single-shift sweeps on one workgroup (`eig` QR, as M224's shift block:
   a budget of 4 nw sweeps, up to 8 dispatches), V accumulating the
   rotations.
2. The spike s = H[kw, kw - 1] conj(V[0, :]) (kw the window's first row)
   is what H's column kw - 1 becomes in the window's new basis. Its
   trailing run of entries with |s_i| at most ulp |T_ii| (or the smallest
   normal number) are converged: those nd eigenvalues deflate at once.
   Only the trailing run, not `zlaqr3`'s reordering of the Schur form to
   bring converged ones down past unconverged ones (left for later).
3. If any deflated, the rest of the window (k = nw - nd rows), with its
   spike, is reduced back to Hessenberg form (`eig` HESSENBERG on the
   (k + 1) x (k + 1) matrix [0 0; s T_k]), its Q applied to T's block
   right of it and to V's first k columns; T and the spike are written
   back into H, and V applied to H's rows right of the window, its columns
   above it and Z's columns by M224's APPLY. hi moves up by nd.
4. If more than 14% of the window deflated (`zlaqr0`'s nibble), or the
   block is down to under 48 rows, the pass ends there: SCAN again.
   Otherwise the chain's shifts are the window's m undeflated eigenvalues
   nearest its bottom, sorted as before, and the chain runs as in M224.
   After 6 passes without deflation the ad hoc shifts are taken as before.

The window's QR, the spike's test and the reduction are small (48 rows);
the products and copies around them are torch ops on the vk device.

## Timings

`eig`, one matrix, HD 530, ms, M224 → with early deflation, the two builds
alternating, two rounds:

| n | float32 | float64 |
|--:|---|---|
| 512 | 2282 → 2087, 2133 → 2016 | 4897 → 4538, 4887 → 4406 |
| 1024 | 14246 → 11051, 14147 → 11002 | 30312 → 25449, 30851 → 25378 |

About 8% faster at 512 rows, 22% (float32) and 17% (float64) at 1024.

AMD iGPU, the same runs, the machine otherwise idle (no builds; its CPU 0
to 15% busy):

| n | float32 | float64 |
|--:|---|---|
| 512 | 1295 → 1131, 1287 → 1142 | 2844 → 2894, 2825 → 2870 |
| 1024 | 6612 → 4479, 6481 → 4550 | 17239 → 13895, 17308 → 13896 |

12% faster at 512 rows in float32, 2% slower in float64 (the window's
own steps, host-driven, against fewer passes); 31% (float32) and 20%
(float64) faster at 1024.

## Where the time goes

At 1024 rows, traced (each launch waited for), M224 → M225:

| | float32 | float64 |
|---|---|---|
| passes (SCAN) | 504 → 244 | 604 → 284 |
| chain windows (CHASE) | 1597 → 945 | 2017 → 1412 |
| APPLY's time, ms | 6726 → 5359 | 19021 → 14128 |
| CHASE's time, ms | 2784 → 1880 | 5006 → 3526 |

Half the passes and a third fewer windows. The early deflation's own small
torch ops (copies, products for Q, the spike's test) add about 2.0 s
(float32) and 2.1 s (float64) to the traced run, much of it the waiting the
trace adds to each launch; less untraced. The reduction by columns
(M222's RIGHT, 5.7 and 6.4 s) is now about as large as APPLY in float32.

Each kernel's longest dispatch at 1024 rows (float32, float64): APPLY 18
and 28 ms, CHASE 9 and 12 ms, QR 28 and 42 ms, HESSENBERG (the window's
reduction) 6 and 3 ms, the products 21 and 84 ms. eig's longest is still
M223's back substitution, 75 and 95 ms. The runtime's 500 ms warning did
not appear. On the AMD iGPU: APPLY 0.7 and 4.0 ms, CHASE 3.1 and 5.9 ms, QR
9.8 and 32 ms, the reduction by columns 33 and 11 ms, the back
substitution 38 and 58 ms (eig's longest there). (A trace gap of about 2 s after one `cbinary` launch, in M224's
trace too, is a first-use cost near eig's end, not a dispatch: after one
eig in the same process, the largest gap at 512 rows is 40 ms.)

## Accuracy

Against the CPU (eigenvalues to the nearest CPU one, and |A V - V W|, over
|A| n eps; random matrices) at 512 rows: float32 4.9 and 0.57, float64 2.9
and 0.35, complex64 5.3 and 0.62, as M224's or better. 100 and 260 rows
(the multishift route forced) likewise.

## Left for later

- `zlaqr3`'s reordering of the window's Schur form (`ztrexc`), so a
  converged eigenvalue above an unconverged one deflates too.
- The early deflation's small steps as kernels rather than torch ops,
  and a larger window when many deflate.
- A blocked Hessenberg reduction (`gehrd`), now about a third of the
  time at 1024 rows.
- APPLY at a better share of the GPU's throughput.

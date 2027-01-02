"""Checks torch.exp, log, exp2, log2, log10, expm1, log1p, sinh, cosh, tanh,
asinh, acosh, atanh, erf, erfc, sin, cos, tan, atan, asin and acos on device
"vk" (float32) against the correctly rounded result for every float32 input (#54,
shaders/_cr32.slang).

    python tools/dev/cr32_check.py exp [--chunks 0:256]
    python tools/dev/cr32_check.py exp --chunks 0:16 --dump DIR
    python tools/dev/cr32_check.py exp --chunks 0:256 --compare DIR --jobs 8

The 2^32 bit patterns are taken in 256 chunks of 2^24. The GPU part takes
milliseconds a chunk and the reference most of the time, so --dump only
saves vk's results (DIR/exp-NNN.npy, 64 MB a chunk) and --compare checks
them against the reference on the CPU, in parallel, deleting each file once
it is checked.

The reference is numpy's float64 function rounded to float32; where the
float64 value lies within 2^-44 (relative) of a float32 rounding boundary, so
that float64's own error could decide the rounding, mpmath decides it at 200
bits. Prints the mismatches (input, vk, reference) and a count per chunk
range. --ulps also reports the worst distance, in ulps, from the correctly
rounded result (for measuring an approximation, not a pass/fail check).
"""

import argparse
import math
import multiprocessing
import os
import sys

import mpmath
import numpy as np

mpmath.mp.prec = 200
NUMPY = {"exp": np.exp, "log": np.log, "exp2": np.exp2, "log2": np.log2, "log10": np.log10,
         "expm1": np.expm1, "log1p": np.log1p, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
         "sin": np.sin, "cos": np.cos, "tan": np.tan, "atan": np.arctan, "asin": np.arcsin, "acos": np.arccos, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
         "erf": lambda d: np.frompyfunc(math.erf, 1, 1)(d).astype(np.float64),  # (libm's, under an ulp)
         "erfc": lambda d: np.frompyfunc(math.erfc, 1, 1)(d).astype(np.float64)}
MPMATH = {"exp": mpmath.exp, "log": mpmath.log, "exp2": lambda v: mpmath.power(2, v),
          "log2": lambda v: mpmath.log(v, 2), "log10": mpmath.log10, "expm1": mpmath.expm1,
          "log1p": mpmath.log1p, "sinh": mpmath.sinh, "cosh": mpmath.cosh, "tanh": mpmath.tanh,
          "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan, "atan": mpmath.atan, "asin": mpmath.asin, "acos": mpmath.acos, "asinh": mpmath.asinh, "acosh": mpmath.acosh, "atanh": mpmath.atanh,
          "erf": mpmath.erf, "erfc": mpmath.erfc}
CHUNK = 1 << 24


def reference(fn, x):
    """float32 bits of fn(x), correctly rounded; x float32 (finite)."""
    with np.errstate(all="ignore"):
        d = NUMPY[fn](x.astype(np.float64))
        f = d.astype(np.float32)
    # the two rounding boundaries around f, in float64 (exact)
    f64 = f.astype(np.float64)
    lo = np.nextafter(f, np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(f, np.float32(np.inf)).astype(np.float64)
    with np.errstate(all="ignore"):
        mid_lo = (f64 + lo) / 2
        mid_hi = (f64 + hi) / 2
        big = np.copysign(np.float64(2.0**128 - 2.0**103), d)  # the overflow boundary (sinh's on either side)
        mid_hi = np.where(np.isinf(hi) | np.isinf(f64), big, mid_hi)
        mid_lo = np.where(np.isinf(f64), big, mid_lo)
        tol = np.abs(d) * 2.0**-44 + 1e-320
        risky = np.isfinite(d) & ((np.abs(d - mid_lo) <= tol) | (np.abs(d - mid_hi) <= tol))
    out = f.view(np.uint32).copy()
    for i in np.nonzero(risky)[0]:
        out[i] = exact_bits(fn, float(x[i]))
    return out, int(risky.sum())


def exact_bits(fn, x):
    v = MPMATH[fn](mpmath.mpf(x))
    c = np.float32(float(v))  # within an ulp or so; pick among its neighbours exactly
    best = None
    for cand in (np.nextafter(c, np.float32(-np.inf)), c, np.nextafter(c, np.float32(np.inf))):
        if not np.isfinite(cand):
            continue
        err = abs(mpmath.mpf(float(cand)) - v)
        if best is None or err < best[0]:
            best = (err, cand)
    r = best[1]
    if fn in ("exp", "exp2", "expm1", "sinh", "cosh") and abs(v) >= mpmath.mpf(2) ** 128 * (1 - mpmath.mpf(2) ** -25):
        r = np.float32(np.inf) if v > 0 else np.float32(-np.inf)
    return np.array([r], np.float32).view(np.uint32)[0]


def inputs(fn, c):
    u = np.arange(c * CHUNK, (c + 1) * CHUNK, dtype=np.uint64).astype(np.uint32)
    x = u.view(np.float32)
    if fn == "acosh":
        dom = x >= 1
    elif fn in ("atanh", "asin", "acos"):
        dom = np.abs(x) <= 1
    elif fn.startswith("exp") or fn in ("sin", "cos", "tan", "atan", "sinh", "cosh", "tanh", "asinh", "erf", "erfc"):
        dom = True
    else:
        dom = x > (-1 if fn == "log1p" else 0)
    keep = np.isfinite(x) & dom
    return x[keep]


def vk_bits(fn, x, split=CHUNK):
    """vk's results for x, at most `split` inputs a dispatch (--split: keeps each
    dispatch short on a slow GPU, or with a slow path forced)"""
    import torch  # (only here: --compare's workers never touch the GPU)

    import torch_vulkan  # noqa: F401
    f = getattr(torch, fn)
    return np.concatenate([f(torch.from_numpy(x[i:i + split]).to("vk")).cpu().numpy().view(np.uint32)
                           for i in range(0, x.size, split)])


def ordered(b):
    """float32 bits as integers in the floats' order (adjacent floats differ by 1)"""
    i = b.astype(np.int64)
    return np.where(i >= 1 << 31, (1 << 31) - i, i)


def compare(fn, x, got):
    """(lines describing up to 5 mismatches, mismatches, inputs decided by mpmath,
    (worst ulps from the correctly rounded result, its input))"""
    want, r = reference(fn, x)
    diff = np.nonzero(got != want)[0]
    worst = (0, None)
    if diff.size:
        u = np.abs(ordered(got[diff]) - ordered(want[diff]))
        j = int(np.argmax(u))
        worst = (int(u[j]), float(x[diff[j]]))
    lines = [f"  {fn}({x[i]!r} = 0x{x.view(np.uint32)[i]:08x}): vk 0x{got[i]:08x} "
             f"({got[i:i + 1].view(np.float32)[0]!r}), want 0x{want[i]:08x} ({want[i:i + 1].view(np.float32)[0]!r})"
             for i in diff[:5]]
    return lines, int(diff.size), r, worst


def compare_file(job):
    fn, c, path = job
    got = np.load(path)
    out = compare(fn, inputs(fn, c), got)
    os.remove(path)
    return c, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fn", choices=list(NUMPY))
    ap.add_argument("--chunks", default="0:256")
    ap.add_argument("--dump", metavar="DIR", help="only save vk's results, one .npy a chunk")
    ap.add_argument("--compare", metavar="DIR", help="check saved results (no GPU)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--ulps", action="store_true", help="also report the worst distance in ulps")
    ap.add_argument("--split", type=int, default=24, metavar="N", help="at most 2^N inputs a dispatch (default 24)")
    a = ap.parse_args()
    c0, c1 = (int(v) for v in a.chunks.split(":"))
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        for c in range(c0, c1):
            x = inputs(a.fn, c)
            if x.size:
                np.save(os.path.join(a.dump, f"{a.fn}-{c:03d}.npy"), vk_bits(a.fn, x, 1 << a.split))
        print(f"{a.fn} chunks {c0}:{c1}: saved")
        return
    if a.compare:
        jobs = [(a.fn, c, os.path.join(a.compare, f"{a.fn}-{c:03d}.npy")) for c in range(c0, c1)]
        jobs = [j for j in jobs if os.path.exists(j[2])]
        with multiprocessing.Pool(a.jobs) as pool:
            results = sorted(pool.imap_unordered(compare_file, jobs))
        done = [c for c, _ in results]
    else:
        results = []
        for c in range(c0, c1):
            x = inputs(a.fn, c)
            if x.size:
                results.append((c, compare(a.fn, x, vk_bits(a.fn, x, 1 << a.split))))
        done = list(range(c0, c1))
    bad = sum(r[1][1] for r in results)
    risky = sum(r[1][2] for r in results)
    for _, (lines, *_) in results:
        for line in lines[: 0 if a.ulps else 5]:
            print(line)
    print(f"{a.fn} chunks {c0}:{c1}: {len(done)} checked, {bad} wrong, {risky} decided by mpmath")
    if a.ulps and bad:
        u, xi = max((r[1][3] for r in results), key=lambda w: w[0])  # (by ulps: a chunk with none wrong has no x)
        print(f"{a.fn} chunks {c0}:{c1}: worst {u} ulps from the correctly rounded result, at x = {xi!r}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Checks torch.atan2 on device "vk" (float32) against the correctly rounded
result over sets of input pairs (#54, M218, shaders/_cr32.slang).

    python tools/dev/cr32_atan2_check.py --set core --pairs 4e7 [--seed 0]
    python tools/dev/cr32_atan2_check.py --set all --pairs 1e6

There are 2^64 pairs, so this is evidence, not proof: correctness rests on
atan2_cr32's rounding test and slow path. The sets (seeded, so a run can be
repeated):

- bits: both operands random bit patterns (every exponent, NaN, infinities);
- core: exponents within 34 of each other (the shared atan2 core, |D| <= 30,
  and the switches at 31), random significands and signs;
- steps: y/x at or next to the table's steps k/64, and x/y likewise;
- tiny: |y/x| under 2^-30 with x > 0 (the quotient, down to subnormal
  results), including y/x exactly halfway between two subnormals;
- edges: x < 0 with |y/x| near 2^-31 (the switch to pi) and |x/y| near
  2^-31 (to pi/2);
- special: every pair of +-0, +-inf, NaN, +-1, +-2^-149, +-FLT_MAX, +-pi.

The reference is numpy's float64 arctan2 rounded to float32; within 2^-44
(relative) of a float32 rounding boundary, mpmath decides at 256 bits, and a
value exactly on the boundary rounds toward zero (only y/x exactly halfway
between two subnormals lands there, and atan r < r for r > 0). Prints the
mismatches (y, x, vk, reference) and counts.
"""

import argparse

import mpmath
import numpy as np

mpmath.mp.prec = 256
SETS = ("bits", "core", "steps", "tiny", "edges", "special")
BATCH = 1 << 22


def f32(u):
    return np.asarray(u, np.uint32).view(np.float32)


def signs(rng, n):
    return rng.integers(0, 2, n).astype(np.uint32) << 31


def pairs(name, n, rng):
    """n pairs (y, x) of float32 for one set"""
    if name == "bits":
        return (f32(rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)),
                f32(rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)))
    if name == "core":
        ey = rng.integers(1, 255, n)
        ex = np.clip(ey + rng.integers(-34, 35, n), 1, 254)
        my, mx = rng.integers(0, 1 << 23, n), rng.integers(0, 1 << 23, n)
        return (f32((ey << 23 | my).astype(np.uint32) | signs(rng, n)),
                f32((ex << 23 | mx).astype(np.uint32) | signs(rng, n)))
    if name == "steps":
        x = np.abs(pairs("core", n, rng)[1])
        c = (rng.integers(1, 65, n) / 64).astype(np.float64)
        y = (x * c).astype(np.float32)
        y = f32(y.view(np.uint32) + rng.integers(-2, 3, n).astype(np.int64).astype(np.uint32))
        swap = rng.integers(0, 2, n).astype(bool)
        y, x = np.where(swap, x, y), np.where(swap, y, x)
        return f32(y.view(np.uint32) | signs(rng, n)), f32(x.view(np.uint32) | signs(rng, n))
    if name == "tiny":
        h = n // 4
        ex = rng.integers(100, 255, n)  # (x from 2^-27, so subnormal y are tiny against it too)
        x = f32((ex << 23 | rng.integers(0, 1 << 23, n)).astype(np.uint32))
        d = rng.integers(31, 300, n)  # y's exponent field below x's (subnormals below 1)
        ey = ex - d
        y = np.where(ey >= 1, (np.maximum(ey, 1) << 23 | rng.integers(0, 1 << 23, n)),
                     rng.integers(1, 1 << 23, n) >> np.clip(1 - ey, 0, 23))
        y = f32(np.maximum(y, 1).astype(np.uint32))
        # exactly halfway: x = 2^k, y = (2i + 1) 2^(k - 150), so y/x = (2i + 1) 2^-150
        k = rng.integers(1, 128, h)
        i = rng.integers(0, 1 << 22, h)
        x[:h] = np.ldexp(np.float32(1), k).astype(np.float32)
        y[:h] = np.ldexp((2 * i + 1).astype(np.float64), k - 150).astype(np.float32)
        return f32(y.view(np.uint32) | signs(rng, n)), x
    if name == "edges":
        y, x = pairs("core", n, rng)
        m = rng.integers(0, 1 << 23, n)
        e = rng.integers(40, 215, n)
        big = f32((e << 23 | m).astype(np.uint32))
        small = f32(((e + rng.integers(-33, -28, n)) << 23 | rng.integers(0, 1 << 23, n)).astype(np.uint32))
        half = rng.integers(0, 2, n).astype(bool)
        y = np.where(half, small, big)  # half: |y/x| small, x < 0 (near pi); else |x/y| small (near pi/2)
        x = np.where(half, -big, small)
        return f32(y.view(np.uint32) | signs(rng, n)), f32(x.view(np.uint32) | (~half * signs(rng, n)).astype(np.uint32))
    if name == "special":
        v = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0**-149, -2.0**-149,
                      3.4028234663852886e38, -3.4028234663852886e38, np.pi, -np.pi], np.float32)
        return np.repeat(v, v.size), np.tile(v, v.size)
    raise ValueError(name)


def exact_bits(y, x):
    v = mpmath.atan2(mpmath.mpf(float(y)), mpmath.mpf(float(x)))
    c = np.float32(float(v))
    lo, hi = np.nextafter(c, np.float32(-np.inf)), np.nextafter(c, np.float32(np.inf))
    best = None
    for cand in (lo, c, hi):
        err = abs(mpmath.mpf(float(cand)) - v)
        # on a boundary: toward zero (atan r < r for r > 0: only exact halfway quotients land here)
        key = (err, abs(float(cand)))
        if best is None or key < best[0]:
            best = (key, cand)
    return np.array([best[1]], np.float32).view(np.uint32)[0]


def reference(y, x):
    """float32 bits of atan2(y, x), correctly rounded, and how many mpmath decided"""
    with np.errstate(all="ignore"):
        d = np.arctan2(y.astype(np.float64), x.astype(np.float64))
        f = d.astype(np.float32)
        f64 = f.astype(np.float64)
        mid_lo = (f64 + np.nextafter(f, np.float32(-np.inf)).astype(np.float64)) / 2
        mid_hi = (f64 + np.nextafter(f, np.float32(np.inf)).astype(np.float64)) / 2
        tol = np.abs(d) * 2.0**-44 + 1e-320
        risky = np.isfinite(d) & (d != 0) & ((np.abs(d - mid_lo) <= tol) | (np.abs(d - mid_hi) <= tol))
    out = f.view(np.uint32).copy()
    for i in np.nonzero(risky)[0]:
        out[i] = exact_bits(y[i], x[i])
    return out, int(risky.sum())


def vk_bits(y, x, split=BATCH):
    import torch

    import torch_vulkan  # noqa: F401
    return np.concatenate([torch.atan2(torch.from_numpy(y[i:i + split]).to("vk"), torch.from_numpy(x[i:i + split]).to("vk"))
                           .cpu().numpy().view(np.uint32) for i in range(0, y.size, split)])


def same(got, want):
    nan = (got & 0x7fffffff) > 0x7f800000
    return np.where(nan, (want & 0x7fffffff) > 0x7f800000, got == want)


def check(name, n, seed, split=BATCH):
    """(mismatch lines, mismatches, pairs, decided by mpmath)"""
    rng = np.random.default_rng([seed, SETS.index(name)])
    bad, total, r, lines = 0, 0, 0, []
    left = n
    while left > 0:
        m = min(left, BATCH)
        left -= m
        y, x = pairs(name, m, rng)
        got = vk_bits(y, x, split)
        want, rr = reference(y, x)
        diff = np.nonzero(~same(got, want))[0]
        bad += diff.size
        total += y.size
        r += rr
        lines += [f"  atan2({y[i]!r}, {x[i]!r}): vk 0x{got[i]:08x} ({got[i:i + 1].view(np.float32)[0]!r}), "
                  f"want 0x{want[i]:08x} ({want[i:i + 1].view(np.float32)[0]!r})" for i in diff[:5 - len(lines)]]
    return lines, bad, total, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS + ("all",), default="all")
    ap.add_argument("--pairs", type=float, default=1e6, help="pairs a set (special: all 169)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", type=int, default=22, metavar="N", help="at most 2^N pairs a dispatch (default 22)")
    a = ap.parse_args()
    for name in SETS if a.set == "all" else (a.set,):
        lines, bad, total, r = check(name, 169 if name == "special" else int(a.pairs), a.seed, 1 << a.split)
        print("\n".join(lines + [f"atan2 {name}: {total} pairs, {bad} wrong, {r} decided by mpmath"]), flush=True)


if __name__ == "__main__":
    main()

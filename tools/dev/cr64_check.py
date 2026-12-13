"""Checks torch.exp and torch.log on device "vk" (float64) against the
correctly rounded result, on random samples (#54, shaders/_cr64.slang).

    python tools/dev/cr64_check.py exp --n 1000000 --dump DIR
    python tools/dev/cr64_check.py exp --n 1000000 --compare DIR --jobs 4

Float64 has too many inputs to check them all, so the samples cover each
function's range evenly by bit pattern (every exponent equally) and by
value, plus the regions near the special cases (|x| tiny, near the
overflow and underflow limits, x near 1). --dump saves vk's results under
the GPU lock (seconds); --compare checks them against mpmath at 200 bits
on the CPU, in parallel, and prints the mismatches (input, vk, reference)
and the count.
"""

import argparse
import multiprocessing
import os
import sys

import mpmath
import numpy as np

mpmath.mp.prec = 200
MPMATH = {"exp": mpmath.exp, "log": mpmath.log}
TWO_1074 = mpmath.mpf(2) ** 1074


def samples(fn, n, seed=0):
    """n float64 inputs for fn, finite and in its domain."""
    rng = np.random.default_rng(seed)
    k = n // 4
    if fn == "exp":
        parts = [rng.uniform(-745.2, 709.79, k),                                  # by value
                 np.sign(rng.uniform(-1, 1, k)) * 2.0 ** rng.uniform(-60, 9.47, k),  # by magnitude
                 rng.uniform(-745.2, -708.0, k),                                  # subnormal results
                 rng.uniform(-0.02, 0.02, n - 3 * k)]                             # near 0 (k = 0, 1, 2)
    else:
        bits = rng.integers(1, 0x7FF0000000000000, k, dtype=np.uint64)          # every exponent alike
        parts = [bits.view(np.float64),
                 np.exp(rng.uniform(-745, 709, k)),
                 1 + rng.uniform(-0.03, 0.03, k),                                 # near 1
                 rng.integers(1, 1 << 52, n - 3 * k, dtype=np.uint64).view(np.float64)]  # subnormals
    x = np.concatenate(parts)
    return x[np.isfinite(x) & ((x > 0) if fn == "log" else True)]


def exact(fn, x):
    """fn(x) correctly rounded to float64, subnormals included."""
    v = MPMATH[fn](mpmath.mpf(x))
    if v != 0 and abs(v) < mpmath.mpf(2) ** -1022:
        return float(mpmath.nint(v * TWO_1074)) * 2.0**-1074
    return float(v)


def _compare(args):
    fn, x, got = args
    bad = []
    for xi, gi in zip(x.tolist(), got.tolist()):
        ref = exact(fn, xi)
        if not (ref == gi or (ref != ref and gi != gi)):
            bad.append((xi, gi, ref))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fn", choices=sorted(MPMATH))
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", help="save vk's results here (needs the GPU)")
    ap.add_argument("--compare", help="check the results saved here against mpmath")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    x = samples(args.fn, args.n, args.seed)
    path = None if not (args.dump or args.compare) else os.path.join(
        args.dump or args.compare, f"{args.fn}-{args.seed}-{args.n}.npy")
    if not args.compare:
        import torch
        import torch_vulkan  # noqa: F401
        fn = getattr(torch, args.fn)
        got = fn(torch.from_numpy(x).to("vk")).cpu().numpy()
        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            np.save(path, got)
            print(f"{args.fn}: {len(x)} results saved")
            return
    else:
        got = np.load(path)
    parts = [(args.fn, a, b) for a, b in zip(np.array_split(x, args.jobs * 8), np.array_split(got, args.jobs * 8))]
    with multiprocessing.Pool(args.jobs) as pool:
        bad = [b for part in pool.map(_compare, parts) for b in part]
    for xi, gi, ref in bad[:20]:
        print(f"  x {xi!r} ({float(xi).hex()}): vk {gi!r}, correctly rounded {ref!r}")
    print(f"{args.fn}: {len(x)} checked, {len(bad)} wrong")
    if args.compare:
        os.remove(path)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

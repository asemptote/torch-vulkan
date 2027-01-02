"""Correctly rounded float32 exp, log, exp2, log2, log10, expm1, log1p, sinh,
cosh, tanh, asinh, acosh, atanh, erf, erfc, sin, cos, tan, atan, asin, acos
and atan2 (shaders/_cr32.slang, #54): a sample of inputs, the special values
and the edges of the ranges, against the correctly rounded result (float64
rounded once, mpmath where float64 alone could round the wrong way).
tools/dev/cr32_check.py checks every float32, tools/dev/cr32_atan2_check.py
larger sets of atan2's pairs."""

import os
import sys

import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "dev"))
cr32_check = pytest.importorskip("cr32_check")  # (needs mpmath)
import cr32_atan2_check  # noqa: E402


def sample(fn, n=1 << 20, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
    x = u.view(np.float32)
    def unif(a, b, m):
        return rng.uniform(a, b, m).astype(np.float32)
    if fn.startswith("exp"):
        # most of the interesting range, the subnormal results (exp, exp2) or
        # the -1 end (expm1), and around 0
        lo, sub, hi = {"exp": (-104, -87, 89), "exp2": (-150, -126, 128), "expm1": (-18, -10, 89)}[fn]
        x = np.concatenate([x[np.isfinite(x) & (np.abs(x) < 160)], unif(lo, hi, n // 4), unif(lo, sub, n // 8),
                            unif(-2.0**-10, 2.0**-10, n // 8), unif(-0.04, 0.04, n // 8)])
    elif fn in ("sinh", "cosh", "tanh"):
        # the overflow ends (sinh, cosh) or 1 (tanh), the switch to e^x/2 at
        # 17.5, and around 0 (the 2^-12 shortcut, expm1's series below 2^-5)
        x = np.concatenate([x[np.isfinite(x) & (np.abs(x) < 160)], unif(-90, 90, n // 4), unif(-20, 20, n // 8),
                            unif(-2.0**-10, 2.0**-10, n // 8), unif(-0.07, 0.07, n // 8)])
    elif fn in ("sin", "cos", "tan"):
        # every magnitude (the reduction's 64/pi window moves with the
        # exponent), the usual range, around 0 (the 2^-12 shortcut) and
        # near multiples of pi/64 (the table's steps, and the small results)
        k = rng.integers(-2000, 2000, n // 8)
        near = (k * (np.pi / 64)).astype(np.float32)
        x = np.concatenate([x[np.isfinite(x)], unif(-10, 10, n // 4), unif(-2.0**-10, 2.0**-10, n // 8),
                            near, np.nextafter(near, np.float32(np.inf)), unif(-1e6, 1e6, n // 8)])
    elif fn == "atan":
        # around 0 (the 2^-12 shortcut), the table's steps k/64 and their
        # reciprocals (atan's reduction above 1), 1, and up to the 2^26 switch
        k = rng.integers(1, 65, n // 8).astype(np.float32) / 64
        x = np.concatenate([x[np.isfinite(x)], unif(-10, 10, n // 4), unif(-2.0**-10, 2.0**-10, n // 8), k,
                            np.nextafter(k, np.float32(0)), (1 / k).astype(np.float32), unif(-1e8, 1e8, n // 8)])
    elif fn in ("asin", "acos"):
        # around 0 (asin's 2^-12 shortcut, acos's 2^-26), 1/2 (where 1 - a^2
        # becomes exact), 1/sqrt 2 (where atan2's arguments swap), 1 (small
        # sqrt(1 - a^2)), and the a with a / sqrt(1 - a^2) or its reciprocal at
        # the table's steps k/64
        c = rng.integers(1, 65, n // 8) / 64
        k = np.concatenate([c / np.sqrt(1 + c * c), 1 / np.sqrt(1 + c * c)]).astype(np.float32)
        x = np.concatenate([x[np.abs(x) <= 1], unif(-1, 1, n // 4), unif(-2.0**-10, 2.0**-10, n // 8),
                            unif(-2.0**-24, 2.0**-24, n // 16), unif(0.49, 0.51, n // 16), unif(0.70, 0.72, n // 16),
                            unif(0.9999, 1, n // 8), k, -np.nextafter(k, np.float32(0))])
    elif fn == "asinh":
        # around 0 (the 2^-12 shortcut), the switch to ln 2a at 2^12, and 2^40
        # (where 1/(4a^2) is dropped on the slow path)
        x = np.concatenate([x[np.isfinite(x)], unif(-10, 10, n // 4), unif(-2.0**-10, 2.0**-10, n // 8),
                            unif(4000, 4200, n // 8), unif(-1.2e12, -1e12, n // 16)])
    elif fn == "acosh":
        # just above 1 (results from 2^-11), the switch at 2^12, and 2^40
        x = np.concatenate([x[x >= 1], unif(1, 1.001, n // 4), unif(1, 10, n // 8), unif(4000, 4200, n // 8),
                            unif(1e12, 1.2e12, n // 16)])
    elif fn == "atanh":
        # around 0 (the 2^-12 shortcut), 1/2 (where 1 - a becomes exact) and 1
        x = np.concatenate([x[np.abs(x) <= 1], unif(-1, 1, n // 4), unif(0.99, 1, n // 8), unif(0.49, 0.51, n // 8),
                            unif(-2.0**-10, 2.0**-10, n // 8)])
    elif fn == "erf":
        # around 0 (the 2^-13 shortcut), the 1/8 intervals, and where erf
        # reaches 1 (3.9192)
        x = np.concatenate([x[np.isfinite(x) & (np.abs(x) < 8)], unif(-4, 4, n // 4), unif(-2.0**-10, 2.0**-10, n // 8),
                            unif(3.8, 3.95, n // 8)])
    elif fn == "erfc":
        # the 1/8 intervals either side of 1/2 (1 - erf, then e^(-x^2)
        # erfcx), where erfc reaches 2 (-3.8325), the subnormal results
        # (above 9.19) and 0 (10.0542), and around 0
        x = np.concatenate([x[np.isfinite(x) & (np.abs(x) < 12)], unif(-4, 11, n // 4), unif(0.4, 0.6, n // 8),
                            unif(9, 10.1, n // 8), unif(-2.0**-10, 2.0**-10, n // 8)])
    elif fn == "log1p":
        x = np.concatenate([x[np.isfinite(x) & (x > -1)], unif(-1, -0.98, n // 8), unif(-0.04, 0.04, n // 4),
                            unif(-2.0**-10, 2.0**-10, n // 8)])
    else:
        x = np.concatenate([np.abs(x[np.isfinite(x) & (x != 0)]), unif(0.98, 1.02, n // 4),
                            (u[: n // 8] & 0x007fffff).view(np.float32)])  # subnormals
    keep = np.isfinite(x) & (x > (-1 if fn == "log1p" else 0) if fn.startswith("log") else True)
    keep &= x >= 1 if fn == "acosh" else (np.abs(x) <= 1 if fn in ("atanh", "asin", "acos") else True)
    return x[keep]


HYP_EDGES = [b | sign for b in (0x39800000, 0x397fffff, 0x39800001, 0x3d000000, 0x3c800000, 0x418c0000, 0x418bffff,
                                  0x418c0001, 0x42b30000, 0x42b2d4fb, 0x42b2d4fc, 0x42b2d4fd, 0x41102cb3, 0x41102cb2,
                                  0x41102cb4, 0x4111999a, 0x7f7fffff, 0x00000001, 0x3f800000)
             for sign in (0, 0x80000000)]
TRIG_EDGES = [b + d | sign for b in (0x39800000, 0x3cc90fdb, 0x3d490fdb, 0x3f490fdb, 0x3fc90fdb, 0x40490fdb,
                                     0x437ce5f1, 0x43fce5f1, 0x6f79be45, 0x7f7fffff, 0x00000001, 0x007fffff)
              for d in (-1, 0, 1) for sign in (0, 0x80000000) if not (b, d) in ((0x00000001, -1), (0x7f7fffff, 1))]
LOG_EDGES = [0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0x3f7fffff, 0x3f800001, 0x3f7c0000, 0x3f820000,
             0x3f7bffff, 0x3f820001, 0x402df854, 0x3fc00000, 0x3fbfffff, 0x41200000, 0x42c80000, 0x4e6e6b28,
             0x00400000, 0x40000000, 0x3f000000]
ACS_EDGES = [b + d | sign for b in (0x39800000, 0x32800000, 0x3f000000, 0x3f3504f3, 0x3f7fffff, 0x00000001)
             for d in (-1, 0, 1) for sign in (0, 0x80000000) if (b, d) != (0x00000001, -1)] + [0x3f800000, 0xbf800000]
EDGES = {
    "exp": [0x42b17217, 0x42b17218, 0xc2cff1b4, 0xc2cff1b5, 0xc2aeac4f, 0xc2aeac50, 0x33000000, 0xb3000000,
            0x33800000, 0xb3800000, 0x3f800000, 0xbf800000, 0x3f317218, 0x00000001, 0x80000001],
    # 128 and below, -150 (half of 2^-149) and above, -149, -126 and around, small integers
    "exp2": [0x43000000, 0x42ffffff, 0xc3160000, 0xc315ffff, 0xc3150000, 0xc2fc0000, 0xc2fbffff, 0xc2fc0001,
             0x3f800000, 0xbf800000, 0x40400000, 0x3f000000, 0x33000000, 0xb3000000, 0x00000001, 0x80000001],
    # the overflow and -1 ends, 2^-25 and +-2^-5 (where the series ends) and around them
    "expm1": [0x42b17217, 0x42b17218, 0xc18c0000, 0xc18bffff, 0x33000000, 0xb3000000, 0x33000001, 0xb3000001,
              0x3d000000, 0xbd000000, 0x3cffffff, 0xbcffffff, 0x3f800000, 0xbf800000, 0x00000001, 0x80000001],
    # -1 and above, 2^-25 and +-2^-6, around them, large values
    "log1p": [0xbf800000, 0xbf7fffff, 0xbf000000, 0x33000000, 0xb3000000, 0x33000001, 0xb3000001, 0x3c800000,
              0xbc800000, 0x3c7fffff, 0xbc7fffff, 0x3c800001, 0x7f7fffff, 0x4b800000, 0x00000001, 0x80000001],
    # 2^-12 and below, 2^-5 (twice that for tanh), 17.5 and 89.5 (the
    # branches), the overflow threshold 89.41599 (sinh, cosh) and around it,
    # where tanh reaches 1 (9.0109) and its cut-off 9.1, the extremes
    "sinh": HYP_EDGES,
    "cosh": HYP_EDGES,
    "tanh": HYP_EDGES,
    # 2^-13 (the shortcut) and around it, the edges of the 1/8 intervals at
    # 1/16, 3/16 and 3.9375, the largest x with erf x < 1 and the next,
    # subnormals and the smallest normal, either sign
    "erf": [b | sign for b in (0x39000000, 0x38ffffff, 0x39000001, 0x3d800000, 0x3d7fffff, 0x3e400000, 0x3e3fffff,
                               0x407c0000, 0x407ad444, 0x407ad445, 0x00000001, 0x007fffff, 0x00800000, 0x3f800000,
                               0x3f000000, 0x40000000, 0x7f7fffff)
            for sign in (0, 0x80000000)],
    # 1/2 (the switch to e^(-x^2) erfcx) and around it, the interval edges
    # at 0.5625 and 10.0625, where erfc reaches 2 and 0 and around them, the
    # smallest normal result's neighbourhood (9.194), 2^-26, either sign
    "erfc": [b | sign for b in (0x3f000000, 0x3effffff, 0x3f000001, 0x3f100000, 0x3f0fffff, 0x407547ca, 0x407547cb,
                                0x4120ddfb, 0x4120ddfc, 0x41200000, 0x41131ce0, 0x41131cdf, 0x32800000, 0x00000001, 0x3f800000,
                                0x40000000, 0x7f7fffff)
             for sign in (0, 0x80000000)],
    # 2^-12 (the shortcut) and around it, subnormals, pi/128, pi/64, pi/4,
    # pi/2, pi and their neighbours, main's worst inputs (478 ulps: 252.898
    # and 505.796, near multiples of pi), a large x near a multiple of pi/2
    # (16367173 2^72), the extremes, either sign
    "sin": TRIG_EDGES,
    "cos": TRIG_EDGES,
    "tan": TRIG_EDGES,  # (pi/2's neighbours the largest results below 2^12; main's worst, 757 ulps, at 252.898)
    # 2^-12 (the shortcut) and around it, 1/128 (the first table step), 1,
    # 2^26 (the switch to pi/2) and around them, the extremes, either sign
    "atan": [b + d | sign for b in (0x39800000, 0x3c000000, 0x3f800000, 0x4c800000, 0x7f7fffff, 0x00000001)
             for d in (-1, 0, 1) for sign in (0, 0x80000000) if not (b, d) in ((0x00000001, -1), (0x7f7fffff, 1))],
    # 2^-12 (asin's shortcut), 2^-26 (acos's), 1/2, 1/sqrt 2, the largest
    # below 1 and 1, around them, subnormals, either sign
    "asin": ACS_EDGES,
    "acos": ACS_EDGES,
    # 2^-12 (the shortcut), 2^12 (the switch to ln 2a) and 2^40, around them,
    # 1, 2, the extremes, either sign
    "asinh": [b | sign for b in (0x39800000, 0x397fffff, 0x39800001, 0x45800000, 0x457fffff, 0x45800001, 0x53800000,
                                 0x537fffff, 0x53800001, 0x3f800000, 0x40000000, 0x3f000000, 0x00000001, 0x7f7fffff)
              for sign in (0, 0x80000000)],
    # 1 and its next floats (results from 2^-11), 2, 2^12, 2^24 and 2^40 and
    # around them, the largest float
    "acosh": [0x3f800000, 0x3f800001, 0x3f800002, 0x3f800003, 0x40000000, 0x3fffffff, 0x45800000, 0x457fffff,
              0x45800001, 0x4b800000, 0x53800000, 0x537fffff, 0x53800001, 0x7f7fffff],
    # 2^-12 (the shortcut) and around it, 1/2 and around it, the largest below
    # 1, and 1 (infinite), either sign
    "atanh": [b | sign for b in (0x39800000, 0x397fffff, 0x39800001, 0x3f000000, 0x3effffff, 0x3f000001, 0x3f7fffff,
                                 0x3f7ffffe, 0x3f800000, 0x3f400000, 0x00000001)
              for sign in (0, 0x80000000)],
    "log": LOG_EDGES,
    "log2": LOG_EDGES,
    "log10": LOG_EDGES,
}
FNS = list(EDGES)


@pytest.mark.parametrize("fn", FNS)
def test_correctly_rounded(fn):
    x = np.concatenate([sample(fn), np.array(EDGES[fn], np.uint32).view(np.float32)])
    with on_gpu():
        got = getattr(torch, fn)(torch.from_numpy(x).to("vk")).cpu().numpy().view(np.uint32)
    want, _ = cr32_check.reference(fn, x)
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, [(hex(x.view(np.uint32)[i]), hex(got[i]), hex(want[i])) for i in bad[:5]]


@pytest.mark.parametrize("fn", FNS)
def test_special_values(fn):
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([0.0, -0.0, inf, -inf, nan, -1.0, 1.0, -2.0**-149, -3.5, -1e-30, -1e30, -2.0**-130])
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    want = getattr(torch, fn)(x.double()).float()  # (the CPU's float32 log1p(2^-149) is 0)
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    # (exp(+-0) = 1 exactly, log(+-0) = -inf, log(1) = +0)
    assert not torch.signbit(got[6])


@pytest.mark.parametrize("fn", FNS)
def test_float16_bfloat16_through_float32(fn):
    # the 16-bit ops evaluate the float32 function and round once more
    x = torch.linspace(1.01, 10, 1000) if fn == "acosh" else (
        torch.linspace(-0.99, 0.99, 1000) if fn in ("atanh", "asin", "acos") else torch.linspace(0.01, 10, 1000))
    for dt in (torch.float16, torch.bfloat16):
        with on_gpu():
            got = getattr(torch, fn)(x.to(dt).to("vk")).cpu()
        want = getattr(torch, fn)(x.to(dt).double()).to(dt)
        assert (got.float() - want.float()).abs().le(want.float().abs() * torch.finfo(dt).eps).all()


@pytest.mark.parametrize("name", cr32_atan2_check.SETS)
def test_atan2_correctly_rounded(name):
    # 2^16 pairs of each of the checker's sets (seeded), the special values among them
    with on_gpu():
        lines, bad, total, _ = cr32_atan2_check.check(name, 169 if name == "special" else 1 << 16, seed=1)
    assert bad == 0, lines


def test_atan2_float16_bfloat16_through_float32():
    y = torch.linspace(-10, 10, 1000)
    x = torch.linspace(-3, 7, 1000).flip(0)
    for dt in (torch.float16, torch.bfloat16):
        with on_gpu():
            got = torch.atan2(y.to(dt).to("vk"), x.to(dt).to("vk")).cpu()
        want = torch.atan2(y.to(dt).double(), x.to(dt).double()).to(dt)
        assert (got.float() - want.float()).abs().le(want.float().abs() * torch.finfo(dt).eps).all()

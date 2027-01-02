"""Correctly rounded float64 exp, exp2, expm1, log, log2, log10, log1p, sinh, cosh, tanh,
erf and pow (shaders/_cr64.slang, #54, #391): a sample
of inputs, the special values and the edges of the ranges, against mpmath's
result rounded once. tools/dev/cr64_check.py checks larger samples.

When reporting a correctness check (here, cr64_check.py, cr32_check.py or
any comparison of two builds), record the commit and build date of the
torch_vulkan that ran it (`torch_vulkan.__file__` and its extension's date):
a stale build in another worktree was once taken for main (M148)."""

import os
import struct
import sys

import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "dev"))
cr64_check = pytest.importorskip("cr64_check")  # (needs mpmath)

pytestmark = pytest.mark.float64  # skipped on GPUs without float64 arithmetic


def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


EDGES = {
    # the largest x with a finite e^x and the next; the smallest x rounding up
    # to 2^-1074 and the next; around the normal/subnormal boundary; tiny x
    "exp": [f64(0x40862E42FEFA39EF), f64(0x40862E42FEFA39F0), f64(0xC0874910D52D3051), f64(0xC0874910D52D3052),
            -708.3964185322641, -708.39641853226408, -708.3964185322642, -745.0, -740.0, 2.0**-54, -2.0**-54,
            2.0**-53, -2.0**-53, 2.0**-60, 1.0, -1.0, 0.6931471805599453, 0.0054, -0.0054, 0.0108, 1e-300,
            5e-324, -5e-324, 700.0, -700.0,
            # within 2^-106 of a rounding boundary next to 1 (e^x = 1 + x + x^2/2 + ...): the slow path decides
            2.0**-53 - 2.0**-106, 2.0**-53 + 2.0**-105, -(2.0**-54), -(2.0**-54 + 2.0**-106)],
    # 1024 and below; -1075 (half of 2^-1074) and above; -1074, -1022 and around
    "exp2": [1024 - 2.0**-42, 1023.5, -1074.0, -1074.5, -1075 + 2.0**-42, -1022.0, -1022.5, -1021.75, 3.0, -3.0,
             0.5, -0.5, 2.0**-54, -(2.0**-54), 2.0**-53, 1e-300, 5e-324, 52.0, 1023.0],
    "expm1": [f64(0x40862E42FEFA39EF), -37.5, -37.4, -38.0, -36.7, 2.0**-54, -(2.0**-54), 2.0**-53, -(2.0**-53),
              2.0**-10, -(2.0**-10), 2.0**-10 + 2.0**-60, 0.6931471805599453, -0.6931471805599453, 1e-300, 5e-324,
              -5e-324, 1.0, -1.0, 2.0**-52, 3e-5, -3e-5],
    "log1p": [-1 + 2.0**-53, -0.5, -(2.0**-54), 2.0**-53, -(2.0**-53), 1e300, 1.7976931348623157e308, 5e-324, -5e-324,
              2.0**-7, -(2.0**-7), 1.718281828459045, 1.0, 2.0**53, 2.0**53 + 2, 3e299, 5e299, 1e-10, -1e-10],
    "log": [5e-324, f64(0x000FFFFFFFFFFFFF), 2.2250738585072014e-308, 1.7976931348623157e308, f64(0x3FEFFFFFFFFFFFFF),
            f64(0x3FF0000000000001), 1 + 2.0**-7, 1 - 2.0**-8, 1 + 2.0**-6, 1 - 2.0**-7, 2.718281828459045, 2.0, 0.5,
            10.0, 1.5, 0.75, 1e-300, 1e300, 3.0, 0.1],
}
# the largest x with a finite result and the next; either side of 2^-27 (below it
# the result is x, or 1) and of 40 (beyond it, e^x / 2); 19.1 and the largest
# x with tanh x < 1 and the next
HYP = [f64(0x408633CE8FB9F87D), f64(0x408633CE8FB9F87E), 711.0, 710.0, 40.0, f64(0x4044000000000001),
       f64(0x4043FFFFFFFFFFFF), 2.0**-27, f64(0x3E3FFFFFFFFFFFFF), f64(0x3E40000000000001), 2.0**-26, 2.0**-10,
       2.0**-12, 1e-300, 5e-324, 1.0, 0.5, 0.6931471805599453, 3.0, 19.1, 20.0, 1e-5]
HYP = HYP + [-v for v in HYP]
EDGES["sinh"] = HYP
EDGES["cosh"] = HYP
EDGES["tanh"] = HYP + [f64(0x40330FC1931F09C9), f64(0x40330FC1931F09CA), f64(0x4033199999999999),
                       -f64(0x40330FC1931F09C9), -f64(0x40330FC1931F09CA)]
# 2^-27 (the shortcut) and around it, the 1/8 intervals' edges at 1/16 and
# 3/16, the largest x with erf x < 1 and the next, subnormals and the
# smallest normal, either sign
ERF = [2.0**-27, f64(0x3E3FFFFFFFFFFFFF), f64(0x3E40000000000001), 0.0625, f64(0x3FAFFFFFFFFFFFFF), 0.1875,
       f64(0x3FC7FFFFFFFFFFFF), 5.9375, f64(0x4017AFB48DC96626), f64(0x4017AFB48DC96627), 5e-324,
       f64(0x000FFFFFFFFFFFFF), 2.0**-1022, 1.0, 0.5, 2.0, 3.0, 1e-300, f64(0x7FEFFFFFFFFFFFFF)]
EDGES["erf"] = ERF + [-v for v in ERF]
POWERS = [2.0**k for k in range(-1074, 1024, 37)] + [10.0**k for k in range(-20, 23)]
EDGES["log2"] = EDGES["log"] + POWERS
EDGES["log10"] = EDGES["log"] + POWERS
FNS = list(EDGES)


@pytest.mark.parametrize("fn", FNS)
def test_correctly_rounded(fn):
    x = np.concatenate([cr64_check.samples(fn, 20000, seed=3), np.array(EDGES[fn])])
    with on_gpu():
        got = getattr(torch, fn)(torch.from_numpy(x).to("vk")).cpu().numpy()
    want = np.array([cr64_check.exact(fn, v) for v in x.tolist()])
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, [(x[i].hex(), got[i].hex(), want[i].hex()) for i in bad[:5]]


@pytest.mark.parametrize("fn", FNS)
def test_special_values(fn):
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([0.0, -0.0, inf, -inf, nan, -1.0, 1.0, -5e-324, -3.5, -1e300, 1000.0, -1000.0, -2.0],
                     dtype=torch.float64)
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    want = getattr(torch, fn)(x)
    # the CPU's own finite results may be off (its log1p(-2^-1074) is 0): those from mpmath
    for i, v in enumerate(x.tolist()):
        if torch.isfinite(want[i]) and x[i] != 0 and torch.isfinite(x[i]):
            want[i] = cr64_check.exact(fn, v)
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    num = ~torch.isnan(want)  # (a NaN's sign means nothing)
    assert torch.equal(torch.signbit(got[num]), torch.signbit(want[num]))  # (log(1) = +0, expm1(-0) = -0, ...)


def test_pow_correctly_rounded():
    # float64 pow (#391, M288): e^(y ln x) in double-double with Ziv's test. Bases
    # over the whole range with small exponents, moderate bases with large ones,
    # bases near 1 with |y| up to 1e6 (where y ln x loses most), negative bases
    # with integer exponents; results kept normal (mpmath's float() rounds once
    # only there)
    mpmath = pytest.importorskip("mpmath")
    rng = np.random.default_rng(5)
    k = 800
    x = np.concatenate([np.exp(rng.uniform(-700, 700, k)), rng.uniform(0, 10, k), 1 + rng.uniform(-1e-3, 1e-3, k),
                        -np.exp(rng.uniform(-20, 20, k)), np.exp(rng.uniform(-10, 10, k)), [2.0, 3.0, 0.5, 10.0]])
    y = np.concatenate([rng.uniform(-3, 3, k), rng.uniform(-60, 60, k), rng.uniform(-1e6, 1e6, k),
                        rng.integers(-60, 61, k).astype(np.float64), rng.integers(-64, 65, k).astype(np.float64),
                        [0.5, 0.5, 0.5, -1.0]])
    mpmath.mp.prec = 200
    want = np.array([float(mpmath.power(mpmath.mpf(a), mpmath.mpf(b))) for a, b in zip(x.tolist(), y.tolist())])
    keep = np.isfinite(want) & (np.abs(want) >= 2.2250738585072014e-308)
    x, y, want = x[keep], y[keep], want[keep]
    with on_gpu():
        got = torch.pow(torch.from_numpy(x).to("vk"), torch.from_numpy(y).to("vk")).cpu().numpy()
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, [(x[i], y[i], got[i], want[i]) for i in bad[:5]]


def test_pow_special_values():
    vals = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, float("inf"), float("-inf"), float("nan"), 5e-324,
            1.7976931348623157e308, -1.7976931348623157e308, 3.0, 1e-300, 1e20]
    a = torch.tensor(vals, dtype=torch.float64)
    x, y = a.repeat_interleave(len(vals)), a.repeat(len(vals))
    with on_gpu():
        got = torch.pow(x.to("vk"), y.to("vk")).cpu()
    want = torch.pow(x, y)
    # where the CPU's pow isn't correctly rounded, vk's is
    for (bx, by, v) in [(0.5, 0.5, 0.7071067811865476), (1.7976931348623157e308, 0.5, 1.3407807929942596e154)]:
        want[(x == bx) & (y == by)] = v
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)

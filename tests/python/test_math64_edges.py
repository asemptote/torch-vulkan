"""float64 signed zeros, subnormals and atan2's range (#54, M280): failures
the float64 accuracy survey (docs/log/M219) found on main, against the CPU's
float64 results."""

import math

import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

pytestmark = pytest.mark.float64  # skipped on GPUs without float64 arithmetic

TINY = [5e-324, -5e-324, 1e-310, 2.2250738585072014e-308, -2.2250738585072014e-308, 1e-300, -1e-300, 1e-200, 1e-20,
        -1e-20, 3e-9, -3e-9]
MAX = 1.7976931348623157e308


def ulps(got, want):
    """distance in float64 steps (0 for equal values, including both NaN)"""
    g, w = got.numpy().view(np.int64), want.numpy().view(np.int64)
    g = np.where(g < 0, np.int64(-(1 << 63)) - g, g)
    w = np.where(w < 0, np.int64(-(1 << 63)) - w, w)
    d = np.abs(g - w).astype(np.float64)
    return np.where(np.isnan(got.numpy()) & np.isnan(want.numpy()), 0, d)


def run(f, *xs):
    with on_gpu():
        got = f(*[x.to("vk") for x in xs]).cpu()
    return got, f(*xs)


@pytest.mark.parametrize("fn", ["atan", "asinh", "atanh"])
def test_small_arguments(fn):
    # x itself below 2^-28 (main: NaN for subnormal x, 0 at 1e-300, +0 for -0).
    # Against x, the correctly rounded result, not the CPU's: torch's CPU asinh
    # on Windows gives 3e-9 one ulp low.
    x = torch.tensor([0.0, -0.0] + TINY, dtype=torch.float64)
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    assert torch.equal(got, x), (got, x)
    assert torch.equal(torch.signbit(got), torch.signbit(x))


def test_atan2_range():
    # magnitudes far apart and near the ends of the range (main: atan2(max,
    # max) = 0, atan2(tiny, tiny) = pi/2, atan2(-tiny, x > 0) = +0, 9e15 ulps
    # at (3.9e158, 1.6e308))
    v = [MAX, -MAX, 1.6075114898220386e308, 3.92585010341256e158, 1e300, 1e-300, 2.2250738585072014e-308, 5e-324,
         -5e-324, 1.0, -1.0, 2.0, 3.0, -3.0, 1e20, 1e-20]
    y = torch.tensor(v, dtype=torch.float64).repeat_interleave(len(v))
    x = torch.tensor(v, dtype=torch.float64).repeat(len(v))
    got, want = run(torch.atan2, y, x)
    d = ulps(got, want)
    assert d.max() <= 4, [(y[i].item(), x[i].item(), got[i].item(), want[i].item()) for i in np.nonzero(d > 4)[0][:5]]
    zero = want == 0
    assert torch.equal(torch.signbit(got[zero]), torch.signbit(want[zero]))


def test_atan2_random_bits():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 1 << 64, (2, 1 << 16), dtype=np.uint64).view(np.float64)
    keep = np.isfinite(b).all(0)
    y, x = (torch.from_numpy(b[i][keep].copy()) for i in range(2))
    got, want = run(torch.atan2, y, x)
    assert ulps(got, want).max() <= 4


def test_lgamma_digamma_tiny():
    # main: lgamma(2^-1074) = 744.486 (744.440 is right); digamma non-finite at subnormal x
    x = torch.tensor([5e-324, -5e-324, 1e-310, 1e-300, -1e-300, 1e-20, -1e-20], dtype=torch.float64)
    got, want = run(torch.lgamma, x)
    assert ulps(got, want).max() <= 4, (got, want)
    with on_gpu():
        got = torch.digamma(x.to("vk")).cpu()
    # -1/x - gamma, where 1/x overflows (|x| below about 5.6e-309) -+inf
    want = torch.tensor([-1 / v - 0.5772156649015329 if abs(v) > 5.6e-309 else -math.copysign(math.inf, v)
                         for v in x.tolist()], dtype=torch.float64)
    assert ulps(got, want).max() <= 2, (got, want)

"""float64 sin/cos/tan near multiples of pi/2 below 1e6 (#54, M281): main's
Cody-Waite reduction carried pi/2 to only 99 bits, so results there were off
by up to 1e6 ulps (docs/log/M219)."""

import mpmath
import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

pytestmark = pytest.mark.float64  # skipped on GPUs without float64 arithmetic

# from the survey: up to 1e6 ulps on main
SURVEY = [732430.9112579244, 871790.3905748408, -368533.95100731147]


def near_multiples(n, seed):
    """the doubles nearest k pi/2 for random k < 6.3e5 (|x| < 1e6)"""
    rng = np.random.default_rng(seed)
    ks = rng.integers(1, 630000, n)
    with mpmath.workprec(200):
        xs = [float(int(k) * mpmath.pi / 2) for k in ks]
    return [x if i % 2 == 0 else -x for i, x in enumerate(xs)]


def reference(fn, xs):
    f = {"sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan}[fn]
    with mpmath.workprec(300):
        return torch.tensor([float(f(mpmath.mpf(x))) for x in xs], dtype=torch.float64)


def ulps(got, want):
    g, w = got.numpy().view(np.int64), want.numpy().view(np.int64)
    g = np.where(g < 0, np.int64(-(1 << 63)) - g, g)
    w = np.where(w < 0, np.int64(-(1 << 63)) - w, w)
    return np.abs(g - w)


@pytest.mark.parametrize("fn", ["sin", "cos", "tan"])
def test_near_multiples_of_pi_over_2(fn):
    xs = SURVEY + near_multiples(2000, 0)
    want = reference(fn, xs)
    x = torch.tensor(xs, dtype=torch.float64)
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    d = ulps(got, want)
    bad = np.nonzero(d > 4)[0]
    assert len(bad) == 0, [(xs[i], got[i].item(), want[i].item(), int(d[i])) for i in bad[:5]]


@pytest.mark.parametrize("fn", ["sin", "cos", "tan"])
def test_moderate_arguments(fn):
    # log-uniform over [1e-3, 1e6), either sign: the rewrite keeps ordinary
    # arguments where they were
    rng = np.random.default_rng(1)
    xs = list(10.0 ** rng.uniform(-3, 6, 2000) * rng.choice([-1.0, 1.0], 2000))
    want = reference(fn, xs)
    x = torch.tensor(xs, dtype=torch.float64)
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    d = ulps(got, want)
    assert d.max() <= 4, [(xs[i], got[i].item(), want[i].item(), int(d[i])) for i in np.nonzero(d > 4)[0][:5]]

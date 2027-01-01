"""float64 functions built on the internal log1p64, near where its argument
is small (#54, M282). On Intel's driver (HD 530) Goldberg's
log(1 + x) x / ((1 + x) - 1) lost its correction, costing up to 1e8 ulps,
and where 1 + x rounds to 1, log1p(x) = x came out 0 or NaN."""

import mpmath
import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

pytestmark = pytest.mark.float64  # skipped on GPUs without float64 arithmetic

RNG = np.random.default_rng(0)
SMALL = 10.0 ** RNG.uniform(-8.4, -3, 1000) * RNG.choice([-1.0, 1.0], 1000)
NEAR_ONE = 1.0 + 10.0 ** RNG.uniform(-15.6, -4, 1000)
TINY = 10.0 ** RNG.uniform(-300, -16, 1000) * RNG.choice([-1.0, 1.0], 1000)  # 1 + x rounds to 1
WIDE = np.concatenate([-RNG.uniform(0.5, 1, 500), 10.0 ** RNG.uniform(0, 308.2, 500)])  # 1 + x outside [1/2, 2)


def reference(f, *args):
    with mpmath.workprec(200):
        return torch.tensor([float(f(*[mpmath.mpf(float(a)) for a in t])) for t in zip(*args)], dtype=torch.float64)


def ulps(got, want):
    g, w = got.numpy().view(np.int64), want.numpy().view(np.int64)
    g = np.where(g < 0, np.int64(-(1 << 63)) - g, g)
    w = np.where(w < 0, np.int64(-(1 << 63)) - w, w)
    return np.abs(g - w)


def check(got, want, xs, tol=4):
    d = ulps(got, want)
    bad = np.nonzero(d > tol)[0]
    assert len(bad) == 0, [(xs[i], got[i].item(), want[i].item(), int(d[i])) for i in bad[:5]]


@pytest.mark.parametrize("fn", ["asinh", "atanh", "acosh"])
def test_inverse_hyperbolic(fn):
    xs = NEAR_ONE if fn == "acosh" else SMALL
    want = reference(getattr(mpmath, fn), xs)
    with on_gpu():
        got = getattr(torch, fn)(torch.tensor(xs).to("vk")).cpu()
    check(got, want, xs)


@pytest.mark.parametrize("xs", [SMALL, TINY, WIDE], ids=["small", "tiny", "wide"])
def test_xlog1py(xs):
    want = reference(mpmath.log1p, xs)
    x = torch.tensor(xs)
    with on_gpu():
        got = torch.special.xlog1py(torch.ones_like(x).to("vk"), x.to("vk")).cpu()
    check(got, want, xs)


def test_logaddexp():
    # log(e^a + e^b) with b far below a: a + log1p(e^(b - a)), including
    # where 1 + e^(b - a) rounds to 1
    a = RNG.uniform(-5, 5, 1000)
    b = a - RNG.uniform(8, 80, 1000)
    want = reference(lambda p, q: mpmath.log(mpmath.exp(p) + mpmath.exp(q)), a, b)
    with on_gpu():
        got = torch.logaddexp(torch.tensor(a).to("vk"), torch.tensor(b).to("vk")).cpu()
    check(got, want, list(zip(a, b)))


def test_complex_log1p_small():
    # Re log1p(z) = log1p(2x + x^2 + y^2) / 2 for small z
    r = np.concatenate([np.abs(SMALL), np.abs(TINY)])
    z = r * np.exp(1j * RNG.uniform(-np.pi, np.pi, len(r)))
    with mpmath.workprec(200):
        want = np.array([float(mpmath.log1p(2 * mpmath.mpf(v.real) + mpmath.mpf(v.real) ** 2 + mpmath.mpf(v.imag) ** 2) / 2)
                         for v in z])
    with on_gpu():
        got = torch.log1p(torch.tensor(z, dtype=torch.complex128).to("vk")).cpu().real.numpy()
    # 2x + x^2 + y^2 itself is rounded, so a relative bound rather than ulps
    rel = np.abs((got - want) / want)
    assert rel.max() < 1e-14, (rel.max(), z[np.argmax(rel)])

"""complex128 log near |z| = 1, and asin, acos, atan, asinh, acosh, atanh near
0 and near +-1, +-i (#391, M300): each part within a few ulps of its own
value. main lost all relative accuracy there (up to 4e16 ulps): log of a
rounded |z|, and log(1 + small) in the inverse functions."""

import math

import mpmath
import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

pytestmark = pytest.mark.float64  # skipped on GPUs without float64 arithmetic

RNG = np.random.default_rng(7)
N = 400
T = RNG.uniform(-math.pi, math.pi, N)
CIRCLE = (1 + RNG.choice([-1.0, 1.0], N) * 10.0 ** RNG.uniform(-15, -1, N)) * np.exp(1j * T)
SMALL = 10.0 ** RNG.uniform(-300, -1, N) * np.exp(1j * RNG.uniform(-math.pi, math.pi, N))
UNITS = np.array([1, -1, 1j, -1j])[RNG.integers(0, 4, N)] + 10.0 ** RNG.uniform(-15, -1, N) * np.exp(1j * T)
# one part tiny against the other
MIXED = np.where(RNG.random(N) < 0.5, RNG.normal(0, 3, N) + 1j * 10.0 ** RNG.uniform(-300, -1, N),
                 10.0 ** RNG.uniform(-300, -1, N) + 1j * RNG.normal(0, 3, N))
SETS = {"near the unit circle": CIRCLE, "small": SMALL, "near 1, -1, i, -i": UNITS, "one part tiny": MIXED}
OPS = {"log": ["near the unit circle", "one part tiny"],
       "asin": ["small", "near 1, -1, i, -i", "one part tiny"], "acos": ["small", "near 1, -1, i, -i", "one part tiny"],
       "atan": ["small", "near 1, -1, i, -i", "one part tiny"], "asinh": ["small", "near 1, -1, i, -i", "one part tiny"],
       "acosh": ["small", "near 1, -1, i, -i", "one part tiny"], "atanh": ["small", "near 1, -1, i, -i", "one part tiny"]}


def reference(op, zs):
    f = getattr(mpmath, op)
    out = []
    for z in zs:
        m = min([abs(t) for t in (z.real, z.imag) if t != 0] or [1.0])
        with mpmath.workprec(200 + 2 * max(0, -math.frexp(m)[1])):
            v = mpmath.mpc(f(mpmath.mpc(z.real, z.imag)))
            out.append((v.real, v.imag))
    return out


def ulps(got, want):
    w = float(want)
    if w == 0:
        return 0.0 if got == 0 else math.inf
    return float(abs(mpmath.mpf(float(got)) - want) / math.ulp(abs(w)))


@pytest.mark.parametrize("op,name", [(op, s) for op, sets in OPS.items() for s in sets])
def test_complex_accuracy(op, name):
    z = SETS[name]
    z = z[~((z.imag == 0) & (np.abs(z.real) > 1))]  # (not on the branch cuts, where mpmath picks a side)
    with on_gpu():
        got = getattr(torch, op)(torch.from_numpy(z).to("vk")).cpu().numpy()
    want = reference(op, z)
    err = [max(ulps(g.real, w[0]), ulps(g.imag, w[1])) for g, w in zip(got, want)]
    i = int(np.argmax(err))
    assert err[i] <= 8, (op, complex(z[i]), complex(got[i]), (float(want[i][0]), float(want[i][1])), err[i])

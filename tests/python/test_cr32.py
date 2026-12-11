"""Correctly rounded float32 exp and log (shaders/_cr32.slang, #54): a sample
of inputs, the special values and the edges of the ranges, against the
correctly rounded result (float64 rounded once, mpmath where float64 alone
could round the wrong way). tools/dev/cr32_check.py checks every float32."""

import os
import sys

import numpy as np
import pytest
import torch

import torch_vulkan  # noqa: F401
from _util import on_gpu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "dev"))
cr32_check = pytest.importorskip("cr32_check")  # (needs mpmath)


def sample(fn, n=1 << 20, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)
    x = u.view(np.float32)
    if fn == "exp":
        # most of the interesting range: |x| < 104, plus the subnormal results
        x = np.concatenate([x[np.isfinite(x) & (np.abs(x) < 110)],
                            rng.uniform(-104, 89, n // 4).astype(np.float32),
                            rng.uniform(-104, -87, n // 8).astype(np.float32),
                            rng.uniform(-2.0**-10, 2.0**-10, n // 8).astype(np.float32)])
    else:
        x = np.concatenate([np.abs(x[np.isfinite(x) & (x != 0)]),
                            rng.uniform(0.98, 1.02, n // 4).astype(np.float32),
                            (u[: n // 8] & 0x007fffff).view(np.float32)])  # subnormals
    return x[np.isfinite(x) & ((x > 0) if fn == "log" else True)]


EDGES = {
    "exp": [0x42b17217, 0x42b17218, 0xc2cff1b4, 0xc2cff1b5, 0xc2aeac4f, 0xc2aeac50, 0x33000000, 0xb3000000,
            0x33800000, 0xb3800000, 0x3f800000, 0xbf800000, 0x3f317218, 0x00000001, 0x80000001],
    "log": [0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0x3f7fffff, 0x3f800001, 0x3f7c0000, 0x3f820000,
            0x3f7bffff, 0x3f820001, 0x402df854, 0x3fc00000, 0x3fbfffff],
}


@pytest.mark.parametrize("fn", ["exp", "log"])
def test_correctly_rounded(fn):
    x = np.concatenate([sample(fn), np.array(EDGES[fn], np.uint32).view(np.float32)])
    with on_gpu():
        got = getattr(torch, fn)(torch.from_numpy(x).to("vk")).cpu().numpy().view(np.uint32)
    want, _ = cr32_check.reference(fn, x)
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, [(hex(x.view(np.uint32)[i]), hex(got[i]), hex(want[i])) for i in bad[:5]]


@pytest.mark.parametrize("fn", ["exp", "log"])
def test_special_values(fn):
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([0.0, -0.0, inf, -inf, nan, -1.0, 1.0, -2.0**-149, -3.5, -1e-30, -1e30, -2.0**-130])
    with on_gpu():
        got = getattr(torch, fn)(x.to("vk")).cpu()
    want = getattr(torch, fn)(x)
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    # (exp(+-0) = 1 exactly, log(+-0) = -inf, log(1) = +0)
    assert not torch.signbit(got[6]) or fn == "exp"


@pytest.mark.parametrize("fn", ["exp", "log"])
def test_float16_bfloat16_through_float32(fn):
    # the 16-bit ops evaluate the float32 function and round once more
    x = torch.linspace(0.01, 10, 1000)
    for dt in (torch.float16, torch.bfloat16):
        with on_gpu():
            got = getattr(torch, fn)(x.to(dt).to("vk")).cpu()
        want = getattr(torch, fn)(x.to(dt).double()).to(dt)
        assert (got.float() - want.float()).abs().le(want.float().abs() * torch.finfo(dt).eps).all()

"""Float32 narrowed to float16 by the GPU's conversion (docs/log/M174) gives
the bits the software narrowing gives: round to nearest even, ties to even,
denormals kept, overflow to infinity, and every NaN (either sign, quiet or
signalling, any payload) as sign | 0x7e00.

Both paths are compared with the CPU's conversion with NaNs made canonical
(the software path's definition), each in its own process: the switch on,
and TORCH_VK_DISABLE=f16narrow. By default over every float16 value, the
ties between neighbours and one float32 ulp either side, NaNs and a random
sample; with TORCH_VK_EXHAUSTIVE=1 over all 2^32 float32 bit patterns, in
pieces of 2^24 (each launch a few ms)."""

import os
import subprocess
import sys

import pytest
import torch

import torch_vulkan as tv

HW = bool(tv._native.capabilities() & 1024)
EXHAUSTIVE = os.environ.get("TORCH_VK_EXHAUSTIVE") == "1"

SCRIPT = r"""
import sys, torch, torch_vulkan as tv

def reference(bits):
    # float32 bits (int32) -> float16 bits (int16), NaN as sign | 0x7e00
    h = bits.view(torch.float32).to(torch.float16).view(torch.int16)
    nan = (bits & 0x7fffffff) > 0x7f800000
    canon = torch.where(bits < 0, torch.tensor(-0x8000 | 0x7e00, dtype=torch.int32), torch.tensor(0x7e00, dtype=torch.int32)).to(torch.int16)
    return torch.where(nan, canon, h)

def check(bits, label):
    got = bits.to("vk").view(torch.float32).to(torch.float16).cpu().view(torch.int16)
    want = reference(bits)
    bad = (got != want).nonzero().flatten()
    if len(bad):
        for i in bad[:8].tolist():
            print(f"MISMATCH {label} in {int(bits[i]) & 0xffffffff:08x} got {int(got[i]) & 0xffff:04x} want {int(want[i]) & 0xffff:04x}")
        print(f"MISMATCHES {label} {len(bad)}")
    return len(bad)

def boundaries():
    # every finite float16 value as float32, the ties to its upper neighbour
    # (65504's with 65536: 65520) and one float32 ulp either side; both signs
    hb = torch.arange(0, 0x7c00, dtype=torch.int32)
    h = hb.to(torch.int16).view(torch.float16).to(torch.float64)
    up = (hb + 1).to(torch.int16).view(torch.float16).to(torch.float64)
    up[-1] = 65536.0
    v = h.to(torch.float32).view(torch.int32)
    m = ((h + up) / 2).to(torch.float32).view(torch.int32)  # (exact: one bit more than float16)
    pieces = [v, v - 1, v + 1, m, m - 1, m + 1,
              torch.tensor([0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fbfffff, 0x7fc00000, 0x7fc00001, 0x7fffffff, 0x7f802000,
                            0x00000001, 0x007fffff, 0x00800000], dtype=torch.int32)]
    pieces = pieces + [p | -0x80000000 for p in pieces]
    g = torch.Generator().manual_seed(0)
    pieces.append(torch.randint(-2**31, 2**31, (1 << 24,), dtype=torch.int64, generator=g).to(torch.int32))
    return torch.cat(pieces)

bad = 0
if sys.argv[1] == "all":
    n = 1 << 24
    for start in range(-2**31, 2**31, n):
        bits = torch.arange(start, start + n, dtype=torch.int64).to(torch.int32)
        bad += check(bits, f"piece {start:#x}")
    print("CHECKED", 1 << 32)
else:
    b = boundaries()
    bad += check(b, "boundaries")
    print("CHECKED", b.numel())
print("BAD", bad)
"""


def run(mode, env):
    out = subprocess.run([sys.executable, "-c", SCRIPT, mode], env=dict(os.environ, **env), capture_output=True, text=True,
                         timeout=7200)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


@pytest.mark.parametrize("path", ["hardware", "software"])
def test_narrowing_bits(path):
    if path == "hardware" and not HW:
        pytest.skip("this device narrows float16 in software only (no RoundingModeRTE 16 beside its other modes)")
    env = {} if path == "hardware" else {"TORCH_VK_DISABLE": ",".join(filter(None, [os.environ.get("TORCH_VK_DISABLE", ""), "f16narrow"]))}
    out = run("all" if EXHAUSTIVE else "boundaries", env)
    assert "BAD 0" in out, out[-3000:]
    assert ("CHECKED 4294967296" in out) == EXHAUSTIVE


def test_switch_off():
    out = subprocess.run([sys.executable, "-c", "import torch_vulkan as tv; print(tv._native.capabilities() & 1024)"],
                         env=dict(os.environ, TORCH_VK_DISABLE="f16narrow"), capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "0", out.stderr[-2000:]

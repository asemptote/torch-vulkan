"""Float16 widened by the GPU's conversion (docs/log/M173) gives the bits the
software widening gives: every float16 pattern, denormals, infinities and NaN
payloads included, through the kernels that read 16-bit values with
`_store16.slang`'s load16 (and splitk's Cin)."""

import os
import subprocess
import sys

import pytest
import torch

import torch_vulkan as tv

HW = bool(tv._native.capabilities() & 512)

# Every float16 bit pattern, as 256 rows of 256, through ops of each kernel
# family; the outputs' bytes are printed as hex digests per op.
SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
x = bits.view(torch.float16).to("vk")
m = x.view(256, 256)
one32 = torch.ones(65536, device="vk")
w = torch.linspace(-2, 2, 256).to(torch.float16).to("vk")
eye = torch.eye(256, dtype=torch.float16, device="vk")
z1 = torch.zeros(256, 4096, dtype=torch.float16, device="vk")
z2 = torch.zeros(4096, 256, dtype=torch.float16, device="vk")
cond = (torch.arange(65536, device="vk") % 3) != 0
ops = {
    "neg": lambda: -x,
    "mixed mul f32": lambda: x * one32,                      # binary, float32 out
    "add": lambda: x + x.flip(0),
    "where f32": lambda: torch.where(cond, x, one32),         # ternary, no arithmetic
    "exp": lambda: x.exp(),
    "eq": lambda: x == x.flip(0),                             # compare
    "sum rows": lambda: m.sum(1),                             # reduce
    "sum rows f32": lambda: m.sum(1, dtype=torch.float32),
    "amax rows": lambda: m.amax(1),
    "argmax rows": lambda: m.argmax(1),                       # argreduce
    "cumsum": lambda: m.cumsum(1),                            # scan
    "softmax": lambda: m.softmax(1),
    "layer_norm": lambda: F.layer_norm(m, (256,), w, w),
    "max_pool": lambda: F.max_pool1d(m.unsqueeze(0), 2),      # pool
    "matmul": lambda: m @ eye,                                # gemmsg
    "addmm": lambda: torch.addmm(m, z1, z2),                  # Cin (split k: splitk.slang)
    "index_add": lambda: torch.zeros(16, 256, dtype=torch.float16, device="vk").index_add(0, torch.arange(256, device="vk") % 16, m),
}
for name, f in ops.items():
    out = f().cpu().contiguous()
    print(name, hashlib.sha256(out.view(torch.uint8).numpy().tobytes()).hexdigest())
"""


def run(env):
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=dict(os.environ, **env), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return dict(line.rsplit(" ", 1) for line in out.stdout.splitlines())


@pytest.mark.skipif(not HW, reason="this device widens float16 in software only (no DenormPreserve 16 beside its other modes)")
def test_hardware_widening_keeps_the_bits():
    hw = run({})
    sw = run({"TORCH_VK_DISABLE": ",".join(filter(None, [os.environ.get("TORCH_VK_DISABLE", ""), "f16hw"]))})
    assert len(hw) == 17
    assert {k for k in hw if hw[k] != sw[k]} == set()


def test_switch_off():
    # TORCH_VK_DISABLE=f16hw takes the software path (capability bit 512 off)
    out = subprocess.run([sys.executable, "-c", "import torch_vulkan as tv; print(tv._native.capabilities() & 512)"],
                         env=dict(os.environ, TORCH_VK_DISABLE="f16hw"), capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "0", out.stderr[-2000:]

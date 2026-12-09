"""Transfers, factories, views, out= resizing, CPU fallback and autograd on device "vk"."""

import contextlib
import itertools
import math
import os
import sys

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, MAX_NUMEL, NUMERIC, WIDE, check, make, make_complex, on_gpu


def test_version():
    import importlib.metadata
    import pathlib
    import tomllib

    # A source tree's package (an in-tree build: maturin develop, or Termux's
    # build-termux.sh through PYTHONPATH, which installs no metadata) has
    # pyproject.toml's version (#66); a wheel's, the installed metadata's.
    pyproject = pathlib.Path(tv.__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject.is_file():
        with open(pyproject, "rb") as f:
            assert tv.__version__ == tomllib.load(f)["project"]["version"]
    else:
        assert tv.__version__ == importlib.metadata.version("torch-vulkan")


@pytest.mark.parametrize("dtype", ALL + [torch.float16, torch.uint8, torch.complex64])
def test_roundtrip(dtype):
    x = torch.arange(24).reshape(4, 6).to(dtype)
    v = x.to("vk")
    assert v.device == torch.device("vk", 0) and v.dtype == dtype
    assert torch.equal(v.cpu(), x)


def test_noncontiguous_upload_and_download():
    x = make((5, 7), torch.float32)
    v = x.t().to("vk")
    assert torch.equal(v.cpu(), x.t())
    assert torch.equal(x.to("vk").t().cpu(), x.t())





def test_factories():
    with on_gpu():
        z = torch.zeros(3, 4, device="vk")
        o = torch.ones(2, dtype=torch.int64, device="vk")
        f = torch.full((2, 2), 7.5, device="vk", dtype=WIDE)
    check(z, torch.zeros(3, 4))
    check(o, torch.ones(2, dtype=torch.int64))
    check(f, torch.full((2, 2), 7.5, dtype=WIDE))
    check(torch.arange(2, 11, 3, device="vk"), torch.arange(2, 11, 3))
    check(torch.eye(3, device="vk"), torch.eye(3))
    r = torch.randn(100, device="vk")
    assert r.shape == (100,) and r.device.type == "vk" and r.std().item() > 0.5


@contextlib.contextmanager
def cpu_fallback(enabled):
    was = tv.cpu_fallback_enabled()
    tv.set_cpu_fallback(enabled)
    try:
        yield
    finally:
        tv.set_cpu_fallback(was)


def test_no_cpu_fallback_by_default():
    # (uint32, one of PyTorch's barely supported unsigned dtypes, has no sort
    # kernel: with the fallback off, the default, NotImplementedError naming
    # the op and the switch, counted as refused)
    x = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6], dtype=torch.uint32)
    name = "aten::sort.values_stable"
    with cpu_fallback(False):
        before = tv.fallback_counts()
        with pytest.raises(NotImplementedError, match=r"aten::sort\.values_stable has no Vulkan kernel.*"
                                                      r"TORCH_VK_CPU_FALLBACK=1.*set_cpu_fallback\(True\)"):
            torch.sort(x.to("vk"))
        after = tv.fallback_counts()
    assert after.get(name, 0) == before.get(name, 0)
    assert after[name + " (refused)"] == before.get(name + " (refused)", 0) + 1


def test_cpu_fallback_matches_and_is_counted():
    x = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6], dtype=torch.uint32)
    name = "aten::sort.values_stable"
    with cpu_fallback(True):
        assert tv.cpu_fallback_enabled()
        before = tv.fallback_counts().get(name, 0)
        with pytest.warns(UserWarning, match="no Vulkan kernel") if before == 0 else contextlib.nullcontext():
            got = torch.sort(x.to("vk")).values
        check(got, torch.sort(x).values)
        assert tv.fallback_counts()[name] == before + 1
        y = make((20,), WIDE)
        check(y.to("vk").sum(), y.sum())


FALLBACK_SCRIPT = """
import torch, torch_vulkan
x = torch.tensor([3, 1, 2], dtype=torch.uint32).to("vk")
try:
    torch.sort(x)
    print("ran", torch_vulkan.cpu_fallback_enabled())
except NotImplementedError:
    print("refused", torch_vulkan.cpu_fallback_enabled())
"""


@pytest.mark.parametrize("env,expected", [
    ({}, "refused"),
    ({"TORCH_VK_CPU_FALLBACK": "1"}, "ran"),
    ({"TORCH_VK_CPU_FALLBACK": "0"}, "refused"),
    ({"TORCH_VK_STRICT": "1"}, "refused"),
    ({"TORCH_VK_STRICT": "0"}, "ran"),  # (the older switch, kept)
    ({"TORCH_VK_STRICT": "0", "TORCH_VK_CPU_FALLBACK": "0"}, "refused"),
    ({"TORCH_VK_STRICT": "1", "TORCH_VK_CPU_FALLBACK": "1"}, "ran"),
], ids=lambda v: ",".join(f"{k}={x}" for k, x in v.items()) if isinstance(v, dict) else v)
def test_cpu_fallback_environment(env, expected):
    import subprocess
    import sys

    base = {k: v for k, v in os.environ.items() if k not in ("TORCH_VK_CPU_FALLBACK", "TORCH_VK_STRICT")}
    out = subprocess.run([sys.executable, "-c", FALLBACK_SCRIPT], env={**base, **env}, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == [expected, str(expected == "ran")]
    # (the older switch warns, once, that it goes in 0.4)
    assert out.stderr.count("TORCH_VK_STRICT is deprecated") == ("TORCH_VK_STRICT" in env)


def test_autograd():
    x = make((5,), torch.float32).requires_grad_()
    xv = x.detach().to("vk").requires_grad_()
    (xv * xv + 3 * xv).relu().sum().backward()
    (x * x + 3 * x).relu().sum().backward()
    check(xv.grad, x.grad)


def test_item_repr_and_memory_reuse():
    v = torch.tensor([1.5, 2.5], device="vk")
    assert v[1].item() == 2.5
    assert "device='vk:0'" in repr(v)
    tv.synchronize()
    start = tv.memory_stats()["allocated_bytes"]
    for _ in range(100):
        w = torch.ones(1000, device="vk") * 2
        del w
    tv.synchronize()
    assert tv.memory_stats()["allocated_bytes"] == start


UNMAPPED_SCRIPT = r"""
import torch, torch_vulkan as tv
torch.manual_seed(0)
x = torch.randn(1000, 37)
v = x.to("vk")
assert torch.equal(v.cpu(), x)  # (whole: a write and a read through host staging memory)
assert torch.equal(v[3:900:7, 5:30:3].cpu(), x[3:900:7, 5:30:3])  # (strided: the memory spanned)
assert torch.equal(v.t().cpu(), x.t()) and torch.equal(v[5].cpu(), x[5])
assert v[17, 3].item() == x[17, 3].item()
# (the sum against the exact one, not the CPU's to the last bit: the two are
# different float32 roundings of it, equal only for some inputs, and
# torch.randn's numbers differ between CPUs: docs/log/M58)
assert abs(v.sum().item() - x.double().sum().item()) <= 1e-6 * x.abs().sum().item()
w = torch.zeros(50, 40, device="vk")
w[::3, 1::2] = x[:17, :20]  # (a strided upload)
want = torch.zeros(50, 40)
want[::3, 1::2] = x[:17, :20]
assert torch.equal(w.cpu(), want)
z = torch.zeros(6, 8, dtype=torch.complex64, device="vk")
z[1::2, ::3] = torch.complex(x[:3, :3], x[3:6, :3])  # (complex: another copy kernel)
assert torch.equal(z[1::2, ::3].cpu(), torch.complex(x[:3, :3], x[3:6, :3])) and z[0].abs().sum().item() == 0
u = torch.full((10, 12), 7, dtype=torch.uint8).to("vk")
u[1::3, ::5] = torch.arange(9, dtype=torch.uint8).view(3, 3)  # (with TORCH_VK_DISABLE=int8: no 1-byte copy kernel)
want = torch.full((10, 12), 7, dtype=torch.uint8)
want[1::3, ::5] = torch.arange(9, dtype=torch.uint8).view(3, 3)
assert torch.equal(u.cpu(), want)
big = torch.randn(20_000_000)  # (80 MB: pieces of 64 MiB of staging)
assert torch.equal(big.to("vk").cpu(), big)
s = torch.arange(10.0, device="vk")
s.resize_(100)  # (the storage grows: a copy on the GPU)
assert torch.equal(s[:10].cpu(), torch.arange(10.0))
c = torch._lazy_clone(v)  # (copy on write: the copy when c is written)
c.add_(1)
assert torch.equal(v.cpu(), x) and torch.equal(c.cpu(), x + 1)
try:
    torch.arange(5, device="vk")[torch.tensor([7], device="vk")].cpu()
    raise AssertionError("no IndexError")
except IndexError:
    pass  # (the device's error word, still read on the host)
tv.set_cpu_fallback(True)
k = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6], dtype=torch.uint32)
assert torch.equal(torch.sort(k.to("vk")).values.cpu(), torch.sort(k).values)  # (the CPU fallback: copies both ways)
stats = tv.memory_stats()
assert stats["unmapped_bytes"] > 0 and stats["unmapped_bytes"] <= stats["reserved_bytes"], stats
print("ok")
"""


@pytest.mark.skipif(sys.maxsize < 2**32, reason="32-bit hosts have no unmapped memory (memory.rs, UNMAPPED_BASE)")
@pytest.mark.parametrize("env", [{}, {"TORCH_VK_DISABLE": "int8"}])
def test_unmapped_memory(env):
    # TORCH_VK_UNMAPPED=1 puts every tensor in device memory the host does
    # not map, where tensors go once the driver maps no more (docs/log/M55):
    # the host's reads and writes then go through copies, item(), strided
    # uploads and downloads (without a copy kernel for the type: read,
    # updated and written back), storage resizes, copy on write and the CPU
    # fallback included
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", UNMAPPED_SCRIPT], env=dict(os.environ, TORCH_VK_UNMAPPED="1", **env),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.split()[-1] == "ok"


def test_allocation_past_the_device_says_so():
    # a request no buffer or heap can take names its size and the limit
    # (at most size_t's range: on a 32-bit host torch refuses more itself)
    with pytest.raises(RuntimeError, match=r"maxBufferSize|out of device memory allocating"):
        torch.empty(min(2**62, MAX_NUMEL), dtype=torch.uint8, device="vk")
    x = torch.ones(3, device="vk")  # (and nothing is left broken)
    assert x.sum().item() == 3


def test_strided_views_share_memory():
    x = make((4, 6), torch.float32)
    v = x.to("vk")
    t = v.t()
    with on_gpu():
        t[1, 2] = 42.0
        e = v[:, :1].expand(4, 3) * 2
    x.t()[1, 2] = 42.0
    check(v, x)
    check(e, x[:, :1].expand(4, 3) * 2)


def test_more_than_four_dims_on_gpu():
    x = make((2, 3, 2, 3, 2, 2), torch.float32)
    p = x.permute(5, 4, 2, 0, 3, 1)  # 6 dims that cannot be merged: outer ones loop on the host
    with on_gpu():
        got = x.to("vk").permute(5, 4, 2, 0, 3, 1) + 1
    check(got, p + 1)


def test_out_argument_of_wrong_size_is_resized():
    # torch-directml and pytorch_ocl both return an empty tensor here (eye.m_out
    # through their CPU fallback); the result must be resized and filled.
    check(torch.eye(4, device="vk"), torch.eye(4))
    out = torch.empty(0, device="vk")
    torch.add(torch.ones(3, device="vk"), 1, out=out)
    check(out, torch.full((3,), 2.0))
    r = torch.empty(0, device="vk")
    torch.arange(5, out=r)
    check(r, torch.arange(5).float())


def test_inplace_metadata_ops():
    v = make((3, 4), torch.float32).to("vk")
    x = v.cpu()
    v.transpose_(0, 1).unsqueeze_(0)
    check(v, x.t().unsqueeze(0))
    v.resize_(2, 6)
    assert v.shape == (2, 6)


def test_fallback_with_several_outputs_writes_them_back():
    # frexp has no Vulkan kernel; its CPU results must reach the vk outputs.
    x = torch.tensor([0.0, 1.0, 0.75, -3.5, 1e-40, float("inf"), 1024.0])
    m, e = torch.frexp(x.to("vk"))
    wm, we = torch.frexp(x)
    assert torch.equal(m.cpu(), wm) and torch.equal(e.cpu(), we)
    mo, eo = torch.empty(7, device="vk"), torch.empty(7, dtype=torch.int32, device="vk")
    torch.frexp(x.to("vk"), out=(mo, eo))
    assert torch.equal(mo.cpu(), wm) and torch.equal(eo.cpu(), we)


def test_module_to_keeps_parameters():
    # (param.data = moved tensor, as for CUDA: the Parameter objects stay, so
    # an optimizer made before .to("vk") still holds them; lazy modules stay lazy)
    m = torch.nn.Linear(3, 4)
    w = m.weight
    m.to("vk")
    assert m.weight is w and w.device.type == "vk"
    m.to("cpu")
    assert m.weight is w and w.device.type == "cpu"
    lazy = torch.nn.LazyLinear(4).to("vk")
    assert lazy(torch.randn(2, 3, device="vk")).shape == (2, 4)
    assert lazy.weight.shape == (4, 3) and lazy.weight.device.type == "vk"


def test_swap_after_backward():
    # (no weak references left on parameters by the layout prediction)
    import weakref

    m = torch.nn.PReLU().to("vk")
    m(torch.randn(3, 2, device="vk")).sum().backward()
    assert weakref.getweakrefcount(m.weight) == 0
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        m.to(dtype=torch.half)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(False)
    assert m.weight.dtype == torch.half

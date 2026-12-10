"""Several devices, vk:0 and vk:1 (docs/log/M150).

The subprocesses list this process's own device twice in TORCH_VK_DEVICE:
two Vulkan devices on one GPU, each with its own memory pool, queue and
caches, so that the bookkeeping is tested on machines with one GPU (CI's
lavapipe too). Other devices the loader lists may not run torch-vulkan."""

import os
import subprocess
import sys
import textwrap

import torch_vulkan as tv
from _util import last_line


def run_two(script):
    names = [name for name, _ in tv.physical_devices()]
    mine = str(names.index(tv.device_name()))
    env = dict(os.environ, TORCH_VK_DEVICE=f"{mine},{mine}")
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=env, capture_output=True, text=True,
                         timeout=900)
    assert out.returncode == 0, out.stderr[-4000:]
    assert last_line(out.stdout) == "ok", out.stdout[-2000:]


def test_tensors_and_ops_on_each_device():
    run_two("""
        import torch, torch_vulkan
        assert torch.vk.device_count() == 2 and torch.vk.current_device() == 0
        torch.manual_seed(0)
        a, b = torch.randn(48, 40), torch.randn(40, 24)
        x0, x1, y1 = a.to("vk:0"), a.to("vk:1"), b.to("vk:1")
        assert (x0.device, x1.device) == (torch.device("vk:0"), torch.device("vk:1"))
        r = x1 @ y1 + (x1 @ y1).sin()
        assert r.device == torch.device("vk:1")
        torch.testing.assert_close(r.cpu(), a @ b + (a @ b).sin(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close((x0 * 2).sum().cpu(), (a * 2).sum())
        # new tensors from an op go to its tensors' device, not the current one
        assert torch.empty_like(x1).device == torch.device("vk:1")
        assert x1.new_zeros(3).device == torch.device("vk:1")
        # reductions, sorting, indexing, FFTs (per-device tables), float8
        torch.testing.assert_close(x1.sort(dim=1).values.cpu(), a.sort(dim=1).values)
        torch.testing.assert_close(x1[x1 > 0].cpu(), a[a > 0])
        torch.testing.assert_close(torch.fft.fft(x1).cpu(), torch.fft.fft(a), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(torch.fft.fft(x0[:, :30]).cpu(), torch.fft.fft(a[:, :30]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x1.to(torch.float8_e4m3fn).float().cpu(), a.to(torch.float8_e4m3fn).float())
        # an out-of-range index is reported by the device that met it
        import pytest
        with pytest.raises(IndexError):
            torch.arange(4.0, device="vk:1")[torch.tensor([7], device="vk:1")].cpu()
        torch.testing.assert_close(x0[torch.tensor([1], device="vk:0")].cpu(), a[[1]])
        print("ok")
    """)


def test_copies_between_devices():
    run_two("""
        import torch, torch_vulkan
        a = torch.randn(30, 20)
        x1 = a.to("vk:1")
        for y in (x1.to("vk:0"), x1.to(torch.device("vk", 0)), torch.empty(30, 20, device="vk:0").copy_(x1)):
            assert y.device == torch.device("vk:0")
            assert torch.equal(y.cpu(), a)
        # non-contiguous, conjugated and 16-bit sources
        assert torch.equal(x1.t().to("vk:0").cpu(), a.t())
        c = torch.randn(5, 4, dtype=torch.complex64)
        assert torch.equal(c.to("vk:1").conj().to("vk:0").cpu(), c.conj())
        h = a.half()
        assert torch.equal(h.to("vk:1").to("vk:0").cpu(), h)
        z = torch.zeros(30, 20, device="vk:1")
        z[:, :10].copy_(a[:, :10].to("vk:0"))
        assert torch.equal(z.cpu()[:, :10], a[:, :10]) and z.cpu()[:, 10:].abs().sum() == 0
        print("ok")
    """)


def test_mixing_devices_is_an_error():
    run_two("""
        import pytest, torch, torch_vulkan
        x0, x1 = torch.ones(4, device="vk:0"), torch.ones(4, device="vk:1")
        for f in (lambda: x0 + x1, lambda: torch.mm(x0.view(2, 2), x1.view(2, 2)), lambda: x0.add_(x1),
                  lambda: torch.cat([x0, x1])):
            with pytest.raises(RuntimeError, match="same device"):
                f()
        with pytest.raises(RuntimeError, match="vk:2 does not exist"):
            torch.empty(2, device="vk:2")
        print("ok")
    """)


def test_current_device():
    run_two("""
        import threading, torch, torch_vulkan
        assert torch.ones(1, device="vk").device == torch.device("vk:0")
        with torch.vk.device(1):
            assert torch.vk.current_device() == 1
            assert torch.ones(1, device="vk").device == torch.device("vk:1")
            assert torch.randn(3, device="vk").device == torch.device("vk:1")
        assert torch.vk.current_device() == 0
        torch.vk.set_device("vk:1")
        assert torch.zeros(2, device="vk").device == torch.device("vk:1")
        # per thread: another thread starts on vk:0
        seen = []
        t = threading.Thread(target=lambda: seen.append(torch.ones(1, device="vk").device))
        t.start(); t.join()
        assert seen == [torch.device("vk:0")], seen
        torch.vk.set_device(0)
        assert torch.vk.device_name(1) == torch.vk.device_name(0)
        torch.vk.synchronize()
        torch.vk.synchronize(1)
        torch_vulkan.empty_cache()
        print("ok")
    """)


def test_training_on_the_second_device():
    run_two("""
        import torch, torch_vulkan
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                                    torch.nn.Flatten(), torch.nn.Linear(8 * 6 * 6, 10))
        ref = [p.detach().clone() for p in model.parameters()]
        x, y = torch.randn(4, 3, 8, 8), torch.randint(0, 10, (4,))
        steps = []
        for device in ("cpu", "vk:1"):
            m = model.to(device)
            with torch.no_grad():
                for p, r in zip(m.parameters(), ref):
                    p.copy_(r)
            opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
            for _ in range(3):
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(m(x.to(device)), y.to(device))
                loss.backward()
                opt.step()
            steps.append([p.detach().cpu() for p in m.parameters()])
            assert all(p.device == torch.device(device) and p.grad.device == torch.device(device)
                       for p in m.parameters())
        for a, b in zip(*steps):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        # memory is the device's own
        before = torch_vulkan.memory_stats(0)["allocated_bytes"]
        big = torch.empty(1 << 20, device="vk:1")
        assert torch_vulkan.memory_stats(0)["allocated_bytes"] == before
        assert torch_vulkan.memory_stats(1)["allocated_bytes"] >= 4 << 20
        print("ok")
    """)


def test_graph_on_the_second_device():
    run_two("""
        import torch, torch_vulkan
        x = torch.zeros(64, device="vk:1")
        with torch.vk.device(1):
            y = x * 2 + 1  # (warm up)
            g = torch_vulkan.VkGraph()
            with torch_vulkan.graph(g):
                y = x * 2 + 1
        x.fill_(3.0)
        g.replay()  # (from vk:0: it replays on vk:1)
        assert torch.equal(y.cpu(), torch.full((64,), 7.0))
        print("ok")
    """)

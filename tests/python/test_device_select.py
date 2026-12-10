"""TORCH_VK_DEVICE: which Vulkan device torch-vulkan runs on (docs/log/M89).

Only the device this process already runs on is chosen in the
subprocesses: other devices the loader lists (llvmpipe beside a GPU, an old
driver) may not run torch-vulkan."""

import os
import subprocess
import sys

import torch_vulkan as tv
from _util import last_line

KINDS = {"discrete", "integrated", "virtual", "cpu", "other"}
SCRIPT = """
import torch, torch_vulkan as tv
x = torch.arange(4.0, device="vk")
print((x * 2).sum().item(), "|", tv.device_name())
"""


def run_with(value):
    env = dict(os.environ, TORCH_VK_DEVICE=value)
    return subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)


def test_physical_devices_lists_this_device():
    devices = tv.physical_devices()
    assert devices and all(isinstance(name, str) and kind in KINDS for name, kind in devices), devices
    assert tv.device_name() in [name for name, _ in devices]


def test_device_by_index_and_by_name():
    names = [name for name, _ in tv.physical_devices()]
    mine = tv.device_name()
    for value in (str(names.index(mine)), mine.upper(), mine[: max(3, len(mine) // 2)].lower()):
        out = run_with(value)
        assert out.returncode == 0, out.stderr[-3000:]
        total, name = last_line(out.stdout).split(" | ")
        # (a part of the name picks the first device that has it)
        first = next(n for n in names if value.lower() in n.lower()) if not value.isdigit() else mine
        assert (float(total), name) == (12.0, first)


def test_device_not_found_lists_the_devices():
    n = len(tv.physical_devices())
    for value in (str(n), "no such device"):
        out = run_with(value)
        assert out.returncode != 0
        assert f"TORCH_VK_DEVICE={value} matches none of the Vulkan devices" in out.stderr, out.stderr[-3000:]
        assert f"0: {tv.physical_devices()[0][0]}" in out.stderr


def test_only_listed_devices_exist():
    # vk:i past TORCH_VK_DEVICE's list is an error, not vk:0 (M150)
    import pytest
    import torch

    n = torch.vk.device_count()
    for make in (lambda: torch.empty(3, device=f"vk:{n}"), lambda: torch.ones(3).to(f"vk:{n}"),
                 lambda: torch.ones(3, device="vk").to(f"vk:{n}")):
        with pytest.raises(RuntimeError, match=f"vk:{n} does not exist"):
            make()
    assert torch.ones(3, device="vk:0").device == torch.device("vk:0")

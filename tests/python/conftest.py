"""Session-wide checks for the torch_vulkan tests.

Run with TORCH_VK_VALIDATE=1 to also fail on any Vulkan validation message.
"""

import pytest

from torch_vulkan import _native


@pytest.fixture(scope="session", autouse=True)
def validation_clean():
    yield
    _native.synchronize()
    assert _native.validation_issues() == 0, "Vulkan validation layer reported problems (see stderr)"


def _has_float64():
    return bool(_native.capabilities() & 1)


_cpu_threads = None


def pytest_configure(config):
    config.addinivalue_line("markers", "float64: needs a GPU with float64 arithmetic (shaderFloat64)")
    # On Termux the CPU computes the references with one thread (_util.py's
    # SINGLE_THREADED_CPU); vk's kernels don't use PyTorch's CPU threads.
    # The tests that run a script in a subprocess compute references there
    # too: OMP_NUM_THREADS gives them one thread from the start (#165).
    from _util import SINGLE_THREADED_CPU

    if SINGLE_THREADED_CPU:
        import os

        import torch

        global _cpu_threads
        _cpu_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        os.environ["OMP_NUM_THREADS"] = "1"


def pytest_unconfigure(config):
    if _cpu_threads is not None:
        import torch

        torch.set_num_threads(_cpu_threads)


def pytest_collection_modifyitems(config, items):
    """On GPUs without float64 (where vk float64 / complex128 tensors are a
    TypeError, as on MPS), skip the tests of those dtypes: parametrized with
    one, or marked `float64`."""
    if _has_float64():
        return
    import torch

    wide = (torch.float64, torch.complex128)
    skip = pytest.mark.skip(reason="this GPU has no float64 arithmetic")
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        values = [v for p in params.values() for v in (p if isinstance(p, (tuple, list)) else (p,))]
        if any(v in wide for v in values if isinstance(v, torch.dtype)) or item.get_closest_marker("float64"):
            item.add_marker(skip)

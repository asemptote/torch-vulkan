"""Output layouts of Python kernels as PyTorch predicts them.

PyTorch's shape-only machinery (meta kernels, FakeTensor and therefore
torch.compile) predicts each op's output shapes and strides; a backend's
outputs must agree. Kernels written in Python (_kernels.py, and PyTorch's
decompositions registered by _decomp.py) build their results from other
ops, so their strides follow whatever those ops produced. `with_layout`
wraps such a kernel: the first call with a given input signature runs the
op under FakeTensorMode on fake "vk" tensors to learn the layout (cached),
and results whose strides differ are copied into that layout.
"""

import functools
import threading

import torch
from torch.utils._pytree import tree_flatten, tree_map

_MISSING = object()
_cache = {}
_local = threading.local()


def _signature(value):
    """A hashable description of an argument: tensors by layout, others by value."""
    if isinstance(value, torch.Tensor):
        return ("T", tuple(value.shape), tuple(value.stride()), value.dtype, value.device.type)
    if isinstance(value, (list, tuple)):
        return tuple(_signature(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _signature(v)) for k, v in value.items()))
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


def _fake_layouts(op, args, kwargs):
    """[(shape, stride) or None per tensor output] as FakeTensor predicts, or None."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    _local.busy = True
    try:
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            def fake(t):
                # (from a meta tensor of the same layout, not from t: the mode
                # memoizes its inputs by weak reference, and a weakref to a
                # parameter makes torch.utils.swap_tensors refuse it)
                if not isinstance(t, torch.Tensor):
                    return t
                meta = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")
                return mode.fake_tensor_converter.from_meta_and_device(mode, meta, t.device)

            out = op(*tree_map(fake, args), **tree_map(fake, kwargs))
        leaves, _ = tree_flatten(out)
        return [(tuple(t.shape), tuple(t.stride())) if isinstance(t, torch.Tensor) else None for t in leaves]
    except Exception:
        return None  # no meta kernel, data-dependent shapes, ...: keep our layout
    finally:
        _local.busy = False


def _relayout(t, layout):
    if not isinstance(t, torch.Tensor) or layout is None:
        return t
    shape, stride = layout
    if tuple(t.shape) != shape:
        return t
    # A view into a larger buffer (nonzero offset) is copied too: an op's
    # output starts at its own storage, as PyTorch predicts.
    if t.storage_offset() == 0 and (tuple(t.stride()) == stride or t.numel() <= 1):
        return t
    out = torch.empty_strided(shape, stride, dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


# Ops whose CPU kernels lay their result out in the memory format of an
# input (by argument index) where the meta kernels say contiguous: the
# padding backwards (grad_input as the input).
FOLLOW_INPUT = {f"{kind}_pad{d}d_backward": 1 for kind in ("reflection", "replication") for d in (1, 2, 3)}
# Ops whose kernels lay their results out contiguously, as their meta kernels
# say, and whose meta kernels refuse some arguments vk computes (PyTorch 2.15's
# grid_sampler_3d refuses 5-D bicubic off the CPU and CUDA, logging an error
# from FakeTensor): no FakeTensor run for them.
CONTIGUOUS = {"grid_sampler_3d"}


def _vk_device_index(args, kwargs):
    """The index of the first vk tensor's device among an op's arguments."""
    for x in (*args, *kwargs.values()):
        if isinstance(x, torch.Tensor):
            if x.device.type == "vk":
                return x.device.index
        elif isinstance(x, (list, tuple)):
            for y in x:
                if isinstance(y, torch.Tensor) and y.device.type == "vk":
                    return y.device.index
    return None


def with_layout(op, kernel):
    """`kernel` (implementing OpOverload `op`) with outputs laid out as FakeTensor predicts."""

    from . import _native

    @functools.wraps(kernel)
    def wrapped(*args, **kwargs):
        # A kernel runs below the dispatcher: torch function modes active
        # in the caller (e.g. torch._refs' TorchRefsMode) must not see the
        # ops it is made of, as they would not see a C++ kernel's.
        with torch._C.DisableTorchFunction():
            if several_devices:
                # (with its tensors' device current, as C++ kernels:
                # csrc/device.h)
                device = _vk_device_index(args, kwargs)
                if device is not None and device != _native.current_device():
                    previous = _native.current_device()
                    _native.set_device(device)
                    try:
                        return _laid_out(*args, **kwargs)
                    finally:
                        _native.set_device(previous)
            return _laid_out(*args, **kwargs)

    several_devices = _native.device_count() > 1

    follow = FOLLOW_INPUT.get(op._schema.name.split("::", 1)[1])
    contiguous = op._schema.name.split("::", 1)[1] in CONTIGUOUS

    def _laid_out(*args, **kwargs):
        result = kernel(*args, **kwargs)
        if getattr(_local, "busy", False) or op._schema.is_mutable:
            return result  # (in-place and out= kernels write into given tensors)
        if contiguous and isinstance(result, torch.Tensor):
            return result.contiguous()
        if follow is not None and isinstance(result, torch.Tensor) and isinstance(args[follow], torch.Tensor):
            from torch._prims_common import suggest_memory_format

            return result.contiguous(memory_format=suggest_memory_format(args[follow]))
        key = (op, _signature(args), _signature(kwargs))
        layouts = _cache.get(key, _MISSING)
        if layouts is _MISSING:
            layouts = _fake_layouts(op, args, kwargs)
            _cache[key] = layouts
        if layouts is None:
            return result
        leaves, spec = tree_flatten(result)
        if len(leaves) != len(layouts):
            return result
        return spec.unflatten([_relayout(t, layout) for t, layout in zip(leaves, layouts)])

    return wrapped

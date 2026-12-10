"""torch.compile backend "vk_graphs": the graphs Dynamo captures run as
replayed vk graphs (docs/log/M80), like ``mode="reduce-overhead"`` on CUDA.

    model = torch.compile(model, backend="vk_graphs")

Each compiled graph is run eagerly once per input signature (shapes,
strides, dtypes, non-tensor arguments), then captured into a
:class:`torch_vulkan.VkGraph`; later calls with that signature copy their
inputs into the capture's and replay it. That removes the host's per-kernel
cost, which dominates small models and per-token decoding steps; kernels are
not fused (#28).

- Parameters and other tensors Dynamo marks as static are used in place,
  not copied (a different tensor recaptures). Other inputs are copied in;
  inputs the graph changes in place (a batch norm's running statistics, say)
  are copied back after each replay.
- Outputs are fresh tensors (copies of the capture's), as eagerly.
- Graphs that need gradients, graphs with inputs off "vk", and graphs that
  cannot be captured (a ``.item()``, data-dependent shapes) run eagerly, as
  ``backend="eager"`` would. So do calls made while another capture runs.
- Random ops would repeat their numbers on every replay: graphs that draw
  random numbers run eagerly.
"""

import torch

from . import _native
from ._graphs import VkGraph, graph, is_current_stream_capturing

__all__ = ["vk_graphs"]


def vk_graphs(gm, example_inputs):
    """The ``torch.compile`` backend (also registered as ``"vk_graphs"``)."""
    return _Runner(gm)


def _is_vk(x):
    return isinstance(x, torch.Tensor) and x.device.type == "vk"


def _static(x):
    # (parameters, and what Dynamo marks as having a static address)
    return isinstance(x, torch.nn.Parameter) or getattr(x, "_dynamo_static_input_type", None) is not None


def _version(x):
    try:
        return x._version
    except RuntimeError:  # (inference tensors have no version counter)
        return None


class _Capture:
    def __init__(self, graph, inputs, outputs, copy_in, copy_back, flat_out, spec):
        self.graph = graph
        self.inputs = inputs  # the tensors the graph reads (static ones or its copies)
        self.outputs = outputs
        self.copy_in = copy_in  # input indices copied in before a replay
        self.copy_back = copy_back  # input indices copied back after one
        self.flat_out = flat_out
        self.spec = spec


class _Runner:
    def __init__(self, gm):
        self.gm = gm
        self.captures = {}

    def _key(self, args):
        key = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if not _is_vk(a):
                    return None
                k = (tuple(a.shape), a.stride(), a.dtype, a.storage_offset(), a.requires_grad)
                if _static(a):
                    k += (a.data_ptr(),)
                key.append(k)
            elif isinstance(a, (int, float, bool, str, type(None), torch.SymInt)):
                key.append((type(a), a))
            else:
                return None
        return tuple(key)

    def __call__(self, *args):
        if is_current_stream_capturing():
            return self.gm(*args)
        grad = torch.is_grad_enabled() and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
        key = None if grad else self._key(args)
        if key is None:
            return self.gm(*args)
        if key not in self.captures:
            capture, out = self._capture(args)
            self.captures[key] = capture
            return out
        c = self.captures[key]
        if c is None:
            return self.gm(*args)
        for i in c.copy_in:
            if args[i].data_ptr() != c.inputs[i].data_ptr():
                c.inputs[i].copy_(args[i])
        c.graph.replay()
        for i in c.copy_back:
            if args[i].data_ptr() != c.inputs[i].data_ptr():
                args[i].copy_(c.inputs[i])
        flat = [o.clone() if isinstance(o, torch.Tensor) else o for o in c.flat_out]
        return torch.utils._pytree.tree_unflatten(flat, c.spec)

    def _capture(self, args):
        """Runs the graph eagerly on `args` (the call's result), then captures
        it on copies of the inputs. Returns (capture or None, result)."""
        versions = [_version(a) if isinstance(a, torch.Tensor) else None for a in args]
        rng = _native.get_rng_state()
        out = self.gm(*args)
        if _native.get_rng_state() != rng:
            return None, out  # (random numbers: a replay would repeat them)
        inputs, copy_in, copy_back = list(args), [], []
        for i, a in enumerate(args):
            if not isinstance(a, torch.Tensor) or _static(a):
                continue
            v = versions[i]
            if v is None or _version(a) != v:
                copy_back.append(i)
            s = torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=a.device)
            s.copy_(a)
            inputs[i] = s
            copy_in.append(i)
        g = VkGraph()
        try:
            with graph(g):
                static_out = self.gm(*inputs)
        except RuntimeError:
            return None, out
        flat, spec = torch.utils._pytree.tree_flatten(static_out)
        return _Capture(g, inputs, static_out, copy_in, copy_back, flat, spec), out

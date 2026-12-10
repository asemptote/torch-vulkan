"""Graph capture and replay for "vk" (docs/log/M80), like CUDA graphs.

A fixed-shape step (an LSTM time step, a decoder's per-token step, a
training step) runs the same kernels on the same memory every time; eagerly
it pays the host's dispatch and recording cost for each kernel, every step.
Captured once, it is replayed as one command that executes the command
buffers the capture recorded::

    g = torch_vulkan.VkGraph()
    static_x = torch.zeros(64, 128, device="vk")
    step(static_x)                      # warm up eagerly first
    with torch_vulkan.graph(g):
        static_y = step(static_x)
    for x in inputs:
        static_x.copy_(x)               # new input, in place
        g.replay()                      # static_y now holds step(x)

As for CUDA graphs:

- Shapes and memory are fixed: the graph reads its inputs and writes its
  outputs at the addresses they had while capturing. Update inputs in place
  and keep them (and the outputs) alive while the graph is used. Memory
  allocated during the capture is the graph's: it is not handed out again
  until the graph is released, even after the tensors are freed.
- Nothing in the captured region may wait for the GPU: no ``.item()``,
  ``.cpu()``, printing, host-to-device copies, ops with data-dependent
  output shapes (``nonzero``, boolean masks) or synchronize. They raise, and
  the capture is abandoned.
- Random ops repeat the same numbers on every replay (the generator's offset
  is part of the recorded commands); a warning says so.
- Warm up eagerly first, so that lazily created state (kernels, caches,
  autograd's buffers) exists before the capture.
- A graph's commands always run in one submission: keep a graph well under
  a second of GPU time (drivers cancel long submissions: Windows after
  2 s, Intel's under Linux after 20 s).
"""

import contextlib
import warnings

from . import _native

__all__ = ["VkGraph", "graph", "is_current_stream_capturing"]


@contextlib.contextmanager
def _on(device):
    """Device ``device`` current inside (a graph's commands belong to the
    device that captured them)."""
    previous = _native.current_device()
    if device is None or device == previous:
        yield
        return
    _native.set_device(device)
    try:
        yield
    finally:
        _native.set_device(previous)


class VkGraph:
    """A captured sequence of vk commands; see the module's documentation.
    It captures the current device's commands, and replays on that device."""

    def __init__(self):
        self._id = None
        self._capturing = False
        self._rng = None
        self._device = None

    def capture_begin(self):
        if self._id is not None or self._capturing:
            raise RuntimeError("torch_vulkan.VkGraph: this graph was captured already; reset() it first")
        self._rng = _native.get_rng_state()
        self._device = _native.current_device()
        self._id = _native.graph_begin_capture()
        self._capturing = True

    def capture_end(self):
        if not self._capturing:
            raise RuntimeError("torch_vulkan.VkGraph: no capture in progress")
        with _on(self._device):
            _native.graph_end_capture()
        self._capturing = False
        if _native.get_rng_state() != self._rng:
            warnings.warn(
                "torch_vulkan.VkGraph: random numbers were drawn while capturing; every replay repeats the same ones",
                stacklevel=3,
            )

    def _abort(self):
        with _on(self._device):
            _native.graph_abort_capture()
        self._capturing = False
        self._id = None

    def replay(self):
        if self._id is None or self._capturing:
            raise RuntimeError("torch_vulkan.VkGraph: nothing captured to replay")
        with _on(self._device):
            _native.graph_replay(self._id)

    def reset(self):
        """Releases the graph's commands and memory."""
        if self._capturing:
            self._abort()
        if self._id is not None:
            with _on(self._device):
                _native.graph_release(self._id)
            self._id = None

    def __del__(self):
        try:
            self.reset()
        except Exception:  # (interpreter teardown)
            pass


@contextlib.contextmanager
def graph(vk_graph):
    """Captures the vk work queued inside the ``with`` block into
    ``vk_graph`` (as ``torch.cuda.graph``). On an error inside, the capture
    is abandoned and the error raised."""
    vk_graph.capture_begin()
    try:
        yield vk_graph
    except BaseException:
        vk_graph._abort()
        raise
    vk_graph.capture_end()


def is_current_stream_capturing():
    """Whether a graph capture is in progress."""
    return _native.graph_capturing() is not None

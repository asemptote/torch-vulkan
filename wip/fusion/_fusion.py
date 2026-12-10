"""torch.compile backend "vk": element-wise ops fused into single kernels
(docs/log/M151).

    model = torch.compile(model, backend="vk")

AOTAutograd traces the forward graph (and, for training, the backward
graph) as aten ops; in each, runs of element-wise ops on tensors of one
shape and dtype (float32, float16, bfloat16) become one launch of
shaders/fused.slang, which runs them as a small program for each element:
GPT-2's tanh GELU (seven ops), a bias, activation and residual add, an
activation's backward times its gradient. The inputs are read once and the
outputs written once, instead of each op reading and writing memory. The
other ops run as they would eagerly.

Each op in a fused kernel computes what its own kernel computes (the kernels
share the formulas), but in float32 registers between ops: in float16 and
bfloat16, values are no longer rounded to 16 bits between the ops of a run,
as with inductor's fusion on CUDA.
"""

import struct

import torch
import torch.fx

from . import _native

__all__ = ["vk", "fuse"]

# (opcodes.txt: the codes shaders/fused.slang's ops take)
_CODES = {}


def _opcodes():
    if not _CODES:
        _CODES.update(_native.opcodes())
    return _CODES


UNARY, BINARY, COMPARE, WHERE, CONST = 0, 1, 2, 3, 4
MAX_INPUTS, MAX_OUTPUTS, MAX_OPS, REGS = 8, 4, 48, 16
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)

aten = torch.ops.aten


def _u(name, *params):
    return lambda args, kw: (UNARY, "UNARY_" + name, [args[0]], params)


def _b(name, *params):
    return lambda args, kw: (BINARY, "BINARY_" + name, [args[0], args[1]], params)


def _c(name):
    return lambda args, kw: (COMPARE, "COMPARE_" + name, [args[0], args[1]], ())


def _arg(args, kw, i, name, default):
    return args[i] if len(args) > i else kw.get(name, default)


def _gelu(args, kw):
    tanh = _arg(args, kw, 1, "approximate", "none") == "tanh"
    return UNARY, "UNARY_GELU_TANH" if tanh else "UNARY_GELU", [args[0]], ()


def _gelu_backward(args, kw):
    tanh = _arg(args, kw, 2, "approximate", "none") == "tanh"
    return BINARY, "BINARY_GELU_TANH_BACKWARD" if tanh else "BINARY_GELU_BACKWARD", [args[0], args[1]], ()


def _add(sub):
    def f(args, kw):
        alpha = kw.get("alpha", 1)
        if alpha != 1:
            return None
        return BINARY, "BINARY_SUB" if sub else "BINARY_ADD", [args[0], args[1]], ()
    return f


def _pow_scalar(args, kw):
    e = args[1]
    if e == 2:
        return BINARY, "BINARY_MUL", [args[0], args[0]], ()
    return BINARY, "BINARY_POW", [args[0], float(e)], ()


def _clamp(args, kw):
    lo, hi = _arg(args, kw, 1, "min", None), _arg(args, kw, 2, "max", None)
    if isinstance(lo, torch.fx.Node) or isinstance(hi, torch.fx.Node):
        return None
    if lo is None and hi is None:
        return None
    lo = float("-inf") if lo is None else float(lo)
    hi = float("inf") if hi is None else float(hi)
    return UNARY, "UNARY_CLAMP", [args[0]], (lo, hi, 0.0)


def _hardtanh(args, kw):
    lo, hi = float(_arg(args, kw, 1, "min_val", -1.0)), float(_arg(args, kw, 2, "max_val", 1.0))
    return UNARY, "UNARY_HARDTANH", [args[0]], (lo, hi)


def _leaky_relu(args, kw):
    return UNARY, "UNARY_LEAKY_RELU", [args[0]], (float(_arg(args, kw, 1, "negative_slope", 0.01)),)


def _threshold_backward(args, kw):
    return BINARY, "BINARY_THRESHOLD_BACKWARD", [args[0], args[1]], (float(args[2]),)


def _leaky_relu_backward(args, kw):
    if args[3]:  # (self_is_result)
        return None
    return BINARY, "BINARY_LEAKY_RELU_BACKWARD", [args[0], args[1]], (float(args[2]),)


def _hardtanh_backward(args, kw):
    return BINARY, "BINARY_HARDTANH_BACKWARD", [args[0], args[1]], (float(args[2]), float(args[3]))


def _where(args, kw):
    return WHERE, None, [args[0], args[1], args[2]], ()


def _div(args, kw):
    if kw.get("rounding_mode") is not None or len(args) > 2:
        return None
    return BINARY, "BINARY_DIV", [args[0], args[1]], ()


# aten op -> (kind, code name, operands (nodes or numbers), params) or None
_OPS = {
    aten.neg.default: _u("NEG"),
    aten.abs.default: _u("ABS"),
    aten.relu.default: _u("RELU"),
    aten.sqrt.default: _u("SQRT"),
    aten.rsqrt.default: _u("RSQRT"),
    aten.reciprocal.default: _u("RECIPROCAL"),
    aten.exp.default: _u("EXP"),
    aten.exp2.default: _u("EXP2"),
    aten.expm1.default: _u("EXPM1"),
    aten.log.default: _u("LOG"),
    aten.log2.default: _u("LOG2"),
    aten.log1p.default: _u("LOG1P"),
    aten.sin.default: _u("SIN"),
    aten.cos.default: _u("COS"),
    aten.tanh.default: _u("TANH"),
    aten.sigmoid.default: _u("SIGMOID"),
    aten.erf.default: _u("ERF"),
    aten.erfc.default: _u("ERFC"),
    aten.floor.default: _u("FLOOR"),
    aten.ceil.default: _u("CEIL"),
    aten.trunc.default: _u("TRUNC"),
    aten.silu.default: _u("SILU"),
    aten.mish.default: _u("MISH"),
    aten.hardswish.default: _u("HARDSWISH"),
    aten.hardsigmoid.default: _u("HARDSIGMOID"),
    aten.gelu.default: _gelu,
    aten.clamp.default: _clamp,
    aten.hardtanh.default: _hardtanh,
    aten.leaky_relu.default: _leaky_relu,
    aten.add.Tensor: _add(False),
    aten.add.Scalar: _add(False),
    aten.sub.Tensor: _add(True),
    aten.sub.Scalar: _add(True),
    aten.mul.Tensor: _b("MUL"),
    aten.mul.Scalar: _b("MUL"),
    aten.div.Tensor: _div,
    aten.div.Scalar: _div,
    aten.maximum.default: _b("MAXIMUM"),
    aten.minimum.default: _b("MINIMUM"),
    aten.pow.Tensor_Scalar: _pow_scalar,
    aten.pow.Tensor_Tensor: _b("POW"),
    aten.atan2.default: _b("ATAN2"),
    aten.gelu_backward.default: _gelu_backward,
    aten.silu_backward.default: _b("SILU_BACKWARD"),
    aten.sigmoid_backward.default: _b("SIGMOID_BACKWARD"),
    aten.tanh_backward.default: _b("TANH_BACKWARD"),
    aten.mish_backward.default: _b("MISH_BACKWARD"),
    aten.hardswish_backward.default: _b("HARDSWISH_BACKWARD"),
    aten.hardsigmoid_backward.default: _b("HARDSIGMOID_BACKWARD"),
    aten.threshold_backward.default: _threshold_backward,
    aten.leaky_relu_backward.default: _leaky_relu_backward,
    aten.hardtanh_backward.default: _hardtanh_backward,
    aten.gt.Tensor: _c("GT"), aten.gt.Scalar: _c("GT"),
    aten.ge.Tensor: _c("GE"), aten.ge.Scalar: _c("GE"),
    aten.lt.Tensor: _c("LT"), aten.lt.Scalar: _c("LT"),
    aten.le.Tensor: _c("LE"), aten.le.Scalar: _c("LE"),
    aten.eq.Tensor: _c("EQ"), aten.eq.Scalar: _c("EQ"),
    aten.ne.Tensor: _c("NE"), aten.ne.Scalar: _c("NE"),
    aten.where.self: _where,
}


def _val(n):
    return n.meta.get("val") if isinstance(n, torch.fx.Node) else None


def _contiguous(t):
    return t.is_contiguous()


def _input_mode(t, shape):
    """How tensor meta `t` feeds a kernel over `shape`: (mode, inner, len),
    or None if it cannot (shaders/fused.slang)."""
    if t.numel() == 1:
        return (1, 1, 1)
    if tuple(t.shape) == tuple(shape):
        return (0, 1, 1) if _contiguous(t) else None
    ts = (1,) * (len(shape) - t.dim()) + tuple(t.shape)
    if len(ts) != len(shape):
        return None
    dims = [d for d in range(len(shape)) if ts[d] != 1]
    if len(dims) != 1:
        return None
    d = dims[0]
    if ts[d] != shape[d]:
        return None
    # (its elements along d must be adjacent in memory)
    stride = t.stride()[t.dim() - (len(shape) - d)]
    if stride != 1:
        return None
    inner = 1
    for s in shape[d + 1:]:
        inner *= s
    return (2, inner, shape[d])


class _Op:
    def __init__(self, node, kind, code, operands, params):
        self.node, self.kind, self.code, self.operands, self.params = node, kind, code, operands, params


def _classify(node):
    """The node as a fused op (_Op), or None."""
    if node.op != "call_function" or node.target not in _OPS:
        return None
    out = _val(node)
    if not isinstance(out, torch.Tensor) or out.device.type != "vk":
        return None
    spec = _OPS[node.target](node.args, node.kwargs)
    if spec is None:
        return None
    kind, code, operands, params = spec
    shape = tuple(out.shape)
    if out.numel() == 0 or out.numel() >= (1 << 31):
        return None
    # comparisons give bool: only inside a run (their users must be fused too)
    if out.dtype not in _FLOATS and not (kind == COMPARE and out.dtype == torch.bool):
        return None
    for x in operands:
        if isinstance(x, torch.fx.Node):
            v = _val(x)
            if not isinstance(v, torch.Tensor):
                return None
            if v.device.type == "cpu" and v.dim() == 0:
                return None  # (a CPU scalar tensor)
            if v.device != out.device and v.dtype is not torch.bool:
                return None
            if _input_mode(v, shape) is None:
                return None
        elif not isinstance(x, (int, float, bool)):
            return None
    return _Op(node, kind, code, operands, params)


class _Run:
    """A run of fusible nodes over one shape and dtype."""

    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ops = []

    def key(self):
        return self.shape, self.dtype, self.device


def _float_dtype(op):
    v = _val(op.node)
    if v.dtype in _FLOATS:
        return v.dtype
    # (a comparison: the dtype of its float operand)
    for x in op.operands:
        if isinstance(x, torch.fx.Node) and _val(x).dtype in _FLOATS:
            return _val(x).dtype
    return None


def _program(run, inputs, outputs):
    """The program words and register of each value, or None if it needs
    more registers than the kernel has."""
    codes = _opcodes()
    reg = {}
    words_ops = []
    free = []
    nregs = len(inputs)
    for k, x in enumerate(inputs):
        reg[x] = k
    # last use of each node within the run, to free registers
    position = {op.node: i for i, op in enumerate(run.ops)}
    last = {}
    for i, op in enumerate(run.ops):
        for x in op.operands:
            if isinstance(x, torch.fx.Node):
                last[x] = i
    keep = set(outputs)
    consts = {}

    def new_reg():
        nonlocal nregs
        if free:
            return free.pop()
        if nregs >= REGS:
            raise _TooBig()
        nregs += 1
        return nregs - 1

    def operand(x):
        if isinstance(x, torch.fx.Node):
            return reg[x]
        v = float(x)
        key = struct.pack("<f", v)
        if key not in consts:
            r = new_reg()
            consts[key] = r
            words_ops.append([CONST, 0, r, 0, 0, 0, _bits(v), 0, 0])
        return consts[key]

    try:
        for i, op in enumerate(run.ops):
            srcs = [operand(x) for x in op.operands] + [0, 0, 0]
            # registers of operands whose last use is here can be reused
            for x in op.operands:
                if isinstance(x, torch.fx.Node) and last.get(x) == i and x not in keep and x in position:
                    free.append(reg[x])
            dst = new_reg()
            reg[op.node] = dst
            code = 0 if op.code is None else codes[op.code]
            params = list(op.params) + [0.0, 0.0, 0.0]
            words_ops.append([op.kind, code, dst, srcs[0], srcs[1], srcs[2],
                              _bits(params[0]), _bits(params[1]), _bits(params[2])])
    except _TooBig:
        return None
    if len(words_ops) > MAX_OPS:
        return None
    words = [len(inputs), len(words_ops), len(outputs), 0]
    for x in inputs:
        words += list(_input_mode(_val(x), run.shape))
    words += [0] * (28 - len(words))
    words += [reg[o] for o in outputs] + [0] * (MAX_OUTPUTS - len(outputs))
    for w in words_ops:
        words += w
    return words


class _TooBig(Exception):
    pass


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def fuse(gm):
    """Fuses runs of element-wise ops in aten graph `gm` in place; returns the
    number of kernels made."""
    graph = gm.graph
    nodes = list(graph.nodes)
    runs, current = [], None
    for node in nodes:
        op = _classify(node)
        if op is None:
            current = None
            continue
        dtype = _float_dtype(op)
        v = _val(node)
        key = (tuple(v.shape), dtype, v.device)
        if dtype is None:
            current = None
            continue
        if current is None or current.key() != key:
            current = _Run(*key)
            runs.append(current)
        current.ops.append(op)
    made = 0
    for run in runs:
        made += _replace(gm, run)
    if made:
        graph.lint()
        gm.recompile()
    return made


def _replace(gm, run):
    # split until each piece fits the kernel's limits
    pieces = [run.ops]
    made = 0
    while pieces:
        ops = pieces.pop(0)
        if len(ops) < 2:
            continue
        sub = _Run(run.shape, run.dtype, run.device)
        sub.ops = ops
        result = _emit(gm, sub)
        if result is None:
            half = len(ops) // 2
            pieces[:0] = [ops[:half], ops[half:]]
            continue
        made += 1
    return made


def _emit(gm, run):
    inside = {op.node for op in run.ops}
    inputs = []
    for op in run.ops:
        for x in op.operands:
            if isinstance(x, torch.fx.Node) and x not in inside and x not in inputs:
                inputs.append(x)
    outputs = [op.node for op in run.ops if any(u not in inside for u in op.node.users)]
    # bool results can only stay inside; inputs must have the run's dtype
    if any(_val(o).dtype != run.dtype for o in outputs):
        return None
    if any(_val(x).dtype != run.dtype for x in inputs):
        return None
    if not outputs or len(inputs) > MAX_INPUTS or len(outputs) > MAX_OUTPUTS:
        return None
    words = _program(run, inputs, outputs)
    if words is None:
        return None
    graph = gm.graph
    name = f"_vk_fused_program_{len([n for n in graph.nodes if n.op == 'get_attr'])}"
    while hasattr(gm, name):
        name += "_"
    setattr(gm, name, torch.tensor(words, dtype=torch.int32, device=run.device))
    first = run.ops[0].node
    last = run.ops[-1].node
    with graph.inserting_after(last):
        prog = graph.get_attr(name)
    with graph.inserting_after(prog):
        call = graph.call_function(torch.ops.torch_vulkan.fused_elementwise.default,
                                   (inputs, prog, list(run.shape), len(outputs)))
    results = []
    after = call
    for k, o in enumerate(outputs):
        with graph.inserting_after(after):
            g = graph.call_function(_getitem, (call, k))
        g.meta["val"] = _val(o)
        results.append(g)
        after = g
    for o, g in zip(outputs, results):
        o.replace_all_uses_with(g, delete_user_cb=lambda u: u not in inside)
    for op in reversed(run.ops):
        if not op.node.users:
            graph.erase_node(op.node)
    return call


def _getitem(xs, k):
    return xs[k]


def _compiler(gm, example_inputs):
    fuse(gm)
    return gm


def vk(gm, example_inputs):
    """The ``torch.compile`` backend (also registered as ``"vk"``)."""
    from torch._dynamo.backends.common import aot_autograd

    return aot_autograd(fw_compiler=_compiler, bw_compiler=_compiler)(gm, example_inputs)

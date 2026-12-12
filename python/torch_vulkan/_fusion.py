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

import operator
import struct

import torch
import torch.fx
from torch._functorch.aot_autograd import make_boxed_func

from . import _native

__all__ = ["vk", "fuse"]

# (opcodes.txt: the codes shaders/fused.slang's ops take)
_CODES = {}


def _opcodes():
    if not _CODES:
        _CODES.update(_native.opcodes())
    return _CODES


UNARY, BINARY, COMPARE, WHERE, CONST = 0, 1, 2, 3, 4
MAX_INPUTS, MAX_OUTPUTS, MAX_OPS, REGS = 8, 4, 32, 16
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)
_ALIASES = (torch.ops.aten.detach.default, torch.ops.aten.alias.default)
_EXPAND = torch.ops.aten.expand.default
# (reductions over the innermost dims a run can end with:
# shaders/fused_reduce.slang's kinds)
_REDUCTIONS = {torch.ops.aten.sum.dim_IntList: 0, torch.ops.aten.mean.dim: 1, torch.ops.aten.amax.default: 2}
MIN_ROWS = 32  # (fewer rows than this: the reduction stays its own kernel)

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
    if len(ts) != len(shape) or not _contiguous(t):
        return None
    # (its other dims are 1s around one block of adjacent dims of the
    # kernel's sizes: a bias, a per-channel scale, a row's mean)
    dims = [d for d in range(len(shape)) if ts[d] != 1]
    if not dims or dims != list(range(dims[0], dims[-1] + 1)):
        return None
    if any(ts[d] != shape[d] for d in dims):
        return None
    inner = 1
    for size in shape[dims[-1] + 1:]:
        inner *= size
    return (2, inner, t.numel())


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
    # (an expand, as mean's backward makes, is read as the tensor it expands,
    # broadcast: docs/log/M154)
    operands = [_unexpanded(x, shape) for x in operands]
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


def _unexpanded(x, shape):
    """Operand `x`, or the tensor it expands if the kernel reads that
    broadcast to `shape`."""
    if isinstance(x, torch.fx.Node) and x.op == "call_function" and x.target is _EXPAND:
        src = x.args[0]
        if isinstance(src, torch.fx.Node) and isinstance(_val(src), torch.Tensor) and \
                tuple(_val(x).shape) == tuple(shape) and _input_mode(_val(src), shape) is not None:
            return src
    return x


def _with_expands(nodes):
    """`nodes` and the expands only they read (fused, those read what they
    expand)."""
    out = set(nodes)
    for n in nodes:
        for x in n.all_input_nodes:
            if x.op == "call_function" and x.target is _EXPAND and all(u in out for u in x.users):
                out.add(x)
    return out


def _outside(x, merged):
    """Users of `x` other than nodes in `merged` (with _with_expands)."""
    return [u for u in x.users if u not in merged]


def _erase(graph, nodes):
    """Erases `nodes` (their users outside them already moved off)."""
    for n in reversed([n for n in graph.nodes if n in nodes]):
        graph.erase_node(n)


def _erase_dead_expands(graph):
    for node in reversed(list(graph.nodes)):
        if node.op == "call_function" and node.target is _EXPAND and not node.users:
            graph.erase_node(node)


class _Run:
    """A run of fusible nodes over one shape and dtype."""

    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ops = []
        self.after = []  # (aliases of its values between its ops: moved after it)
        self.reduce = None  # (a reduction ending it: (node, kind, rows' length))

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




class _TooBig(Exception):
    pass


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _program(ops, inputs, outputs, resolve, set_by_kernel=()):
    """The program's op words (shaders/fused.slang) for `ops` reading
    `inputs` and leaving `outputs` in registers: (op words, output
    registers, constants), the constants' ops first, or None if it needs
    more registers or ops than the kernel has. Values `set_by_kernel` (a
    row's reduced value: fused_norm.slang) get registers after the inputs'."""
    codes = _opcodes()
    reg = {x: k for k, x in enumerate(list(inputs) + list(set_by_kernel))}
    # (the constants next, each in a register of its own: the kernel sets
    # them once per thread, before its elements)
    consts = {}
    words = []
    for op in ops:
        for x in op.operands:
            if not isinstance(resolve(x), torch.fx.Node):
                bits = _bits(x)
                if bits not in consts:
                    consts[bits] = len(reg) + len(consts)
                    words.append([CONST, 0, consts[bits], 0, 0, 0, bits, 0, 0])
    nregs = len(reg) + len(consts)
    if nregs > REGS:
        return None
    free = []
    inside = {op.node: i for i, op in enumerate(ops)}
    last = {}  # (last use of each value made inside, to reuse its register)
    for i, op in enumerate(ops):
        for x in op.operands:
            x = resolve(x)
            if isinstance(x, torch.fx.Node) and x in inside:
                last[x] = i
    keep = set(outputs)

    def new_reg():
        nonlocal nregs
        if free:
            return free.pop()
        if nregs >= REGS:
            raise _TooBig()
        nregs += 1
        return nregs - 1

    try:
        for i, op in enumerate(ops):
            operands = [resolve(x) for x in op.operands]
            srcs = [reg[x] if isinstance(x, torch.fx.Node) else consts[_bits(x)] for x in operands] + [0, 0, 0]
            # (registers of values last used here are free for the result)
            for x in {x for x in operands if isinstance(x, torch.fx.Node)}:
                if last.get(x) == i and x not in keep:
                    free.append(reg[x])
            dst = new_reg()
            reg[op.node] = dst
            params = [float(p) for p in op.params] + [0.0, 0.0, 0.0]
            words.append([op.kind, 0 if op.code is None else codes[op.code], dst, srcs[0], srcs[1], srcs[2],
                          _bits(params[0]), _bits(params[1]), _bits(params[2])])
    except _TooBig:
        return None
    if len(words) > MAX_OPS:
        return None
    return words, [reg[o] for o in outputs], len(consts)


def fuse(gm):
    """Fuses runs of element-wise ops in aten graph module `gm` in place
    (each into a torch_vulkan::fused_elementwise call); returns the number
    of kernels made."""
    runs, current = [], None
    for node in list(gm.graph.nodes):
        if current is not None and node.op == "call_function" and node.target in _ALIASES:
            # (a detach between the ops of a run does not end it: it moves
            # before the run, or after it if it aliases one of its values)
            x = node.args[0]
            if x in current.after or any(x is op.node for op in current.ops):
                if not any(_classify(u) is not None for u in node.users):
                    current.after.append(node)
                    continue
            else:
                current.ops[0].node.prepend(node)
                continue
        if current is not None and node.op == "call_function" and node.target is _EXPAND and \
                not any(node.args[0] is op.node for op in current.ops) and node.args[0] not in current.after:
            current.ops[0].node.prepend(node)  # (its users read what it expands, or it stays as it is)
            continue
        if current is not None and node.op == "call_function" and node.target in _REDUCTIONS:
            spec = _reduction(node, current)
            if spec is not None:
                current.reduce = spec
                current = None
                continue
        op = _classify(node)
        dtype = None if op is None else _float_dtype(op)
        if dtype is None:
            current = None
            continue
        v = _val(node)
        key = (tuple(v.shape), dtype, v.device)
        if current is None or current.key() != key:
            current = _Run(*key)
            runs.append(current)
        current.ops.append(op)
    renamed = {}  # (values of fused ops: the node that now gives each)
    made = 0
    k = 0
    while k < len(runs):
        run = runs[k]
        used = _normalisation(gm, runs, k, renamed) if run.reduce is not None else 0
        if used:
            made += 1
            for r in runs[k:k + used]:
                for node in r.after:
                    node.args[0].append(node)
            k += used
            continue
        made += _replace(gm, run, renamed)
        k += 1
    if made:
        _erase_dead_expands(gm.graph)
        gm.graph.lint()
        gm.recompile()
    return made


def _reduction(node, run):
    """(node, kind, len) if reduction `node` can end `run`: it reduces a
    value of the run over its innermost dims, in its dtype; else None."""
    x = node.args[0]
    if not any(x is op.node for op in run.ops):
        return None
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if node.kwargs.get("dtype") is not None or len(node.args) > 3:
        return None
    v, out = _val(x), _val(node)
    if not isinstance(out, torch.Tensor) or out.dtype != run.dtype or tuple(v.shape) != run.shape:
        return None
    nd = len(run.shape)
    if not dims or nd == 0:
        return None
    dims = sorted({d % nd for d in dims})
    if dims != list(range(nd - len(dims), nd)):
        return None
    length = 1
    for d in dims:
        length *= run.shape[d]
    if length == 0 or v.numel() // length < MIN_ROWS:
        return None
    return node, _REDUCTIONS[node.target], length


def _replace(gm, run, renamed):
    made = 0
    if run.reduce is not None:
        if _emit(gm, run, run.ops, renamed, run.reduce):
            made, pieces = 1, []
        else:
            pieces = [run.ops]  # (the reduction stays its own kernel)
    else:
        pieces = [run.ops]
    # (split in halves until each piece fits the kernel's limits)
    while pieces:
        ops = pieces.pop(0)
        if len(ops) < 2:
            continue
        if _emit(gm, run, ops, renamed):
            made += 1
        else:
            half = len(ops) // 2
            pieces[:0] = [ops[:half], ops[half:]]
    for node in run.after:
        node.args[0].append(node)  # (after the value it aliases, fused or not)
    return made


def _header(inputs, modes, op_words, out_words, nconst):
    pad = [0] * (MAX_INPUTS - len(inputs))
    words = [len(inputs), len(op_words), len(out_words)] + out_words + [0] * (MAX_OUTPUTS - len(out_words))
    words += [m[0] for m in modes] + pad + [m[1] for m in modes] + pad + [m[2] for m in modes] + pad + [nconst]
    assert len(words) == 32
    for w in op_words:
        words += w
    return words


def _normalisation(gm, runs, k, renamed):
    """Fuses run k (which ends in a reduction), the run over the reduced
    shape after it (ops on the reduced value and other values of the rows,
    as RMSNorm's `+ eps` and `rsqrt`; may be absent) and the run over run
    k's shape after that (which uses them, as `x * rstd * w`) into one
    torch_vulkan::fused_norm call (shaders/fused_norm.slang); returns the
    number of runs used (2 or 3), or 0."""
    run = runs[k]
    red_node, kind, length = run.reduce
    rows = tuple(_val(red_node).shape)
    if len(rows) != len(run.shape):
        return 0  # (keepdim=False: the ops after it see another shape)
    tail, rest = [], None
    for j in (k + 1, k + 2):
        if j >= len(runs) or runs[j].reduce is not None or runs[j].dtype != run.dtype or runs[j].device != run.device:
            return 0
        if runs[j].shape == run.shape:
            rest = runs[j]
            break
        if j > k + 1 or runs[j].shape != rows:
            return 0
        tail = runs[j].ops
    used = 2 + bool(tail)

    def resolve(x):
        return renamed.get(x, x) if isinstance(x, torch.fx.Node) else x

    first = list(run.ops)
    a_nodes = {op.node for op in first}
    t_nodes = {op.node for op in tail}
    u_nodes = {op.node for op in rest.ops}
    merged = _with_expands(a_nodes | t_nodes | u_nodes | {red_node})
    # (the tail reads the reduced value, its own values and rows' values from
    # outside; the second pass may read values of the first, which it then
    # computes again: mean's backward reads the products it reduced)
    again = any(isinstance(resolve(x), torch.fx.Node) and resolve(x) in a_nodes for op in rest.ops for x in op.operands)
    second = first + rest.ops if again else rest.ops
    inputs, phase = [], {}
    for ops, ph in ((first, 0), (tail, 3), (second, 1)):
        for op in ops:
            for x in op.operands:
                x = resolve(x)
                if not isinstance(x, torch.fx.Node) or x in merged:
                    if ph == 3 and x in a_nodes | u_nodes:
                        return 0
                    continue
                if ph == 3 and tuple(_val(x).shape) != rows:
                    return 0
                if x not in inputs:
                    inputs.append(x)
                phase.setdefault(x, set()).add(ph)
    if not inputs or len(inputs) > MAX_INPUTS or any(_val(x).dtype != run.dtype for x in inputs):
        return 0
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    last = rest.ops[-1].node
    outputs = []  # ((value, where): 0 first pass, 1 second, 2 a row's)
    for nodes, where in ((first, 0), ([red_node], 2), (tail, 2), (rest.ops, 1)):
        for x in nodes:
            x = getattr(x, "node", x)
            outside = _outside(x, merged)
            if outside:
                if any(order[u] < order[last] for u in outside):
                    return 0  # (a node before the fused call reads it)
                outputs.append((x, where))
    if not outputs or len(outputs) > MAX_OUTPUTS or any(_val(x).dtype != run.dtype for x, _ in outputs):
        return 0
    reduced = red_node.args[0]
    # (the program is the tail, the first pass's ops, the second's: the tail
    # runs once per row, between the passes, its values staying in their
    # registers through the second if it reads them; the second pass starts
    # at the first's ops if it computes them again)
    tail_values = [op.node for op in tail if any(u in merged and u not in t_nodes for u in op.node.users)]
    program = _program(tail + first + rest.ops, inputs, [x for x, _ in outputs] + tail_values + [reduced], resolve,
                       set_by_kernel=[red_node])
    if program is None:
        return 0
    op_words, out_regs, nconst = program
    reg = out_regs.pop()
    del out_regs[len(outputs):]
    result = len(inputs)  # (red_node's register: the first after the inputs)
    out_words = [r | (where << 8) for r, (_, where) in zip(out_regs, outputs)]
    modes = []
    for x in inputs:
        m = _input_mode(_val(x), run.shape)
        if m is None:
            return 0
        skip = (256 if 0 not in phase[x] else 0) | (512 if 1 not in phase[x] else 0) | (2048 if 3 not in phase[x] else 0)
        modes.append((m[0] | skip, m[1], m[2]))
    words = _header(inputs, modes, op_words, out_words, nconst)
    graph = gm.graph
    with graph.inserting_after(last):
        call = graph.call_function(torch.ops.torch_vulkan.fused_norm.default,
                                   (inputs, words, list(run.shape), len(outputs), run.dtype, reg, kind, result,
                                    nconst + len(tail), nconst + len(tail) + len(first),
                                    nconst + len(tail) + (0 if again else len(first)), list(rows), length))
    after = call
    for i, (o, _) in enumerate(outputs):
        with graph.inserting_after(after):
            g = graph.call_function(operator.getitem, (call, i))
        g.meta["val"] = _val(o)
        o.replace_all_uses_with(g, delete_user_cb=lambda u: u not in merged)
        renamed[o] = g
        after = g
    _erase(graph, merged)
    return used


def _emit(gm, run, ops, renamed, reduce=None):
    def resolve(x):
        return renamed.get(x, x) if isinstance(x, torch.fx.Node) else x

    inside = {op.node for op in ops}
    red_node, kind, length = reduce if reduce is not None else (None, 0, 0)
    users_inside = _with_expands(inside | ({red_node} if reduce is not None else set()))
    inputs = []
    for op in ops:
        for x in op.operands:
            x = resolve(x)
            if isinstance(x, torch.fx.Node) and x not in inside and x not in inputs:
                inputs.append(x)
    outputs = [op.node for op in ops if _outside(op.node, users_inside)]
    # (bool results stay inside; inputs and outputs have the run's dtype)
    if not inputs or not (outputs or reduce) or len(inputs) > MAX_INPUTS or len(outputs) > MAX_OUTPUTS:
        return False
    if any(_val(x).dtype != run.dtype for x in inputs + outputs):
        return False
    reduced = red_node.args[0] if reduce is not None else None
    program = _program(ops, inputs, outputs + ([reduced] if reduce is not None else []), resolve)
    if program is None:
        return False
    op_words, out_regs, nconst = program
    red_reg = out_regs.pop() if reduce is not None else 0
    # (shaders/_fused.slang's program words)
    words = _header(inputs, [_input_mode(_val(x), run.shape) for x in inputs], op_words, out_regs, nconst)
    graph = gm.graph
    if reduce is None:
        with graph.inserting_after(ops[-1].node):
            call = graph.call_function(torch.ops.torch_vulkan.fused_elementwise.default,
                                       (inputs, words, list(run.shape), len(outputs), run.dtype))
    else:
        with graph.inserting_after(red_node):
            call = graph.call_function(torch.ops.torch_vulkan.fused_reduce.default,
                                       (inputs, words, list(run.shape), len(outputs), run.dtype, red_reg, kind,
                                        list(_val(red_node).shape), length))
    after = call
    for k, o in enumerate(outputs + ([red_node] if reduce is not None else [])):
        with graph.inserting_after(after):
            g = graph.call_function(operator.getitem, (call, k))
        g.meta["val"] = _val(o)
        o.replace_all_uses_with(g, delete_user_cb=lambda u: u not in users_inside)
        renamed[o] = g
        after = g
    _erase(graph, users_inside)
    return True


def _compiler(gm, example_inputs):
    fuse(gm)
    return make_boxed_func(gm.forward)


def vk(gm, example_inputs):
    """The ``torch.compile`` backend (also registered as ``"vk"``)."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.partitioners import min_cut_rematerialization_partition

    # (inductor's partition: the backward recomputes cheap element-wise
    # values in its own fused kernels rather than the forward saving them)
    return aot_autograd(fw_compiler=_compiler, bw_compiler=_compiler,
                        partition_fn=min_cut_rematerialization_partition)(gm, example_inputs)


@torch.library.register_fake("torch_vulkan::fused_elementwise")
def _fused_elementwise_fake(inputs, program, sizes, nout, dtype):
    return [inputs[0].new_empty(sizes, dtype=dtype) for _ in range(nout)]


@torch.library.register_fake("torch_vulkan::fused_reduce")
def _fused_reduce_fake(inputs, program, sizes, nout, dtype, reg, kind, reduced_sizes, length):
    return [inputs[0].new_empty(sizes, dtype=dtype) for _ in range(nout)] + [inputs[0].new_empty(reduced_sizes,
                                                                                                 dtype=dtype)]


@torch.library.register_fake("torch_vulkan::fused_norm")
def _fused_norm_fake(inputs, program, sizes, nout, dtype, reg, kind, result, tail_end, first_end, second, row_sizes,
                     length):
    return [inputs[0].new_empty(row_sizes if program[3 + k] >> 8 == 2 else sizes, dtype=dtype) for k in range(nout)]

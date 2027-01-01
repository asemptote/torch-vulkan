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

import copy
import operator
import os
import struct

import torch
import torch.fx
from torch._functorch.aot_autograd import make_boxed_func

from . import _native

__all__ = ["vk", "fuse", "fusion_pays"]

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

# The kernel the fused ops run (csrc/fusion.cpp; docs/log/M208, M250): 0
# the device's own choice (specialised to each program by vkcore on AMD
# and Intel GPUs, interpreting it elsewhere; TORCH_VK_FUSED_SPEC), 1 the
# interpreter, 2 the
# kernel the driver specialises, 3 the one vkcore specialises (slots).
# Read when a graph is fused (tests set it).
KERNEL = 0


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


def _erase_dead_expands(graph):
    """Erases the expands no node reads any more (their readers fused)."""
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


def _program(ops, inputs, outputs, resolve):
    """The program's op words (shaders/fused.slang) for `ops` reading
    `inputs` and leaving `outputs` in registers: (op words, output
    registers, constants), the constants' ops first, or None if it needs
    more registers or ops than the kernel has."""
    codes = _opcodes()
    reg = {x: k for k, x in enumerate(inputs)}
    # (the constants next, each in a register of its own: the kernel sets
    # them once per thread, before its elements)
    consts = {}
    words = []
    for op in ops:
        for x in op.operands:
            if not isinstance(resolve(x), torch.fx.Node):
                bits = _bits(x)
                if bits not in consts:
                    consts[bits] = len(inputs) + len(consts)
                    words.append([CONST, 0, consts[bits], 0, 0, 0, bits, 0, 0])
    nregs = len(inputs) + len(consts)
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
            # (an expand of a value from before the run does not end it: it
            # moves before it, and its readers read what it expands)
            current.ops[0].node.prepend(node)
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
    rows = _row_triples(runs) if _row_fusion() else {}
    done = set()  # (runs in a row program)
    for i, run in enumerate(runs):
        if id(run) in done:
            continue
        if i in rows:
            a, s, e = rows[i]
            # (E up to its first op whose value of another dtype is read
            # outside it, as _replace would split it; the rest after)
            head = _split_escaping(e, e.ops)[0]
            if head and head[0] is e.ops[0]:
                e_head, e_rest = copy.copy(e), copy.copy(e)
                e_head.ops, e_rest.ops, e_rest.after = head, e.ops[len(head):], []
                if _replace_row(gm, a, s, e_head, renamed):
                    made += 1 + _replace(gm, e_rest, renamed)
                    done.update(id(r) for r in rows[i] if r is not None)
                    continue
        made += _replace(gm, run, renamed)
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


def _split_escaping(run, ops):
    """`ops` in pieces around the ops whose value, of another dtype than
    the run's, is read outside the run (a comparison's mask saved for the
    backward): those stay aten ops, and the pieces either side fuse."""
    nodes = {op.node for op in run.ops}
    pieces = [[]]
    for op in ops:
        if _val(op.node).dtype != run.dtype and any(u not in nodes for u in op.node.users):
            pieces.append([])
        else:
            pieces[-1].append(op)
    return [p for p in pieces if p] or [[]]


def _replace(gm, run, renamed):
    made = 0
    if run.reduce is not None:
        if _emit(gm, run, run.ops, renamed, run.reduce):
            made, pieces = 1, []
        else:
            pieces = _split_escaping(run, run.ops)  # (the reduction stays its own kernel)
    else:
        pieces = _split_escaping(run, run.ops)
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


def _emit(gm, run, ops, renamed, reduce=None):
    def resolve(x):
        return renamed.get(x, x) if isinstance(x, torch.fx.Node) else x

    inside = {op.node for op in ops}
    red_node, kind, length = reduce if reduce is not None else (None, 0, 0)
    users_inside = inside | ({red_node} if reduce is not None else set())
    inputs = []
    for op in ops:
        for x in op.operands:
            x = resolve(x)
            if isinstance(x, torch.fx.Node) and x not in inside and x not in inputs:
                inputs.append(x)
    outputs = [op.node for op in ops if any(u not in users_inside for u in op.node.users)]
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
    modes = [_input_mode(_val(x), run.shape) for x in inputs]
    pad = [0] * (MAX_INPUTS - len(inputs))
    words = [len(inputs), len(op_words), len(outputs)] + out_regs + [0] * (MAX_OUTPUTS - len(out_regs))
    words += [m[0] for m in modes] + pad + [m[1] for m in modes] + pad + [m[2] for m in modes] + pad + [nconst]
    assert len(words) == 32
    for w in op_words:
        words += w
    graph = gm.graph
    if reduce is None:
        with graph.inserting_after(ops[-1].node):
            call = graph.call_function(torch.ops.torch_vulkan.fused_elementwise.default,
                                       (inputs, words, list(run.shape), len(outputs), run.dtype, KERNEL))
    else:
        with graph.inserting_after(red_node):
            call = graph.call_function(torch.ops.torch_vulkan.fused_reduce.default,
                                       (inputs, words, list(run.shape), len(outputs), run.dtype, red_reg, kind,
                                        list(_val(red_node).shape), length, KERNEL))
    after = call
    for k, o in enumerate(outputs + ([red_node] if reduce is not None else [])):
        with graph.inserting_after(after):
            g = graph.call_function(operator.getitem, (call, k))
        g.meta["val"] = _val(o)
        o.replace_all_uses_with(g, delete_user_cb=lambda u: u not in users_inside)
        renamed[o] = g
        after = g
    if reduce is not None:
        graph.erase_node(red_node)
    for op in reversed(ops):
        graph.erase_node(op.node)
    return True




# Row programs (shaders/fused_row.slang, docs/log/M251): a run ending in a
# reduction over its rows ("A"), the run on the reduced value's shape that
# follows it, if any ("S": RMSNorm's `+ eps` and rsqrt), and the run over
# A's shape that reads them broadcast ("E": `x * r * w`), in one launch of
# one program in three phases. Each phase's ops are the separate runs' own,
# and the values the separate kernels stored are rounded where they stored
# them, so the row kernel gives their bits. TORCH_VK_FUSED_ROW (read when
# a graph is fused) turns them on or off; by default on Intel's and AMD's GPUs.

def _row_fusion():
    """TORCH_VK_FUSED_ROW: 1 on, 0 off; by default on Intel's and AMD's
    GPUs, where they were timed (the HD 530 and an AMD iGPU: faster for
    every normalisation measured, forward, and no slower forward and
    backward but one case 1% on AMD; docs/log/M251), off elsewhere until
    timed."""
    env = os.environ.get("TORCH_VK_FUSED_ROW", "")
    if env in ("0", "1"):
        return env == "1"
    return _native.vendor_id() in (0x8086, 0x1002)


def _row_triples(runs):
    """{index of A: (A, S or None, E)} for each candidate row program."""
    out = {}
    for i, a in enumerate(runs):
        if a.reduce is None or i + 1 >= len(runs):
            continue
        red_node = a.reduce[0]
        rshape = tuple(_val(red_node).shape)
        s, j = None, i + 1
        if runs[j].key() == (rshape, a.dtype, a.device) and runs[j].reduce is None:
            s, j = runs[j], j + 1
        if j < len(runs) and runs[j].key() == a.key() and runs[j].reduce is None:
            out[i] = (a, s, runs[j])
    return out


def _closure(ops, wanted, resolve):
    """The ops of `ops` (in order) that values `wanted` need."""
    by_node = {op.node: op for op in ops}
    need, stack = set(), [x for x in wanted if x in by_node]
    while stack:
        x = stack.pop()
        if x in need:
            continue
        need.add(x)
        for y in by_node[x].operands:
            y = resolve(y)
            if isinstance(y, torch.fx.Node) and y in by_node:
                stack.append(y)
    return [op for op in ops if op.node in need]


ROUND = 5  # (fused_row's epilogue: a value rounded to the dtype, shaders/_fused.slang)
_CHEAP = {"BINARY_ADD", "BINARY_SUB", "BINARY_MUL", "BINARY_DIV", "BINARY_MAXIMUM", "BINARY_MINIMUM", "UNARY_NEG",
          "UNARY_ABS", "UNARY_RELU", "UNARY_CLAMP", "UNARY_HARDTANH"}  # (ops an epilogue recomputes, not reads back)


class _Rounded:
    """The epilogue's copy of a prologue value, rounded to the dtype as the
    separate kernels' store of it rounded it."""

    def __init__(self, node):
        self.node = node


def _is_value(x):
    return not isinstance(x, (bool, int, float))


def _row_program(phases, inputs, red_node, reduced, outputs, carried, reload=()):
    """The op words (shaders/fused_row.slang) of `phases`, (prologue,
    scalar, epilogue) lists of (key, kind, code, operands, params), reading
    `inputs`: (words, output registers, constants, register reduced,
    register of the reduced value, registers the epilogue reads from the
    scalar phase), or None if they need more registers or ops than the
    kernel has. `carried`: the scalar phase's values (and the reduced
    value) the epilogue reads, whose registers it may not take; `reload`:
    the prologue's outputs the epilogue reads back, into the registers the
    prologue stored them from."""
    codes = _opcodes()
    reg = {x: k for k, x in enumerate(inputs)}
    consts, words = {}, []
    for ops in phases:
        for op in ops:
            for x in op[3]:
                if not _is_value(x):
                    bits = _bits(x)
                    if bits not in consts:
                        consts[bits] = len(inputs) + len(consts)
                        words.append([CONST, 0, consts[bits], 0, 0, 0, bits, 0, 0])
    base = len(inputs) + len(consts)
    if base > REGS:
        return None
    taken = set()  # (registers held from the scalar phase through the epilogue)
    keep = set(outputs) | {reduced} | set(carried)
    out_regs = {}

    reserved = set()  # (the registers read back into, from the scalar phase on)

    def phase(ops, first=None, fixed=()):
        free = [r for r in range(REGS - 1, base - 1, -1) if r not in taken and r not in reserved]
        for x in fixed:
            reg[x] = out_regs[x]
        inside = {op[0] for op in ops} | ({first} if first is not None else set()) | set(fixed)
        last = {}
        for i, op in enumerate(ops):
            for x in op[3]:
                if _is_value(x) and x in inside:
                    last[x] = i
        if first is not None:
            if not free:
                raise _TooBig()
            reg[first] = free.pop()
        for i, (key, kind, code, operands, params) in enumerate(ops):
            srcs = [reg[x] if _is_value(x) else consts[_bits(x)] for x in operands] + [0, 0, 0]
            for x in {x for x in operands if _is_value(x)}:
                if x in inside and last.get(x) == i and x not in keep:
                    free.append(reg[x])
            if not free:
                raise _TooBig()
            dst = free.pop()
            reg[key] = dst
            params = [float(q) for q in params] + [0.0, 0.0, 0.0]
            words.append([kind, 0 if code is None else codes[code], dst, srcs[0], srcs[1], srcs[2],
                          _bits(params[0]), _bits(params[1]), _bits(params[2])])
        for o in outputs:
            if o in inside and o not in out_regs:  # (the epilogue's copy of a prologue output is not it)
                out_regs[o] = reg[o]

    p_ops, s_ops, e_ops = phases
    try:
        phase(p_ops)
        red_reg = reg[reduced]
        reserved.update(out_regs[x] for x in reload)
        phase(s_ops, first=red_node)
        held = [reg[x] for x in carried]
        taken.update(held)
        red_dst = reg[red_node]
        phase(e_ops, fixed=reload)
    except _TooBig:
        return None
    if len(words) > MAX_OPS:
        return None
    return words, [out_regs[o] for o in outputs], len(consts), red_reg, red_dst, held


def _replace_row(gm, a, s, e, renamed):
    """A, S and E as one fused_row call, if they fit; True if replaced."""
    def resolve(x):
        return renamed.get(x, x) if isinstance(x, torch.fx.Node) else x

    def plain(op, operands=None):
        return (op.node, op.kind, op.code, [resolve(x) for x in (op.operands if operands is None else operands)],
                op.params)

    if a.dtype != torch.float32 and not _native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[a.dtype]:
        return False  # (no 16-bit storage: its kernels run on float32 copies, unrounded between them)
    red_node, kind, length = a.reduce
    reduced = resolve(red_node.args[0])
    s_ops = s.ops if s is not None else []
    a_nodes = {op.node for op in a.ops}
    s_nodes = {op.node for op in s_ops}
    e_nodes = {op.node for op in e.ops}
    scalars = {red_node} | s_nodes
    rows = _val(red_node).numel()
    users_inside = a_nodes | scalars | e_nodes

    def inside(u):  # (a reader of the row's, or an expand only they read)
        return u in users_inside or (u.target is _EXPAND and all(v in users_inside for v in u.users))

    def read_outside(x):
        return [u for u in x.users if not inside(u)]
    e_reads = {resolve(x) for op in e.ops for x in op.operands}
    carried = [x for x in [red_node] + [op.node for op in s_ops] if x in e_reads]
    from_a = [op.node for op in a.ops if op.node in e_reads]
    if not carried and not from_a:
        return False  # (nothing of the row's in the epilogue: nothing gained)
    # the prologue: what the reduction and the outputs read; the epilogue
    # recomputes the prologue values it reads, rounded as their store was
    p_out = [op.node for op in a.ops if read_outside(op.node)]
    # (an output of the prologue's the epilogue reads back from memory, where
    # the same thread stored it: rounded, and no work again; a value only
    # the epilogue reads it recomputes if that takes cheap ops only, and
    # otherwise reads back from a scratch output, as the separate kernels
    # would: an exp an element costs more than its store and load)
    recompute, scratch = [], []
    for x in from_a:
        if x not in p_out:
            cheap = all(op.kind in (COMPARE, WHERE, CONST) or op.code in _CHEAP for op in _closure(a.ops, [x], resolve))
            (recompute if cheap else scratch).append(x)
    reload = [x for x in from_a if x not in recompute]
    p_ops = [plain(op) for op in _closure(a.ops, [reduced] + p_out + scratch, resolve)]
    rounded = {x: _Rounded(x) for x in recompute}
    e_ops = [plain(op) for op in _closure(a.ops, recompute, resolve)]
    e_ops += [(rounded[x], ROUND, None, [x], ()) for x in recompute]
    e_ops += [plain(op, [rounded.get(resolve(x), x) for x in op.operands]) for op in e.ops]
    s_list = [plain(op) for op in s_ops]
    s_out = [x for x in [red_node] + [op.node for op in s_ops] if read_outside(x)]
    e_out = [op.node for op in e.ops if read_outside(op.node)]
    outputs = e_out + p_out + scratch + s_out
    where = [0] * len(e_out) + [1] * len(p_out + scratch) + [2] * len(s_out)
    if not outputs or len(outputs) > MAX_OUTPUTS:
        return False
    inputs, used = [], {0: set(), 1: set(), 2: set()}
    insides = {0: a_nodes, 1: scalars, 2: a_nodes | e_nodes | scalars | set(rounded.values())}
    for ph, ops in ((0, p_ops), (1, s_list), (2, e_ops)):
        for op in ops:
            for x in op[3]:
                if not _is_value(x) or x in insides[ph]:
                    continue
                if x in users_inside:
                    return False  # (a value of the row read where it is not made)
                if x not in inputs:
                    inputs.append(x)
                used[ph].add(inputs.index(x))
    if not inputs or len(inputs) > MAX_INPUTS:
        return False
    if any(_val(x).dtype != a.dtype for x in inputs + outputs):
        return False
    modes = [_input_mode(_val(x), a.shape) for x in inputs]
    if any(m is None for m in modes):
        return False
    for k in used[1]:
        # (one element per row, broadcast along it, or one in all)
        if not (modes[k][0] == 1 or (modes[k][0] == 2 and modes[k][1] == length and modes[k][2] == rows)):
            return False
    program = _row_program((p_ops, s_list, e_ops), inputs, red_node, reduced, outputs, carried, reload)
    if program is None:
        return False
    op_words, out_regs, nconst, red_reg, red_dst, held = program
    pad = [0] * (MAX_INPUTS - len(inputs))
    words = [len(inputs), len(op_words), len(outputs)] + out_regs + [0] * (MAX_OUTPUTS - len(out_regs))
    words += [m[0] for m in modes] + pad + [m[1] for m in modes] + pad + [m[2] for m in modes] + pad + [nconst]
    for w in op_words:
        words += w
    p_end = nconst + len(p_ops)
    s_end = p_end + len(s_list)
    mask = [sum(1 << k for k in used[ph]) for ph in (0, 1, 2)]
    round_mask = sum(1 << r for r in set(held)) + sum(1 << (REGS + outputs.index(x)) for x in reload)
    row = [red_reg, kind, red_dst, p_end, s_end, mask[0], mask[1], mask[2], round_mask, length]
    # (after the epilogue's last op: every input is made before it, and
    # every reader of an output after it)
    graph = gm.graph
    order = {n: i for i, n in enumerate(graph.nodes)}
    last = e.ops[-1].node
    for o in outputs:
        if any(order[u] <= order[last] for u in read_outside(o)):
            return False
    with graph.inserting_after(last):
        call = graph.call_function(torch.ops.torch_vulkan.fused_row.default,
                                   (inputs, words, list(a.shape), len(outputs), a.dtype, row, where,
                                    list(_val(red_node).shape)))
    after = call
    for k, o in enumerate(outputs):
        if o in scratch:
            continue  # (the row program's own)
        with graph.inserting_after(after):
            g = graph.call_function(operator.getitem, (call, k))
        g.meta["val"] = _val(o)
        o.replace_all_uses_with(g, delete_user_cb=lambda u: not inside(u))
        renamed[o] = g
        after = g
    def erase(node):  # (and the expands of it only the row read)
        for u in list(node.users):
            if u.target is _EXPAND and not u.users:
                graph.erase_node(u)
        graph.erase_node(node)

    for op in reversed(e.ops):
        erase(op.node)
    for op in reversed(s_ops):
        erase(op.node)
    erase(red_node)
    for op in reversed(a.ops):
        erase(op.node)
    for run in (a, s, e):
        if run is not None:
            for node in run.after:
                node.args[0].append(node)
    return True


def _compiler(gm, example_inputs):
    fuse(gm)
    return make_boxed_func(gm.forward)


# PCI vendor IDs of GPUs where fused kernels are slower than the ops they
# replace, so backend "vk" runs the graph's ops as they are: none now.
# Intel's were (docs/log/M198: the HD 530 ran GPT-2's GELU three to five
# times slower with the interpreter) until the kernels vkcore specialises
# to each program (M250), two to three and a half times faster than eager.
_EAGER_VENDORS = set()


def fusion_pays(example_inputs=()):
    """Whether backend "vk" fuses on the device of the graph whose inputs are
    `example_inputs` (the first "vk" tensor's device, else the current one):
    unless its vendor is in _EAGER_VENDORS (none now). ``TORCH_VK_FUSION=1``
    fuses on every device, ``TORCH_VK_FUSION=0`` on none."""
    env = os.environ.get("TORCH_VK_FUSION", "")
    if env in ("0", "1"):
        return env == "1"
    index = None
    for t in example_inputs:
        if isinstance(t, torch.Tensor) and t.device.type == "vk":
            index = t.device.index
            break
    current = _native.current_device()
    if index is None or index == current:
        return _native.vendor_id() not in _EAGER_VENDORS
    _native.set_device(index)
    try:
        return _native.vendor_id() not in _EAGER_VENDORS
    finally:
        _native.set_device(current)


def vk(gm, example_inputs):
    """The ``torch.compile`` backend (also registered as ``"vk"``). Where
    fused kernels do not pay (fusion_pays()), the graph's ops run as they
    would eagerly, as with ``backend="eager"``."""
    if not fusion_pays(example_inputs):
        return gm.forward
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.partitioners import min_cut_rematerialization_partition

    # (inductor's partition: the backward recomputes cheap element-wise
    # values in its own fused kernels rather than the forward saving them)
    return aot_autograd(fw_compiler=_compiler, bw_compiler=_compiler,
                        partition_fn=min_cut_rematerialization_partition)(gm, example_inputs)


@torch.library.register_fake("torch_vulkan::fused_elementwise")
def _fused_elementwise_fake(inputs, program, sizes, nout, dtype, kernel=0):
    return [inputs[0].new_empty(sizes, dtype=dtype) for _ in range(nout)]


@torch.library.register_fake("torch_vulkan::fused_reduce")
def _fused_reduce_fake(inputs, program, sizes, nout, dtype, reg, kind, reduced_sizes, length, kernel=0):
    return [inputs[0].new_empty(sizes, dtype=dtype) for _ in range(nout)] + [inputs[0].new_empty(reduced_sizes,
                                                                                                 dtype=dtype)]


@torch.library.register_fake("torch_vulkan::fused_row")
def _fused_row_fake(inputs, program, sizes, nout, dtype, row, where, row_sizes):
    return [inputs[0].new_empty(row_sizes if w == 2 else sizes, dtype=dtype) for w in where]

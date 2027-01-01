"""torch.compile backend "vk": element-wise ops fused into one kernel
(python/torch_vulkan/_fusion.py, shaders/fused.slang; docs/log/M151), with
a reduction of their last value over the innermost dims when one follows
(shaders/fused_reduce.slang; docs/log/M152)."""

import math
import pathlib

import pytest
import torch
import torch.nn.functional as F

import torch_vulkan
from torch_vulkan import _fusion

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fusing(monkeypatch):
    """Fusion on every device, Intel's too (where backend "vk" would run the
    ops eagerly by default: docs/log/M198)."""
    monkeypatch.setenv("TORCH_VK_FUSION", "1")
    # (the separate kernels, as these tests count them; the row programs'
    # own tests turn them on: on Intel's and AMD's GPUs they are the default)
    monkeypatch.setenv("TORCH_VK_FUSED_ROW", "0")


@pytest.fixture
def made(monkeypatch):
    """The kernels each compiled graph got, in order."""
    counts = []
    fuse = _fusion.fuse

    def counting(gm):
        n = fuse(gm)
        counts.append(n)
        return n

    monkeypatch.setattr(_fusion, "fuse", counting)
    torch._dynamo.reset()
    yield counts
    torch._dynamo.reset()


@pytest.fixture
def reductions(monkeypatch):
    """The fused reductions each compiled graph got, in order."""
    counts = []
    fuse = _fusion.fuse

    def counting(gm):
        n = fuse(gm)
        counts.append(sum(node.target is torch.ops.torch_vulkan.fused_reduce.default for node in gm.graph.nodes))
        return n

    monkeypatch.setattr(_fusion, "fuse", counting)
    torch._dynamo.reset()
    yield counts
    torch._dynamo.reset()


def new_gelu(x):  # (GPT-2's, as Hugging Face writes it: seven element-wise ops)
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


@pytest.mark.parametrize("vendor, env, fused", [(0x1002, "", True), (0x10DE, "", True), (0x8086, "", True),
                                                (0x5143, "", False), (0x5143, "1", True), (0x1002, "0", False)])
def test_eager_where_fusion_does_not_pay(made, monkeypatch, vendor, env, fused):
    monkeypatch.setenv("TORCH_VK_FUSION", env)
    monkeypatch.setattr(_fusion._native, "vendor_id", lambda: vendor)
    # (no vendor runs eagerly now, Intel's included since M250: a stand-in)
    monkeypatch.setattr(_fusion, "_EAGER_VENDORS", {0x5143})
    x = torch.randn(4, 96, device="vk")
    assert _fusion.fusion_pays([x]) == fused
    y = torch.compile(new_gelu, backend="vk")(x)
    assert made == ([1] if fused else [])  # (eagerly: fuse() never runs)
    torch.testing.assert_close(y, new_gelu(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gelu_forward_and_backward(made, dtype):
    if dtype != torch.float32 and not torch_vulkan._native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[dtype]:
        pytest.skip("no 16-bit storage on this device")
    torch.manual_seed(0)
    x = torch.randn(4, 33, 96, device="vk", dtype=dtype)
    g = torch.randn_like(x)
    f = torch.compile(new_gelu, backend="vk")
    xc = x.clone().requires_grad_(True)
    y = f(xc)
    y.backward(g)
    assert made == [1, 1]  # (one kernel forward, one backward)
    # (16-bit runs keep float32 between their ops, rounding once: so against
    # the float32 computation, rounded, rather than eager 16-bit ops)
    x32 = x.float().requires_grad_(True)
    y32 = new_gelu(x32)
    y32.backward(g.float())
    tol = {} if dtype == torch.float32 else {"atol": 1e-2, "rtol": 1e-2}
    torch.testing.assert_close(y.float(), y32.detach().to(dtype).float(), **tol)
    # (the backward also reads values the forward saved in 16 bits)
    tol = {} if dtype == torch.float32 else {"atol": 4e-2, "rtol": 2e-2}
    torch.testing.assert_close(xc.grad.float(), x32.grad.to(dtype).float(), **tol)
    with torch.no_grad():
        torch.testing.assert_close(f(x).float(), y.detach().float())  # (inference: one more kernel)
    assert made[2:] == [1]


def test_float32_close_to_eager(made):
    # (each op is its own kernel's formula; a driver may still contract a
    # multiply and an add of two ops into one FMA, so not always the same bits)
    x = torch.randn(1000, device="vk") * 4
    torch.testing.assert_close(torch.compile(new_gelu, backend="vk")(x), new_gelu(x), atol=1e-6, rtol=2e-6)


def test_bias_activation_residual(made):
    # (a bias along the last dim, a per-channel scale, a residual: vectors and scalars broadcast)
    def f(x, bias, scale, res, t):
        return F.silu(x + bias) * scale + res * t

    x = torch.randn(2, 8, 5, 7, device="vk")
    bias = torch.randn(7, device="vk")
    scale = torch.randn(1, 8, 1, 1, device="vk")
    res = torch.randn(2, 8, 5, 7, device="vk")
    t = torch.tensor(0.5, device="vk")
    torch.testing.assert_close(torch.compile(f, backend="vk")(x, bias, scale, res, t), f(x, bias, scale, res, t))
    assert made == [1]


def test_compare_and_where(made):
    def f(x):
        y = torch.where(x > 0, x, 0.1 * x)
        return y * (x < 1.5) + torch.clamp(x, -0.5, 0.5)

    x = torch.randn(300, device="vk")
    x[::7] = float("nan")
    torch.testing.assert_close(torch.compile(f, backend="vk")(x), f(x), equal_nan=True)
    assert made == [1]


def test_long_chain_is_split(made):
    def f(x):
        for _ in range(40):
            x = torch.tanh(x) * 1.01 + 0.01
        return x

    x = torch.randn(64, device="vk")
    torch.testing.assert_close(torch.compile(f, backend="vk")(x), f(x))
    assert made and made[0] >= 3  # (120 ops: at most 32 per kernel)


def test_unfusible_inputs_still_run(made):
    # (a transposed input, integer tensors, a matmul between element-wise runs)
    def f(x, w, i):
        y = torch.relu(x.t() * 2.0 + 1.0)
        z = (y @ w).sigmoid() * 3.0 - 1.0
        return z, i * 2 + 1

    x = torch.randn(6, 5, device="vk")
    w = torch.randn(6, 4, device="vk")
    i = torch.arange(10, device="vk")
    got = torch.compile(f, backend="vk")(x, w, i)
    want = f(x, w, i)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


def test_mlp_training_step(made):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(approximate="tanh"), torch.nn.Linear(32, 4))
    ref = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(approximate="tanh"), torch.nn.Linear(32, 4))
    ref.load_state_dict(model.state_dict())
    model, ref = model.to("vk"), ref.to("vk")
    compiled = torch.compile(model, backend="vk")
    x = torch.randn(8, 16, device="vk")
    compiled(x).square().sum().backward()
    ref(x).square().sum().backward()
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad)


def test_op_directly():
    # out0 = tanh(in0) * in1[c] (a vector along the last dim), out1 = in0 + 2
    codes = torch_vulkan._native.opcodes()
    bits2 = 0x40000000  # (2.0)
    x = torch.randn(3, 4, device="vk")
    v = torch.randn(4, device="vk")
    head = [2, 4, 2, 2, 4, 0, 0] + [0, 2] + [0] * 6 + [1, 1] + [0] * 6 + [1, 4] + [0] * 6 + [0]
    ops = [
        [0, codes["UNARY_TANH"], 2, 0, 0, 0, 0, 0, 0],
        [1, codes["BINARY_MUL"], 2, 2, 1, 0, 0, 0, 0],
        [4, 0, 3, 0, 0, 0, bits2, 0, 0],
        [1, codes["BINARY_ADD"], 4, 0, 3, 0, 0, 0, 0],
    ]
    program = head + [w for op in ops for w in op]
    out0, out1 = torch.ops.torch_vulkan.fused_elementwise([x, v], program, [3, 4], 2, torch.float32)
    torch.testing.assert_close(out0, torch.tanh(x) * v)
    torch.testing.assert_close(out1, x + 2)


def test_opcodes():
    codes = torch_vulkan._native.opcodes()
    assert codes["UNARY_NEG"] == 0 and "BINARY_GELU_TANH_BACKWARD" in codes and "COMPARE_GT" in codes


def test_kernel_takes_every_op_the_pass_makes():
    # (shaders/_fused.slang compiles in only the ops the pass's table names)
    import re

    source = (ROOT / "crates/vkcore/shaders/_fused.slang").read_text(encoding="utf-8")
    cases = set(re.findall(r"(?:case |_CASE\(|X\()((?:UNARY|BINARY|COMPARE)_\w+)[:)]", source))
    made = set()
    x = torch.fx.Node.__new__(torch.fx.Node)  # (a stand-in operand)
    for op, spec in _fusion._OPS.items():
        for args, kw in [((x, x, x, x), {}), ((x, x, 1.0, 1.0), {}), ((x, x, "tanh"), {}), ((x, 3), {}), ((x, 2.5), {})]:
            try:
                r = spec(args, kw)
            except Exception:
                continue
            if r is not None and r[1] is not None:
                made.add(r[1])
    assert made and made <= cases, made - cases


def _kernel_cases(prefix):
    import re

    source = (ROOT / "crates/vkcore/shaders/_fused.slang").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"(?:case |_CASE\(|X\()(" + prefix + r"_\w+)[:)]", source)))


@pytest.mark.parametrize("name", _kernel_cases("UNARY") + _kernel_cases("BINARY"))
def test_each_op_alone(name):
    # Each pipeline keeps only its program's ops (docs/log/M199): an op the
    # host left out of the set would return its first operand unchanged.
    codes = torch_vulkan._native.opcodes()
    torch.manual_seed(0)
    x = torch.randn(256, device="vk") * 4
    y = torch.randn(256, device="vk") * 4
    kind = 0 if name.startswith("UNARY") else 1
    head = [2, 1, 1, 2, 0, 0, 0] + [0] * 8 + [1] * 8 + [1] * 8 + [0]
    bits_half = 0x3F000000  # (0.5: alpha, beta for the ops that take them)
    program = head + [kind, codes[name], 2, 0, 1, 0, bits_half, 0x3F800000, 0]
    (out,) = torch.ops.torch_vulkan.fused_elementwise([x, y], program, [256], 1, torch.float32)
    same = (out == x) | (out.isnan() & x.isnan())
    assert not bool(same.all()), f"{name} returned its operand: left out of the pipeline's ops"


def test_on_the_second_device():
    # (one program run on vk:0 and vk:1: uploaded to each, docs/log/M150)
    from test_devices import run_two

    run_two("""
        import math, torch, torch_vulkan

        def new_gelu(x):
            return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

        f = torch.compile(new_gelu, backend="vk")
        a = torch.randn(64, 48)
        for dev in ["vk:1", "vk:0", "vk:1"]:
            x = a.to(dev).requires_grad_(True)
            y = f(x)
            assert y.device == torch.device(dev)
            y.sum().backward()
            torch.testing.assert_close(y.detach().cpu(), new_gelu(a))
            xe = a.clone().requires_grad_(True)
            new_gelu(xe).sum().backward()
            torch.testing.assert_close(x.grad.cpu(), xe.grad)
        print("ok")
    """)


def rms_norm(x, w, eps=1e-6):  # (LLaMA's, as Hugging Face writes it)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rms_norm_forward_and_backward(reductions, dtype):
    if dtype != torch.float32 and not torch_vulkan._native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[dtype]:
        pytest.skip("no 16-bit storage on this device")
    torch.manual_seed(0)
    x = torch.randn(4, 40, 96, device="vk", dtype=dtype)
    w = torch.randn(96, device="vk", dtype=dtype)
    g = torch.randn_like(x)
    xc, wc = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    y = torch.compile(rms_norm, backend="vk")(xc, wc)
    y.backward(g)
    assert reductions[0] == 1 and reductions[1] >= 1  # (the mean of squares; the backward's row sums)
    x32, w32 = x.float().requires_grad_(True), w.float().requires_grad_(True)
    y32 = rms_norm(x32, w32)
    y32.backward(g.float())
    tol = {} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    torch.testing.assert_close(y.float(), y32.detach().to(dtype).float(), **tol)
    tol = {} if dtype == torch.float32 else {"atol": 6e-2, "rtol": 3e-2}
    torch.testing.assert_close(xc.grad.float(), x32.grad.to(dtype).float(), **tol)
    tol = {"atol": 1e-4, "rtol": 1e-4} if dtype == torch.float32 else {"atol": 0.5, "rtol": 3e-2}
    torch.testing.assert_close(wc.grad.float(), w32.grad.to(dtype).float(), **tol)


@pytest.mark.parametrize("keepdim", [False, True])
def test_row_sum_mean_amax(reductions, keepdim):
    def f(x, y):
        z = torch.tanh(x) * y + 1.0
        return (z.sum(-1, keepdim=keepdim), (x * y).mean((-2, -1), keepdim=keepdim),
                torch.amax(z * 2.0, -1, keepdim=keepdim), z)

    x = torch.randn(48, 7, 130, device="vk")
    y = torch.randn(48, 7, 130, device="vk")
    x[3, 2, 5] = float("nan")  # (propagates through the sum, the mean and the maximum)
    got = torch.compile(f, backend="vk")(x, y)
    for a, b in zip(got, f(x, y)):
        torch.testing.assert_close(a, b, equal_nan=True, atol=1e-5, rtol=1e-5)
    assert reductions == [3]


def test_reductions_that_stay_their_own_kernel(reductions):
    # (over a dim that is not innermost, or too few rows to fill the GPU)
    def f(x):
        z = x * 2.0 + 1.0
        return z.sum(0), torch.exp(x).mean(-1), z

    x = torch.randn(8, 300, device="vk")
    got = torch.compile(f, backend="vk")(x)
    for a, b in zip(got, f(x)):
        torch.testing.assert_close(a, b)
    assert reductions == [0]


def test_reduce_op_directly():
    # (x * v).sum(-1) over rows of 5, with x * v also stored
    codes = torch_vulkan._native.opcodes()
    x = torch.randn(40, 5, device="vk")
    v = torch.randn(5, device="vk")
    head = [2, 1, 1, 2, 0, 0, 0] + [0, 2] + [0] * 6 + [1, 1] + [0] * 6 + [1, 5] + [0] * 6 + [0]
    program = head + [1, codes["BINARY_MUL"], 2, 0, 1, 0, 0, 0, 0]
    prod, total = torch.ops.torch_vulkan.fused_reduce([x, v], program, [40, 5], 1, torch.float32, 2, 0, [40], 5)
    torch.testing.assert_close(prod, x * v)
    torch.testing.assert_close(total, (x * v).sum(-1))


def test_mean_backward_reads_the_rows(made):
    # (mean's backward expands the gradient's rows and divides: the expand is
    # read as the rows, broadcast, and the division joins the run after it:
    # docs/log/M154)
    def f(x):
        return torch.tanh(x).mean(-1, keepdim=True)

    x = torch.randn(64, 300, device="vk")
    g = torch.randn(64, 1, device="vk")
    xc, xe = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    torch.compile(f, backend="vk")(xc).backward(g)
    f(xe).backward(g)
    torch.testing.assert_close(xc.grad, xe.grad)
    assert made == [1, 1]


# The kernels specialised to each program, by the driver (kernel 2: docs/log/
# M208, the default on AMD GPUs only) and by vkcore's specialise.rs (kernel
# 3, PROG=slots: M250), are forced on here, on every device (CI's lavapipe
# too): the same programs through every kernel give the same bits. (Kernel
# 2 on a subset of the ops: each program is a pipeline of its own, compiled
# at its first launch, slowly on some drivers.)


def _same_bits(a, b):
    return bool(((a == b) | (a.isnan() & b.isnan())).all())


@pytest.fixture
def kernel(monkeypatch):
    def use(k):
        monkeypatch.setattr(_fusion, "KERNEL", k)
        torch._dynamo.reset()

    yield use
    torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("f", ["gelu", "rms_norm"])
def test_specialised_kernel_gives_the_interpreters_bits(kernel, f, dtype):
    if dtype != torch.float32 and not torch_vulkan._native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[dtype]:
        pytest.skip("no 16-bit storage on this device")
    torch.manual_seed(0)
    x = torch.randn(4, 40, 96, device="vk", dtype=dtype) * 2
    w = torch.randn(96, device="vk", dtype=dtype)
    g = torch.randn_like(x)
    fn = (lambda x, w: new_gelu(x) * w) if f == "gelu" else rms_norm
    results = []
    for k in (1, 2, 3):
        kernel(k)
        xc, wc = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y = torch.compile(fn, backend="vk")(xc, wc)
        y.backward(g)
        results.append((y.detach(), xc.grad, wc.grad))
    for other in results[1:]:
        for a, b in zip(results[0], other):
            assert _same_bits(a, b)


_SPEC_OPS = ["UNARY_TANH", "UNARY_ERF", "UNARY_EXP", "UNARY_LOG", "UNARY_RSQRT", "UNARY_SIGMOID", "BINARY_POW",
             "BINARY_DIV", "BINARY_GELU_TANH_BACKWARD", "COMPARE_GT"]


# Every op fusion takes (_fused.slang's FUSED_UNARY, FUSED_BINARY and
# FUSED_COMPARE)
_FUSED_OPS = _kernel_cases("UNARY") + _kernel_cases("BINARY") + _kernel_cases("COMPARE")


@pytest.mark.parametrize("name", _FUSED_OPS)
def test_specialised_ops_give_the_interpreters_bits(name):
    codes = torch_vulkan._native.opcodes()
    torch.manual_seed(0)
    x = torch.randn(1000, device="vk") * 4
    y = torch.randn(1000, device="vk") * 4
    kind = {"UNARY": 0, "BINARY": 1, "COMPARE": 2}[name.split("_")[0]]
    # (r2 = op(r0, r1); r3 = r2 * r0 + r1: a multiply and an add of two ops)
    head = [2, 3, 1, 4, 0, 0, 0] + [0] * 8 + [1] * 8 + [1] * 8 + [0]
    program = head + [kind, codes[name], 2, 0, 1, 0, 0x3F000000, 0x3F800000, 0]
    program += [1, codes["BINARY_MUL"], 3, 2, 0, 0, 0, 0, 0] + [1, codes["BINARY_ADD"], 4, 3, 1, 0, 0, 0, 0]
    x[:5] = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -1.0])
    kernels = (1, 2, 3) if name in _SPEC_OPS else (1, 3)
    outs = [torch.ops.torch_vulkan.fused_elementwise([x, y], program, [1000], 1, torch.float32, k)[0] for k in kernels]
    assert all(_same_bits(outs[0], o) for o in outs[1:])


def test_specialised_reduce_gives_the_interpreters_bits():
    codes = torch_vulkan._native.opcodes()
    x = torch.randn(40, 77, device="vk")
    v = torch.randn(77, device="vk")
    head = [2, 1, 1, 2, 0, 0, 0] + [0, 2] + [0] * 6 + [1, 1] + [0] * 6 + [1, 77] + [0] * 6 + [0]
    program = head + [1, codes["BINARY_MUL"], 2, 0, 1, 0, 0, 0, 0]
    for kind in (0, 1, 2):
        a, *others = (torch.ops.torch_vulkan.fused_reduce([x, v], program, [40, 77], 1, torch.float32, 2, kind, [40],
                                                          77, k) for k in (1, 2, 3))
        for b in others:
            assert _same_bits(a[0], b[0]) and _same_bits(a[1], b[1])


# Row programs (shaders/fused_row.slang; docs/log/M251): a reduction over
# rows and the element-wise ops on both sides of it in one launch
# (TORCH_VK_FUSED_ROW; by default on Intel's and AMD's GPUs). The row program is a slots kernel (kernel 3), so
# both sides run kernel 3: the same bits with and without it, forward and
# backward, signed zeros and NaN included.

@pytest.fixture
def row_programs(monkeypatch):
    """The row programs each compiled graph got, in order."""
    counts = []
    fuse = _fusion.fuse

    def counting(gm):
        n = fuse(gm)
        counts.append(sum(node.target is torch.ops.torch_vulkan.fused_row.default for node in gm.graph.nodes))
        return n

    monkeypatch.setattr(_fusion, "fuse", counting)
    monkeypatch.setattr(_fusion, "KERNEL", 3)
    torch._dynamo.reset()
    yield counts
    torch._dynamo.reset()


def layer_norm(x, w, b, eps=1e-5):  # (as written out, not F.layer_norm)
    mean = x.mean(-1, keepdim=True)
    d = x - mean
    var = (d * d).mean(-1, keepdim=True)
    return d * torch.rsqrt(var + eps) * w + b


def softmax(x, w):  # (as written out, not F.softmax)
    e = torch.exp(x - torch.amax(x, -1, keepdim=True))
    return e / e.sum(-1, keepdim=True) * w


def _with_and_without(monkeypatch, f, args, g):
    """f's result and its inputs' gradients, compiled without row programs
    and with them."""
    out = []
    for on in ("0", "1"):
        monkeypatch.setenv("TORCH_VK_FUSED_ROW", on)
        torch._dynamo.reset()
        xs = [a.clone().requires_grad_(True) for a in args]
        y = torch.compile(f, backend="vk")(*xs)
        y.backward(g)
        out.append([y.detach()] + [x.grad for x in xs])
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [48, 128, 1000])  # (rows shorter than a workgroup, a multiple of it, ragged)
@pytest.mark.parametrize("which", ["rms_norm", "layer_norm", "softmax"])
def test_row_programs_give_the_separate_kernels_bits(row_programs, monkeypatch, dtype, length, which):
    if dtype != torch.float32 and not torch_vulkan._native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[dtype]:
        pytest.skip("no 16-bit storage on this device")
    torch.manual_seed(0)
    x = torch.randn(64, length, device="vk", dtype=dtype)
    x[5, 3] = -0.0
    w = torch.randn(length, device="vk", dtype=dtype)
    b = torch.randn(length, device="vk", dtype=dtype)
    f, args = {"rms_norm": (rms_norm, [x, w]), "layer_norm": (layer_norm, [x, w, b]),
               "softmax": (softmax, [x, w])}[which]
    g = torch.randn_like(x)
    without, with_rows = _with_and_without(monkeypatch, f, args, g)
    for a, c in zip(without, with_rows):
        assert torch.equal(a, c) and torch.equal(a.signbit(), c.signbit())
    # (none without; with them, one in the forward at least)
    assert row_programs[:2] == [0, 0] and row_programs[2] >= 1, row_programs


def test_row_program_nan_and_amax(row_programs, monkeypatch):
    # (a NaN in a row: through the maximum, the sum and the epilogue alike)
    x = torch.randn(40, 200, device="vk")
    x[7, 11] = float("nan")
    w = torch.randn(200, device="vk")
    g = torch.randn_like(x)
    without, with_rows = _with_and_without(monkeypatch, softmax, [x, w], g)
    for a, b in zip(without, with_rows):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    assert row_programs[2] >= 1


@pytest.mark.parametrize("vendor, env, on", [(0x8086, "", True), (0x1002, "", True), (0x10DE, "", False),
                                             (0x5143, "", False), (0x8086, "0", False), (0x1002, "0", False),
                                             (0x10DE, "1", True)])
def test_row_programs_by_default_on_intel_and_amd(row_programs, monkeypatch, vendor, env, on):
    monkeypatch.setenv("TORCH_VK_FUSED_ROW", env)
    monkeypatch.setattr(_fusion._native, "vendor_id", lambda: vendor)
    x = torch.randn(64, 96, device="vk")
    w = torch.randn(96, device="vk")
    torch.testing.assert_close(torch.compile(rms_norm, backend="vk")(x, w), rms_norm(x, w))
    assert row_programs == [1 if on else 0]


@pytest.mark.parametrize("which", ["softmax", "layer_norm"])
def test_row_programs_without_grad(row_programs, monkeypatch, which):
    # (no backward: nothing saves softmax's exp, which the epilogue reads
    # back from a scratch output; layer norm's x - mean it recomputes)
    torch.manual_seed(0)
    x = torch.randn(64, 300, device="vk")
    w, b = torch.randn(300, device="vk"), torch.randn(300, device="vk")
    f, args = (softmax, (x, w)) if which == "softmax" else (layer_norm, (x, w, b))
    out = []
    for on in ("0", "1"):
        monkeypatch.setenv("TORCH_VK_FUSED_ROW", on)
        torch._dynamo.reset()
        with torch.no_grad():
            out.append(torch.compile(f, backend="vk")(*args))
    assert torch.equal(out[0], out[1])
    assert row_programs == [0, 1]

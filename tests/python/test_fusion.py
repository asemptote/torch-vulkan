"""torch.compile backend "vk": element-wise ops fused into one kernel
(python/torch_vulkan/_fusion.py, shaders/fused.slang; docs/log/M151)."""

import math
import pathlib

import pytest
import torch
import torch.nn.functional as F

import torch_vulkan
from torch_vulkan import _fusion

ROOT = pathlib.Path(__file__).resolve().parents[2]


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


def new_gelu(x):  # (GPT-2's, as Hugging Face writes it: seven element-wise ops)
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def _close(a, b, dtype):
    if dtype == torch.float32:
        torch.testing.assert_close(a, b)
    else:  # (fused 16-bit ops keep float32 between them: not rounded per op)
        torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gelu_forward_and_backward(made, dtype):
    x = torch.randn(4, 33, 96, device="vk", dtype=dtype)
    f = torch.compile(new_gelu, backend="vk")
    _close(f(x), new_gelu(x), dtype)
    assert made == [1]

    xc = x.clone().requires_grad_(True)
    xe = x.clone().requires_grad_(True)
    g = torch.randn_like(x)
    f(xc).backward(g)
    new_gelu(xe).backward(g)
    _close(xc.grad, xe.grad, dtype)
    assert made[1:] == [1, 1]  # (one kernel forward, one backward)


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
    # (shaders/fused.slang compiles in only the ops the pass's table names)
    import re

    source = (ROOT / "crates/vkcore/shaders/fused.slang").read_text(encoding="utf-8")
    cases = set(re.findall(r"case ((?:UNARY|BINARY|COMPARE)_\w+):", source))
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

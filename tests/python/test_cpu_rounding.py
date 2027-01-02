"""Results that round as the CPU's (M25): correctly rounded sqrt and log1p,
scatter means, 16-bit ops whose intermediates the CPU rounds, conjugate views
inside a TorchDispatchMode, pinv's own derivative, rrelu under vmap; and the
allocator hooks (torch.accelerator's memory functions, pinned memory)."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from _util import HAS_FLOAT64, check, make, make_complex, on_gpu


def wide_range(n, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    lim = 80 if dtype == torch.float32 else 600
    x = torch.exp(torch.empty(n, dtype=torch.float64).uniform_(-lim, lim, generator=g)).to(dtype)
    tiny = torch.finfo(dtype).tiny
    specials = [0.0, -0.0, math.inf, -1.0, math.nan, tiny / 4, tiny / 1024, 1.0, 2.0, 4.0, 0.25]
    return torch.cat([x, torch.tensor(specials, dtype=dtype)])


def assert_bitwise(got, want):
    got = got.cpu()
    same = (got == want) | (got.isnan() & want.isnan())
    assert bool(same.all()), f"{int((~same).sum())} of {same.numel()} differ"
    assert bool((torch.signbit(got) == torch.signbit(want))[~want.isnan()].all())


def test_sqrt_rsqrt_float32_bitwise():
    # Against the correctly rounded root (float64's, rounded: 53 >= 2 * 24 + 2
    # bits), as the CPU's scalar sqrt: its vectorised float32 sqrt is not
    # always correctly rounded (MKL's vsSqrt, through ATen's AVX2 kernel also on
    # AVX-512 CPUs, where MKL picks its own code path: CI's runners differed
    # from the correctly rounded root in 481 of these 65547 values, by 1 ulp).
    # rsqrt as the CPU's 1 / sqrt(x), that root divided into 1 in float32.
    x = wide_range(1 << 16, torch.float32)
    vx = x.to("vk")
    with on_gpu():
        got = [torch.sqrt(vx), torch.rsqrt(vx), torch.pow(vx, 0.5)]
    root = torch.sqrt(x.double()).float()
    for g, w in zip(got, [root, torch.div(torch.ones_like(root), root), root]):
        assert_bitwise(g, w)


@pytest.mark.skipif(not HAS_FLOAT64, reason="no float64 on this GPU")
def test_sqrt_float64_correctly_rounded():
    # (against math.sqrt: the CPU's vectorised float64 sqrt (MKL) is not
    # always correctly rounded)
    x = wide_range(4096, torch.float64)
    with on_gpu():
        got = torch.sqrt(x.to("vk")).cpu()
    want = torch.tensor([math.sqrt(v) if v >= 0 or math.isnan(v) else math.nan for v in x.tolist()],
                        dtype=torch.float64)
    want[x == 0] = x[x == 0]  # (sqrt(-0) is -0)
    assert_bitwise(got, want)


def test_log1p_float32_accuracy():
    g = torch.Generator().manual_seed(1)
    y = torch.cat([torch.empty(1 << 15).uniform_(-1, 1, generator=g) * s for s in (1e-7, 1e-3, 1.0)]
                  + [torch.exp(torch.empty(1 << 15).uniform_(-30, 30, generator=g))])
    with on_gpu():
        got = torch.log1p(y.to("vk")).cpu().double()
    ref = torch.log1p(y.double())
    rel = (got - ref).abs() / ref.abs().clamp(min=1e-38) / torch.finfo(torch.float32).eps
    assert rel.max().item() < 0.52, rel.max().item()


def test_pow_float32_as_the_cpu():
    # (#54) x ** -0.5 and x ** -2 as the CPU's rsqrt and 1 / (x * x); x ** 2
    # and x ** 3 as its products; other integer exponents rounded once, as the
    # CPU's pow (SLEEF, MKL: within about half an ulp), against float64's
    # power rounded to float32 (correctly rounded but in vanishingly rare
    # double roundings).
    g = torch.Generator().manual_seed(3)
    x = torch.empty(1 << 16).uniform_(-4, 4, generator=g)
    vx = x.to("vk")
    with on_gpu():
        got = {e: (vx ** e).cpu() for e in (-0.5, -2, 2, 3, 4, 5, 7, -3, -4, 16)}
    a = x.abs()
    with on_gpu():
        got[-0.5] = (vx.abs() ** -0.5).cpu()
    assert_bitwise(got[-0.5], torch.rsqrt(a))
    assert_bitwise(got[-2], torch.reciprocal(x * x))
    assert_bitwise(got[2], x * x)
    assert_bitwise(got[3], x * x * x)
    for e in (4, 5, 7, -3, -4, 16):
        want = (x.double() ** e).float()
        normal = ~((want != 0) & (want.abs() < torch.finfo(torch.float32).tiny))  # (subnormal: see ipow32)
        assert_bitwise(got[e][normal], want[normal])


def test_activations_as_the_cpus_formulas():
    # (#54) softplus log1p(e^(b x)) / b and mish x tanh(log1p(e^x)), as the CPU
    # computes them: bitwise against those formulas with vk's own (correctly
    # rounded) exp, log1p and tanh (the CPU's are SLEEF's or MKL's).
    g = torch.Generator().manual_seed(4)
    x = torch.cat([torch.empty(1 << 15).uniform_(-30, 30, generator=g), torch.tensor([0.0, -0.0, 100.0, -100.0])])
    vx = x.to("vk")
    with on_gpu():
        sp2 = torch.log1p(torch.exp(vx * 2.0)).cpu()
        mish_t = torch.tanh(torch.log1p(torch.exp(vx))).cpu()
        got = [F.softplus(vx, 2.0, 20.0), F.mish(vx)]
    want = [torch.where(x * 2.0 > 20.0, x, sp2 / 2.0), x * mish_t]
    for g_, w in zip(got, want):
        assert_bitwise(g_, w)


def test_sigmoid_and_silu_float32_within_two_ulps():
    # sigmoid 1 / (1 + e^-x) and silu x / (1 + e^-x), the CPU's formulas with
    # the ~1-ulp exp (M286; the CPU's SLEEF exp isn't correctly rounded either):
    # within 2 ulps of float64 while e^-x is finite, and as the CPU's where it
    # overflows (x below about -88.7: 0 and -0)
    g = torch.Generator().manual_seed(4)
    x = torch.cat([torch.empty(1 << 16).uniform_(-30, 30, generator=g), torch.empty(1 << 14).uniform_(-87, 88, generator=g),
                   torch.tensor([0.0, -0.0, 100.0, 1e-30, -1e-30, 88.0, -87.0])])
    edge = torch.tensor([-88.8, -100.0, -1e30, float("inf"), float("-inf")])
    with on_gpu():
        got = [torch.sigmoid(x.to("vk")).cpu(), F.silu(x.to("vk")).cpu()]
        got_edge = [torch.sigmoid(edge.to("vk")).cpu(), F.silu(edge.to("vk")).cpu()]
    xd = x.double()
    s = 1 / (1 + torch.exp(-xd))
    for g_, w in zip(got, [s, xd * s]):
        ulp = w.abs() * 2.0 ** -23
        err = (g_.double() - w).abs()
        assert (err <= 2 * ulp).all(), float((err / ulp).max())
    assert_bitwise(got_edge[0], torch.sigmoid(edge))
    assert_bitwise(got_edge[1], F.silu(edge))


def test_gelu_float32_near_float64():
    # gelu = 0.5 x (1 + erf(x / sqrt(2))), x times the float 1/sqrt(2) as the
    # CPU computes it, with the ~1-ulp erf (M283, M286): within 2 ulps of that
    # formula in float64, plus 0.5 |x| times 1.5 ulps of 1 for the cancellation
    # in 1 + erf below zero (the CPU's own erf cancels there too)
    g = torch.Generator().manual_seed(7)
    x = torch.cat([torch.empty(1 << 15).uniform_(-8, 8, generator=g), torch.randn(1 << 12, generator=g),
                   torch.tensor([0.0, -0.0, 100.0, -100.0, 1e-30, -1e-30])])
    vx = x.to("vk")
    with on_gpu():
        got = F.gelu(vx).cpu()
    t = (x * 0.7071067811865476).double()
    want = 0.5 * x.double() * (1 + torch.special.erf(t))
    tiny = torch.tensor(2.0 ** -126, dtype=torch.float64)
    bound = 2 * torch.maximum(want.abs(), tiny) * 2.0 ** -23 + 0.5 * x.double().abs() * 1.5 * 2.0 ** -24
    assert ((got.double() - want).abs() <= bound).all()
    assert_bitwise(got[-6:-2], torch.tensor([0.0, -0.0, 100.0, -0.0]))
    assert_bitwise(got[-2:], 0.5 * x[-2:])

def test_gelu_tanh_as_the_cpus_formula():
    # gelu(approximate="tanh") = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))),
    # the CPU's order of operations, bitwise against that formula with vk's
    # own (correctly rounded) tanh (M147)
    g = torch.Generator().manual_seed(5)
    x = torch.cat([torch.empty(1 << 15).uniform_(-12, 12, generator=g), torch.randn(1 << 12, generator=g),
                   torch.tensor([0.0, -0.0, 100.0, -100.0])])
    vx = x.to("vk")
    with on_gpu():
        inner = 0.7978845608028654 * (vx + 0.044715 * (vx * vx * vx))
        t = torch.tanh(inner).cpu()
        got = F.gelu(vx, approximate="tanh")
    assert_bitwise(got, 0.5 * x * (1 + t))


@pytest.mark.skipif(not HAS_FLOAT64, reason="no float64 on this GPU")
def test_mish_and_gelu_tanh_float64_as_the_cpus_formulas():
    # the same two formulas in float64, over vk's own correctly rounded exp,
    # log1p and tanh (M148)
    g = torch.Generator().manual_seed(6)
    x = torch.cat([torch.empty(1 << 14, dtype=torch.float64).uniform_(-40, 40, generator=g),
                   torch.randn(1 << 12, generator=g, dtype=torch.float64),
                   torch.tensor([0.0, -0.0, 100.0, -100.0, 800.0, -800.0], dtype=torch.float64)])
    vx = x.to("vk")
    with on_gpu():
        mish_t = torch.tanh(torch.log1p(torch.exp(vx))).cpu()
        inner = 0.7978845608028654 * (vx + 0.044715 * (vx * vx * vx))
        t = torch.tanh(inner).cpu()
        got = [F.mish(vx), F.gelu(vx, approximate="tanh")]
    for g_, w in zip(got, [x * mish_t, 0.5 * x * (1 + t)]):
        assert_bitwise(g_, w)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scatter_reduce_mean_bitwise(dtype):
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64 on this GPU")
    g = torch.Generator().manual_seed(2)
    idx = torch.randint(0, 50, (20000,), generator=g)
    src, base = make((20000,), dtype, 3), make((50,), dtype, 4)
    for include_self in (True, False):
        with on_gpu():
            got = base.to("vk").scatter_reduce(0, idx.to("vk"), src.to("vk"), "mean", include_self=include_self)
        assert_bitwise(got, base.scatter_reduce(0, idx, src, "mean", include_self=include_self))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("reduce", ["sum", "mean", "amax"])
def test_scatter_whole_rows(dtype, reduce):
    # (an index expanded along the other dims: one sort key per row)
    m, n, k = 6, 40, 33
    self_ = make((m, k), dtype, 5)
    src = make((n + 2, k), dtype, 6)
    idx = torch.randint(0, m, (n,), generator=torch.Generator().manual_seed(7)).unsqueeze(1).expand(n, k)
    for include_self in (True, False):
        with on_gpu():
            got = self_.to("vk").scatter_reduce(0, idx.to("vk"), src.to("vk"), reduce, include_self=include_self)
            added = self_.to("vk").scatter_add(0, idx.to("vk"), src.to("vk"))
        tol = dict(rtol=1e-2, atol=1e-2) if dtype == torch.bfloat16 else {}
        check(got, self_.scatter_reduce(0, idx, src, reduce, include_self=include_self), **tol)
        check(added, self_.scatter_add(0, idx, src), **tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_16bit_rounding_as_the_cpu(dtype):
    g = torch.Generator().manual_seed(8)
    x = torch.randn(4096, generator=g).to(dtype)
    e = torch.randint(-20, 20, (4096,), generator=g)
    with on_gpu():
        got = torch.ldexp(x.to("vk"), e.to("vk"))
    assert_bitwise(got, torch.ldexp(x, e))
    s = torch.randn(64, 10, generator=g).to(dtype)
    t = torch.randint(0, 10, (64,), generator=g)
    w = torch.rand(10, generator=g).to(dtype)
    for reduction in ("mean", "sum", "none"):
        grads = []
        for dev in ("cpu", "vk"):
            xx = s.detach().to(dev).clone().requires_grad_()
            loss = F.nll_loss(xx, t.to(dev), weight=w.to(dev), reduction=reduction)
            loss.backward(torch.ones_like(loss))
            grads.append(xx.grad)
        assert_bitwise(grads[1], grads[0])
    grads = []
    for dev in ("cpu", "vk"):
        xx = s.detach().to(dev).clone().requires_grad_()
        F.logsigmoid(xx).sum().backward()
        grads.append(xx.grad)
    assert_bitwise(grads[1], grads[0])


class PassThrough(TorchDispatchMode):
    """A mode that only runs each op (Conjugate is excluded while it does)."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_conjugates_inside_a_dispatch_mode(dtype):
    a, b = make_complex((7,), dtype, 9), make_complex((7,), dtype, 10)
    y = torch.tanh(make_complex((7,), dtype, 11))
    va, vb, vy = a.to("vk"), b.to("vk"), y.to("vk")
    with on_gpu(), PassThrough():
        got = [torch.ops.aten.tanh_backward(va, vy), torch.ops.aten.sigmoid_backward(va, vy),
               torch.dot(va, vb.conj()), torch.dot(va.conj(), vb.conj())]
    want = [torch.ops.aten.tanh_backward(a, y), torch.ops.aten.sigmoid_backward(a, y), torch.dot(a, b.conj()),
            torch.dot(a.conj(), b.conj())]
    for g, w in zip(got, want):
        check(g, w)


def test_pinv_uses_its_own_derivative():
    a = make((4, 3), torch.float32, 12).to("vk").requires_grad_()
    with on_gpu():
        p = torch.linalg.pinv(a)
    assert type(p.grad_fn).__name__ == "LinalgPinvBackward0", type(p.grad_fn).__name__


def test_rrelu_noise_inside_vmap():
    from torch._vmap_internals import _vmap

    x = make((5,), torch.float32, 13).to("vk")
    ts = make((3, 5), torch.float32, 14).to("vk")
    out = _vmap(lambda t: F.rrelu(x, 0.1, 0.3, training=True) * t)(ts)  # (no "random operations" error)
    assert out.shape == (3, 5)


def test_accelerator_memory_functions():
    x = torch.ones(1 << 20, device="vk")
    assert torch.accelerator.memory_allocated() >= x.numel() * 4
    del x
    torch.accelerator.empty_cache()


def test_pinned_memory():
    p = torch.randn(16).pin_memory()
    assert p.is_pinned()
    assert not torch.randn(16).is_pinned()
    check(p.to("vk"), p)

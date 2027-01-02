"""Element-wise ops on "vk" vs the CPU."""

import contextlib
import itertools
import math
import os
import subprocess
import sys

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, HAS_FLOAT64, NUMERIC, WIDE, check, make, make_complex, on_gpu


F32, FLOAT = [torch.float32], [torch.float32, torch.float64]
UNARY_KINDS = {
    **{name: NUMERIC for name in ["neg", "abs", "relu", "sign"]},
    **{name: FLOAT for name in ["reciprocal", "sqrt", "rsqrt", "floor", "ceil", "trunc", "round"]},
    **{name: FLOAT for name in ["exp", "log", "sin", "cos", "tanh", "sigmoid", "exp2", "log2", "tan"]},
}

UNARY_CASES = [
    (name, dtype)
    for name, kind in UNARY_KINDS.items()
    for dtype in NUMERIC
    if dtype in kind
]


@pytest.mark.parametrize("name,dtype", UNARY_CASES)
def test_unary(name, dtype):
    positive = name in ("sqrt", "rsqrt", "log", "log2", "reciprocal")
    x = make((33, 17), dtype, positive=positive)
    if name == "tan":
        x = x.clamp(-1.2, 1.2)
    op = getattr(torch, name)
    with on_gpu():
        got = op(x.to("vk"))
    check(got, op(x), **f32_tolerance(name, dtype))


def f32_tolerance(name, dtype):
    """Vulkan's precision rules for float32 built-ins are looser than libm's:
    sin/cos/tan have an absolute error bound of 2^-11 on [-pi, pi]; exp/exp2,
    log/log2, pow, tanh and atan2 allow a few ULP or derived bounds."""
    if dtype != torch.float32:
        return {}
    if name in ("sin", "cos", "tan"):
        return dict(rtol=0, atol=2**-11 * (4 if name == "tan" else 1))
    if name in ("exp", "exp2", "log", "log2", "tanh", "sigmoid", "pow", "atan2", "rsqrt"):
        return dict(rtol=1e-5, atol=1e-5)
    return dict(rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_trig_signed_zero(name, dtype):
    """sin(-0) = tan(-0) = -0, as IEEE and the CPU (the reduction's x - 0 pi/2 was +0, M214)."""
    x = torch.tensor([0.0, -0.0], dtype=dtype)
    op = getattr(torch, name)
    with on_gpu():
        got = op(x.to("vk")).cpu()
    want = op(x)
    assert torch.equal(got, want) and torch.equal(got.signbit(), want.signbit()), (got, want)


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_trig_signed_zero_backward(name):
    """The gradients at +-0 carry the CPU's signs too (cos' is -sin, M214)."""
    def grad(device):
        x = torch.tensor([0.0, -0.0, 0.0, -0.0], device=device, requires_grad=True)
        getattr(torch, name)(x).backward(torch.tensor([1.0, 1.0, -1.0, -1.0], device=device))
        return x.grad.cpu()
    with on_gpu():
        got = grad("vk")
    want = grad("cpu")
    assert torch.equal(got, want) and torch.equal(got.signbit(), want.signbit()), (got, want)


@pytest.mark.parametrize("name", ["neg", "abs", "sqrt", "exp"])
def test_unary_inplace_on_view(name):
    x = make((8, 8), torch.float32, positive=True)
    v = x.to("vk")
    with on_gpu():
        getattr(v[:, 2:5], name + "_")()
    getattr(x[:, 2:5], name + "_")()
    check(v, x, **f32_tolerance(name, torch.float32))


BINARY_OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "maximum": torch.maximum,
    "minimum": torch.minimum,
}


@pytest.mark.parametrize("name,dtype", list(itertools.product(BINARY_OPS, NUMERIC)))
def test_binary_broadcast(name, dtype):
    a, b = make((6, 1, 5), dtype, 1), make((4, 1), dtype, 2)
    op = BINARY_OPS[name]
    with on_gpu():
        got = op(a.to("vk"), b.to("vk"))
    check(got, op(a, b))


@pytest.mark.parametrize("dtype", NUMERIC)
def test_scalar_operands_and_alpha(dtype):
    a, b = make((10, 3), dtype, 1), make((10, 3), dtype, 2)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        results = [va + 3, va * 2, va - 7, torch.add(va, vb, alpha=2), torch.sub(va, vb, alpha=3), 5 - va]
    expected = [a + 3, a * 2, a - 7, torch.add(a, b, alpha=2), torch.sub(a, b, alpha=3), 5 - a]
    for got, want in zip(results, expected):
        check(got, want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_div(dtype):
    a, b = make((50,), dtype, 1), make((50,), dtype, 2, positive=True)
    with on_gpu():
        got = [a.to("vk") / b.to("vk"), a.to("vk") / 4.0]
    check(got[0], a / b)
    check(got[1], a / 4.0)


def test_float32_only_binary():
    a, b = make((40,), torch.float32, 1, positive=True), make((40,), torch.float32, 2)
    with on_gpu():
        pw, p2, at = torch.pow(a.to("vk"), b.to("vk")), a.to("vk") ** 2.0, torch.atan2(a.to("vk"), b.to("vk"))
    check(pw, torch.pow(a, b), **f32_tolerance("pow", torch.float32))
    check(p2, a**2.0, **f32_tolerance("pow", torch.float32))
    check(at, torch.atan2(a, b), **f32_tolerance("atan2", torch.float32))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bitwise(dtype):
    a, b = make((30,), dtype, 1), make((30,), dtype, 2)
    with on_gpu():
        got = [a.to("vk") & b.to("vk"), a.to("vk") | b.to("vk"), a.to("vk") ^ 5]
    for g, w in zip(got, [a & b, a | b, a ^ 5]):
        check(g, w)


@pytest.mark.parametrize("op,dtype", list(itertools.product(["eq", "ne", "lt", "le", "gt", "ge"], NUMERIC)))
def test_compare(op, dtype):
    a, b = make((7, 9), dtype, 1), make((9,), dtype, 2)
    a[0, :] = b  # make sure some elements compare equal
    f = getattr(torch, op)
    with on_gpu():
        got_t, got_s = f(a.to("vk"), b.to("vk")), f(a.to("vk"), 0)
    check(got_t, f(a, b))
    check(got_s, f(a, 0))


@pytest.mark.float64
def test_type_promotion():
    i32, f64, i64 = make((5,), torch.int32), make((5,), torch.float64), make((5,), torch.int64, positive=True)
    with on_gpu():
        results = [i32.to("vk") + 0.5, i32.to("vk") + f64.to("vk"), i32.to("vk") * i64.to("vk"), i32.to("vk") / 2, i64.to("vk").sqrt()]
    expected = [i32 + 0.5, i32 + f64, i32 * i64, i32 / 2, i64.sqrt()]
    for got, want in zip(results, expected):
        assert got.dtype == want.dtype
        check(got, want)


def test_inplace_binary_and_slices():
    x = make((6, 6), WIDE)
    v = x.to("vk")
    with on_gpu():
        v[:, 1] += 1
        v[::2] *= 3
        v.sub_(v[0].clone(), alpha=0.5)  # (an overlapping input is rejected, as on the CPU)
    x[:, 1] += 1
    x[::2] *= 3
    x.sub_(x[0].clone(), alpha=0.5)
    check(v, x)


@pytest.mark.parametrize("src,dst", list(itertools.product(ALL, ALL)))
def test_casts(src, dst):
    x = make((4, 5), src)
    with on_gpu():
        got = x.to("vk").to(dst)
    check(got, x.to(dst))


def test_every_float16_widens_as_the_cpu():
    # Every float16 bit pattern, widened to float32 by the cast kernel and
    # read by a 16-bit element-wise kernel (_half.slang's f32_from_f16_bits,
    # without branches since M81): the CPU's values, denormals, infinities
    # and signed zeros included; NaN stays NaN.
    h = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int32).to(torch.int16).view(torch.float16)
    nan = h.isnan()
    with on_gpu():
        wide = h.to("vk").float().cpu()
    want = h.float()
    assert torch.equal(wide.view(torch.int32)[~nan], want.view(torch.int32)[~nan])
    assert wide[nan].isnan().all()
    if tv._native.capabilities() & 4:  # (16-bit float16 kernels)
        with on_gpu():
            got = (h.to("vk") * 0.5).cpu()
        want = (h.float() * 0.5).to(torch.float16)
        assert torch.equal(got.view(torch.int16)[~nan], want.view(torch.int16)[~nan])
        assert got[nan].isnan().all()


def test_casts_keep_denormals():
    # (issue #126) conversions between float types give the CPU's bits for
    # values that are, come from or round to float32 or float16 denormals,
    # on GPUs that flush them (NVIDIA's drivers have no
    # shaderDenormPreserveFloat32; float8_e8m0fnu's 2^-127 became 0 in float64)
    tiny = 2.0 ** -149
    v = [0.0, -0.0, tiny, -tiny, 2.0 ** -127, 3 * 2.0 ** -130, 1e-40, -1e-39, (2 ** 23 - 1) * tiny, 2.0 ** -126,
         2.5 * tiny, 3.5 * tiny, -1.5 * tiny, 0.5 * tiny, 0.5000001 * tiny, 0.25 * tiny, (2 ** 23 - 0.5) * tiny,
         (2 ** 23 - 0.6) * tiny, 2.0 ** -1074, 1e-300, 2.0 ** -24, 3 * 2.0 ** -25, 2.0 ** -15 * 1.25, -2.0 ** -20,
         6e-5, 1.0, -3.5, float("inf"), float("-inf")]  # (NaN: the CPU's vectorised bfloat16 conversion gives 0xffff)
    dtypes = [torch.float32, torch.float16, torch.bfloat16] + ([torch.float64] if HAS_FLOAT64 else [])
    bits = {torch.float64: torch.int64, torch.float32: torch.int32, torch.float16: torch.int16,
            torch.bfloat16: torch.int16}
    for src, dst in itertools.product(dtypes, dtypes):
        if src == dst:
            continue
        x = torch.tensor(v, dtype=torch.float64).to(src)
        with on_gpu():
            got = x.to("vk").to(dst).cpu()
        assert torch.equal(got.view(bits[dst]), x.to(dst).view(bits[dst])), (src, dst)
    if HAS_FLOAT64:
        z = torch.complex(torch.tensor(v, dtype=torch.float64), torch.tensor(v[::-1], dtype=torch.float64))
        for src, dst in ((torch.complex128, torch.complex64), (torch.complex64, torch.complex128)):
            x = z.to(src)
            with on_gpu():
                got = x.to("vk").to(dst).cpu()
            want = x.to(dst)
            int_t = torch.int64 if dst == torch.complex128 else torch.int32
            assert torch.equal(torch.view_as_real(got).view(int_t), torch.view_as_real(want).view(int_t)), (src, dst)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.float16, torch.bfloat16])
def test_small_dtypes_compute_widened(dtype):
    """8/16-bit types compute in int32/float32 and cast back: integers wrap,
    16-bit floats round to nearest even, as on the CPU."""
    g = torch.Generator().manual_seed(0)
    if dtype.is_floating_point:
        a, b = (torch.randn(50, generator=g) * 30).to(dtype), (torch.randn(50, generator=g) * 30).to(dtype)
    else:
        lo = 0 if dtype == torch.uint8 else -100
        a, b = torch.randint(lo, 100, (50,), generator=g).to(dtype), torch.randint(1, 100, (50,), generator=g).to(dtype)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        got = [va + vb, va * vb, va - vb, -va, va.abs(), torch.maximum(va, vb), va == vb, va < vb]
        if not dtype.is_floating_point:
            got += [va & vb, va ^ vb, ~va, va // vb, va % vb]
        else:
            got += [va / vb, va.exp(), torch.sqrt(va.abs())]
    want = [a + b, a * b, a - b, -a, a.abs(), torch.maximum(a, b), a == b, a < b]
    if not dtype.is_floating_point:
        want += [a & b, a ^ b, ~a, a // b, a % b]
    else:
        want += [a / b, a.exp(), torch.sqrt(a.abs())]
    for gv, w in zip(got, want):
        check(gv, w)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16])
def test_small_integer_ops_without_their_own_kernels(dtype):
    # (computed in int32 on the GPU: wrapping arithmetic gives the narrow results)
    g = torch.Generator().manual_seed(5)
    lo = 0 if dtype == torch.uint8 else -100
    a, b = (torch.randint(lo, 100, (6, 7), generator=g).to(dtype) for _ in range(2))
    ops = [lambda x, y: torch.clamp(x, -5 if lo else 5, 50), lambda x, y: torch.amax(x, 1), lambda x, y: x.argmin(0),
           lambda x, y: torch.cummax(x, 1).values, lambda x, y: torch.cumsum(x, 0, dtype=dtype),
           lambda x, y: x @ y.t(), lambda x, y: torch.addcmul(x, x, y, value=3), lambda x, y: torch.where(x > y, x, y),
           lambda x, y: x.tril(1), lambda x, y: torch.isin(x, y), lambda x, y: torch.logical_xor(x, y),
           lambda x, y: torch.equal(x, x.clone()), lambda x, y: x.all(1), lambda x, y: x.prod(1)]
    for f in ops:
        with on_gpu():
            got = f(a.to("vk"), b.to("vk"))
        want = f(a, b)
        if isinstance(want, bool):
            assert got == want
        else:
            check(got, want)


def test_unsigned_casts_and_unique():
    # uint16/32/64 convert through their signed twins, as the CPU's casts
    unsigned = [torch.uint16, torch.uint32, torch.uint64]
    vals = torch.tensor([0, 1, 255, 65535, 65536, 2**31, 2**32 - 1, 2**32, 2**53, 2**63 - 1])
    floats = torch.tensor([0.0, 1.5, 255.9, 65535.0, 3e9, 2.0**40, 9.3e18])
    for u, other in itertools.product(unsigned, [torch.float32, torch.int64, torch.int16, torch.uint8, torch.bool] + unsigned):
        if u == other:
            continue
        src = vals.to(u) if u != torch.uint64 else torch.cat([vals, torch.tensor([-1, -2**63])]).view(torch.uint64)
        with on_gpu():
            got = src.to("vk").to(other)
        want = src.to(other)
        if other.is_floating_point:
            torch.testing.assert_close(got.cpu(), want, rtol=1e-6, atol=0)
        else:
            assert torch.equal(got.cpu().view(torch.uint8), want.view(torch.uint8)), (u, other)
        f = floats[floats < {torch.uint16: 65536, torch.uint32: 2**32, torch.uint64: 1.8e19}[u]]
        with on_gpu():
            got = f.to("vk").to(u)
        assert torch.equal(got.cpu().view(torch.uint8), f.to(u).view(torch.uint8)), u
    x = torch.cat([vals, vals[:3]]).to(torch.uint64)
    with on_gpu():
        got = torch.unique(x.to("vk"), return_inverse=True, return_counts=True)
    for g, w in zip(got, torch.unique(x, return_inverse=True, return_counts=True)):
        assert torch.equal(g.cpu(), w)


def test_complex_nan_to_num():
    nan, inf = float("nan"), float("inf")
    x = torch.tensor([complex(1, nan), complex(inf, -inf), complex(nan, 2), complex(-inf, 3)], dtype=torch.complex64)
    for t in (x, x.conj()):
        for kw in ({}, dict(nan=1.0, posinf=5.0, neginf=-5.0)):
            with on_gpu():
                got = torch.nan_to_num(t.to("vk"), **kw)
            assert torch.equal(got.cpu().resolve_conj(), torch.nan_to_num(t, **kw).resolve_conj())


def test_float32_division_correctly_rounded():
    # _fmath.slang's m_div32: x / y and 1 / x equal to the CPU's bit for bit
    # (Vulkan allows 2.5 ulp; the FMA correction it replaced needed a driver
    # that fuses FMAs), over random bit patterns (subnormals included), huge
    # and tiny quotients, and zeros, infinities and NaNs
    g = torch.Generator().manual_seed(5)
    n = 1 << 18

    def bits(count):
        u = torch.randint(0, 0x7F800000, (count,), generator=g, dtype=torch.int64)
        u |= torch.randint(0, 2, (count,), generator=g, dtype=torch.int64) << 31
        return u.to(torch.int32).view(torch.float32)  # (the low 32 bits: no numpy view, which 32-bit builds refuse)

    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1.0, -3.0, 2.0**-126, 2.0**-149,
                            -(2.0**-140), 2.0**-128, 1.1754942e-38, 3.4028235e38, 2.0**127, 7.0, 0.1])
    xs = [bits(n), torch.randn(n, generator=g) * 1e30, torch.randn(n, generator=g) * 1e-30,
          special.repeat_interleave(len(special))]
    ys = [bits(n), torch.randn(n, generator=g) * 1e-8, torch.randn(n, generator=g) * 1e10, special.repeat(len(special))]
    for x, y in zip(xs, ys):
        with on_gpu():
            got = [(x.to("vk") / y.to("vk")).cpu(), torch.reciprocal(x.to("vk")).cpu()]
        for g_, w in zip(got, [x / y, torch.reciprocal(x)]):
            same = (g_.view(torch.int32) == w.view(torch.int32)) | (g_.isnan() & w.isnan())
            assert same.all(), (g_[~same][:4], w[~same][:4])


INTEGERS = [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint16, torch.uint32, torch.uint64]


@pytest.mark.parametrize("dtype", INTEGERS)
def test_integer_clamp_bounds(dtype):
    # One-sided bounds, and bounds outside the dtype's range (PyTorch 2.15 on:
    # a bound that cannot change an element is dropped, the opposite raises).
    info = torch.iinfo(dtype)
    x = torch.tensor([0, 1, 7, 100, min(info.max, 2 ** 40)], dtype=torch.int64)
    if info.min < 0:
        x = torch.cat([x, torch.tensor([-1, -100, max(info.min, -2 ** 40)])])
    x = x.to(dtype)
    bounds = [(3, None), (None, 50), (3, 50), (info.min - 1, None), (None, info.max + 1),
              (info.min - 1, info.max + 1), (-1, 60)]
    for lo, hi in bounds:
        try:
            want = torch.clamp(x, lo, hi)
        except Exception as e:  # (the CPU's error, the same on vk)
            with pytest.raises(type(e)) as got_error:
                torch.clamp(x.to("vk"), lo, hi)
            assert str(got_error.value).splitlines()[0] == str(e).splitlines()[0]
            continue
        with on_gpu():
            got = torch.clamp(x.to("vk"), lo, hi)
        assert torch.equal(got.cpu(), want), (lo, hi)
        if lo is not None and hi is not None:
            with on_gpu():
                got = torch.nn.functional.hardtanh(x.to("vk"), lo, hi)
            assert torch.equal(got.cpu(), torch.nn.functional.hardtanh(x, lo, hi)), (lo, hi)


# (dtype: the capabilities bit of its 16-bit kernels, 4 float16, 2 int16 storage)
_HALF16 = {torch.float16: 4, torch.bfloat16: 2}
_ONE_LAUNCH_OPS = {
    "add": lambda x, y, z: x + y,
    "add alpha": lambda x, y, z: torch.add(x, y, alpha=0.3),
    "mul scalar": lambda x, y, z: x * 1.5,
    "div scalar": lambda x, y, z: x / 3.0,
    "maximum": lambda x, y, z: torch.maximum(x, y),
    "relu": lambda x, y, z: torch.relu(x),
    "sigmoid": lambda x, y, z: torch.sigmoid(x),
    "gelu": lambda x, y, z: torch.nn.functional.gelu(x),
    "silu": lambda x, y, z: torch.nn.functional.silu(x),
    "hardtanh": lambda x, y, z: torch.nn.functional.hardtanh(x, -0.5, 2.0),
    "addcmul": lambda x, y, z: torch.addcmul(x, y, z, value=0.5),
    "lerp": lambda x, y, z: torch.lerp(x, y, 0.3),
    "clamp tensors": lambda x, y, z: torch.clamp(x, y, z),
}


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_ONE_LAUNCH_OPS))
def test_16bit_elementwise_one_launch(dtype, name):
    # float16/bfloat16 element-wise ops run as one 16-bit kernel computing in
    # float32 (shaders/_store16.slang, #134), not as widening casts around a
    # float32 kernel: one launch, and the bits of that float32 result rounded
    # once.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(0)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40])
    x, y, z = (torch.cat([special, torch.randn(1000, generator=g) * 3]).to(dtype).to("vk") for _ in range(3))
    f = _ONE_LAUNCH_OPS[name]
    f(x, y, z)
    tv.synchronize()
    before = tv._native.dispatch_count()
    got = f(x, y, z)
    tv.synchronize()
    assert tv._native.dispatch_count() - before == 1, name
    want = f(x.float(), y.float(), z.float()).to(dtype)
    assert torch.equal(got.cpu().view(torch.int16), want.cpu().view(torch.int16)), name


_SELECT16_OPS = {
    "where": lambda c, x, y: torch.where(c, x, y),
    "where broadcast": lambda c, x, y: torch.where(c[:, :1], x, y[:1]),
    "where scalar a": lambda c, x, y: torch.where(c, 2.5, y),
    "where scalar b": lambda c, x, y: torch.where(c, x, -float("inf")),
    "masked_fill": lambda c, x, y: x.clone().masked_fill_(c, -float("inf")),
    "masked_fill rounded": lambda c, x, y: x.clone().masked_fill_(c, 1000.3),
    "masked_fill broadcast": lambda c, x, y: x.clone().masked_fill_(c[:1], 0.1),
    "clamp": lambda c, x, y: x.clamp(-1, 2),
    "clamp_min": lambda c, x, y: x.clamp_min(0.1),
    "clamp_max": lambda c, x, y: x.clamp_max(-0.0),
}


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_SELECT16_OPS))
def test_16bit_where_and_clamp_one_launch(dtype, name):
    # float16/bfloat16 where and masked_fill select the 16-bit values
    # themselves (where_b2), and clamp with scalar bounds runs the 16-bit
    # unary kernel: one launch each, not widening copies of every operand
    # (M123). where and masked_fill keep every bit, NaN payloads included;
    # clamp gives the CPU's bits, NaN aside.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(123)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40, 0.1, -1.0])
    x, y = (torch.cat([special, torch.randn(990, generator=g) * 3]).to(dtype).view(10, 100) for _ in range(2))
    c = torch.rand(10, 100, generator=g) < 0.5
    f = _SELECT16_OPS[name]
    xv, yv, cv = x.to("vk"), y.to("vk"), c.to("vk")
    with on_gpu():
        f(cv, xv, yv)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = f(cv, xv, yv)
        tv.synchronize()
        launches = tv._native.dispatch_count() - before
    want = f(c, x, y)
    assert got.dtype == want.dtype == dtype
    # (masked_fill's clone is a launch of its own, and so is the 0-dim vk
    # tensor PyTorch's where.ScalarSelf / ScalarOther make of the scalar)
    assert launches == (2 if name.startswith(("masked_fill", "where scalar")) else 1), name
    bits, wbits = got.cpu().view(torch.int16), want.view(torch.int16)
    if name.startswith("clamp"):
        nan = want.isnan()
        assert torch.equal(bits[~nan], wbits[~nan]), name
        assert got.cpu()[nan].isnan().all(), name
    else:
        assert torch.equal(bits, wbits), name


_COMPARE16_OPS = {
    "eq": torch.eq, "ne": torch.ne, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge,
    "gt broadcast": lambda x, y: x > y[:1],
    # (scalars the dtype cannot hold: the CPU rounds them to it first)
    "ge 0.1": lambda x, y: x >= 0.1,
    "eq 1e-8": lambda x, y: x == 1e-8,
    "lt -0.0": lambda x, y: x < -0.0,
    "eq 70000": lambda x, y: x == 70000.0,
    "ne 2049": lambda x, y: x != 2049,
    "le inf": lambda x, y: x <= float("inf"),
    "eq nan": lambda x, y: x == float("nan"),
    "gt 0-dim cpu": lambda x, y: x > torch.tensor(0.1),
    "isnan": lambda x, y: x.isnan(), "isinf": lambda x, y: x.isinf(), "isfinite": lambda x, y: x.isfinite(),
    "isposinf": lambda x, y: x.isposinf(), "isneginf": lambda x, y: x.isneginf(),
    "signbit": lambda x, y: x.signbit(), "logical_not": lambda x, y: x.logical_not(),
}


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_COMPARE16_OPS))
def test_16bit_comparisons_one_launch(dtype, name):
    # float16/bfloat16 comparisons and predicates read the 16-bit values
    # (compare_f16/bf16), with a scalar rounded to the dtype as the CPU
    # rounds it: one launch, not a widening copy of each operand first, and
    # the CPU's answers (M124).
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(7)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 70000.0, 6e-8, 1e-8,
                            1e-40, 0.1, -0.1, 2048.0, 2049.0, 2050.0])
    x = torch.cat([special, torch.randn(985, generator=g) * 3]).to(dtype).view(10, 100)
    y = torch.cat([special.flip(0), torch.randn(985, generator=g) * 3]).to(dtype).view(10, 100)
    y[3] = x[3]  # (some equal pairs)
    f = _COMPARE16_OPS[name]
    xv, yv = x.to("vk"), y.to("vk")
    with on_gpu():
        f(xv, yv)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = f(xv, yv)
        tv.synchronize()
        launches = tv._native.dispatch_count() - before
    want = f(x, y)
    assert launches == 1, name
    assert got.dtype == want.dtype == torch.bool
    assert torch.equal(got.cpu(), want), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.bool, torch.complex64], ids=str)
def test_isinf_isfinite_one_launch(dtype):
    # isinf and isfinite are one predicate launch for every dtype, not
    # PyTorch's compositions of abs and comparisons (M124).
    x = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1.5, -3.0, 1e38])
    x = x.to(dtype) if dtype != torch.complex64 else torch.complex(x, x.flip(0))
    xv = x.to("vk")
    for f in (torch.isinf, torch.isfinite, torch.isnan):
        with on_gpu():
            f(xv)
            tv.synchronize()
            before = tv._native.dispatch_count()
            got = f(xv)
            tv.synchronize()
            launches = tv._native.dispatch_count() - before
        assert launches == 1, f
        assert torch.equal(got.cpu(), f(x)), f


_MASK16_OPS = {
    "x * bool": lambda x, m, i, u: x * m, "bool * x": lambda x, m, i, u: m * x, "x + bool": lambda x, m, i, u: x + m,
    "x + bool alpha": lambda x, m, i, u: torch.add(x, m, alpha=0.5), "x * int8": lambda x, m, i, u: x * i,
    "uint8 / x": lambda x, m, i, u: u / x, "maximum int8": lambda x, m, i, u: torch.maximum(x, i),
}


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_MASK16_OPS))
def test_16bit_with_bool_or_8bit_operand(dtype, name):
    # A float16/bfloat16 tensor with a bool or 8-bit integer one (a mask):
    # the latter cast to the dtype, which is exact, then the 16-bit kernel,
    # 2 launches where widening both and narrowing back took 4 (M127). The
    # CPU's bits, NaN aside.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    if "int8" in name and not tv._native.capabilities() & 8:
        pytest.skip("no 8-bit integer kernels on this device")
    g = torch.Generator().manual_seed(11)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40, 0.1, -3.0])
    x = torch.cat([special, torch.randn(990, generator=g) * 3]).to(dtype).view(10, 100)
    m = torch.rand(10, 100, generator=g) < 0.5
    i = torch.randint(-128, 128, (10, 100), generator=g, dtype=torch.int8)
    u = torch.randint(0, 256, (10, 100), generator=g, dtype=torch.uint8)
    f = _MASK16_OPS[name]
    args = [t.to("vk") for t in (x, m, i, u)]
    with on_gpu():
        f(*args)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = f(*args)
        tv.synchronize()
        launches = tv._native.dispatch_count() - before
    want = f(x, m, i, u)
    assert got.dtype == want.dtype == dtype
    assert launches == 2, name
    nan = want.isnan()
    assert torch.equal(got.cpu().isnan(), nan), name
    assert torch.equal(got.cpu()[~nan].view(torch.int16), want[~nan].view(torch.int16)), name


@pytest.mark.parametrize("dtype", [torch.float32, *_HALF16], ids=str)
def test_dropout_launches_and_values(dtype):
    # 16-bit dropout takes float32's launches (its mask product above), and
    # its values are the CPU's x * mask * scale for the mask it drew (M127).
    if dtype in _HALF16 and not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(2)
    x = (torch.randn(64, 256, generator=g) * 3).to(dtype)
    xv = x.to("vk")
    counts = {}
    for d, t in ((torch.float32, x.float().to("vk")), (dtype, xv)):
        with on_gpu():
            torch.native_dropout(t, 0.3, True)
            tv.synchronize()
            before = tv._native.dispatch_count()
            out, mask = torch.native_dropout(t, 0.3, True)
            tv.synchronize()
            counts[d] = tv._native.dispatch_count() - before
            back = torch.ops.aten.native_dropout_backward(t, mask, 1 / 0.7)
    assert counts[dtype] == counts[torch.float32]
    m = mask.cpu()
    assert 0.6 < m.float().mean() < 0.8
    assert torch.equal(out.cpu(), x * m * (1 / 0.7))
    assert torch.equal(back.cpu(), x * m * (1 / 0.7))


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("kw", [{}, {"nan": 0.1}, {"posinf": 1e10, "neginf": -70000.0}, {"posinf": 65520.0},
                                {"nan": 1e-8, "neginf": -0.0}], ids=str)
def test_16bit_nan_to_num_one_launch(dtype, kw):
    # float16/bfloat16 nan_to_num runs the 16-bit unary kernel: one launch,
    # the replacements (by default the dtype's extremes) rounded to the
    # dtype as the CPU rounds them, so the CPU's bits (M126).
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(3)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40, 0.1])
    x = torch.cat([special, torch.randn(991, generator=g) * 3]).to(dtype)
    x[torch.rand(1000, generator=g) < 0.1] = float("nan")
    x[torch.rand(1000, generator=g) < 0.05] = float("inf")
    xv = x.to("vk")
    with on_gpu():
        torch.nan_to_num(xv, **kw)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = torch.nan_to_num(xv, **kw)
        tv.synchronize()
        launches = tv._native.dispatch_count() - before
        inplace = xv.clone().nan_to_num_(**kw)
    want = torch.nan_to_num(x, **kw)
    assert launches == 1
    assert torch.equal(got.cpu().view(torch.int16), want.view(torch.int16))
    assert torch.equal(inplace.cpu().view(torch.int16), want.view(torch.int16))


VECTOR16_SCRIPT = r"""
import sys, torch, torch_vulkan as tv
dtype = getattr(torch, sys.argv[1])
ops = {
    "add": lambda a, b: a + b,
    "add alpha": lambda a, b: torch.add(a, b, alpha=0.3),
    "mul scalar": lambda a, b: a * 1.5,
    "div scalar": lambda a, b: a / 3.0,
    "maximum": lambda a, b: torch.maximum(a, b),
    "relu": lambda a, b: torch.relu(a),
    "sigmoid": lambda a, b: torch.sigmoid(a),
    "gelu": lambda a, b: torch.nn.functional.gelu(a),
    "silu": lambda a, b: torch.nn.functional.silu(a),
    "hardtanh": lambda a, b: torch.nn.functional.hardtanh(a, -0.5, 2.0),
    "hardtanh_backward": lambda a, b: torch.ops.aten.hardtanh_backward(a, b, 0.0, 6.0),
    "clone": lambda a, b: a.clone(),
}
g = torch.Generator().manual_seed(243)
special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40])
bits = lambda t: t.cpu().view(torch.int16 if t.element_size() == 2 else torch.int32)
strided = lambda t: torch.empty(t.numel(), 2, dtype=t.dtype, device=t.device)[:, 0].copy_(t)
for n in [4, 12, 1001, 4096, 4100]:
    x, y = (torch.cat([special, torch.randn(n + 1, generator=g) * 3])[:n + 1].to(dtype) for _ in range(2))
    xv, yv = x.to("vk"), y.to("vk")
    for name, f in ops.items():
        for case, (a, b) in {"contiguous": (xv[:n], yv[:n]), "unaligned": (xv[1:], yv[1:])}.items():
            got, one = f(a, b), f(strided(a), b)
            assert torch.equal(bits(got), bits(one)), (name, n, case)
print("ok")
"""


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_vectors_and_strided_agree(dtype):
    # Contiguous float16/bfloat16 unary and binary ops whose length is a
    # multiple of 4 run four values per access (f16v, bf16v, M243;
    # TORCH_VK_VEC16=1 turns them on on every GPU); lengths that are not,
    # unaligned starts (x[1:]) and strided views run the one-value kernels.
    # The two give the same bits, NaN included. Contiguous copies (clone) move
    # up to 16 bytes per access. (The CPU is no reference at
    # lengths like these: its scalar tail can differ from its vectorised
    # body, e.g. in the sign of gelu(-0) or a fused multiply-add.)
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    out = subprocess.run([sys.executable, "-c", VECTOR16_SCRIPT, str(dtype)[6:]], capture_output=True, text=True,
                         env=dict(os.environ, TORCH_VK_VEC16="1", TORCH_VK_VEC16W="0", TORCH_VK_TRACE="1"),
                         timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-2000:] + out.stderr[-3000:]
    label = "f16" if dtype == torch.float16 else "bf16"
    assert f"unary_{label}v" in out.stderr and f"binary_{label}v" in out.stderr and "move_b16" in out.stderr


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_eight_values_and_strided_agree(dtype):
    # The same with eight 16-bit values per 16-byte access (f16w, bf16w,
    # M264; on by default on Intel, TORCH_VK_VEC16W=1 turns them on where the
    # four-value kernels are): lengths that are multiples of 8, 16-byte
    # aligned, the same bits as the one-value kernels
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: new four-value paths stay off there until M246's lost devices are understood")
    out = subprocess.run([sys.executable, "-c", VECTOR16_SCRIPT, str(dtype)[6:]], capture_output=True, text=True,
                         env=dict(os.environ, TORCH_VK_VEC16="1", TORCH_VK_VEC16W="1", TORCH_VK_TRACE="1"),
                         timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-2000:] + out.stderr[-3000:]
    label = "f16" if dtype == torch.float16 else "bf16"
    assert f"unary_{label}w" in out.stderr and f"binary_{label}w" in out.stderr


def test_float32_vectors_and_strided_agree():
    # Contiguous float32 unary and binary ops whose length is a multiple of 4
    # and whose operands are 16-byte aligned run four values per access
    # (f32v, M264; on by default on Intel, TORCH_VK_VEC32=1 turns them on on
    # every GPU), with the bits of the one-value kernels, NaN included
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: new four-value paths stay off there until M246's lost devices are understood")
    out = subprocess.run([sys.executable, "-c", VECTOR16_SCRIPT, "float32"], capture_output=True, text=True,
                         env=dict(os.environ, TORCH_VK_VEC32="1", TORCH_VK_TRACE="1"), timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-2000:] + out.stderr[-3000:]
    assert "unary_f32v" in out.stderr and "binary_f32v" in out.stderr


TERNARY_CAST_SCRIPT = r"""
import sys, torch, torch_vulkan as tv
dtype = getattr(torch, sys.argv[1])
ops = {
    "lerp scalar": lambda a, b, c: torch.lerp(a, b, 0.3),
    "lerp scalar big": lambda a, b, c: torch.lerp(a, b, 0.7),
    "lerp tensor": lambda a, b, c: torch.lerp(a, b, c),
    "addcmul": lambda a, b, c: torch.addcmul(a, b, c, value=0.5),
    "addcdiv": lambda a, b, c: torch.addcdiv(a, b, c, value=-2.0),
    "clamp both": lambda a, b, c: torch.clamp(a, min=b, max=c),
    "clamp min": lambda a, b, c: torch.clamp(a, min=b),
    "clamp max": lambda a, b, c: torch.clamp(a, max=c),
    "to float32": lambda a, b, c: a.float(),
}
g = torch.Generator().manual_seed(274)
special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40, 3e38, -1e-45])
bits = lambda t: t.cpu().view(torch.int16 if t.element_size() == 2 else torch.int32)
strided = lambda t: torch.empty(t.numel(), 2, dtype=t.dtype, device=t.device)[:, 0].copy_(t)
for n in [8, 12, 1001, 4096, 4104, 65536]:
    x, y, z = (torch.cat([special, torch.randn(n + 8, generator=g) * 3])[torch.randperm(n + 8, generator=g)].to(dtype)
               for _ in range(3))
    xv, yv, zv = x.to("vk"), y.to("vk"), z.to("vk")
    for name, f in ops.items():
        cases = {"contiguous": (xv[:n], yv[:n], zv[:n]), "offset 8": (xv[8:], yv[8:], zv[8:]),
                 "unaligned": (xv[1:n + 1], yv[1:n + 1], zv[1:n + 1]),
                 "one unaligned": (xv[:n], yv[1:n + 1], zv[:n])}
        for case, (a, b, c) in cases.items():
            got, one = f(a, b, c), f(strided(a), strided(b), strided(c))
            assert torch.equal(bits(got), bits(one)), (name, n, case)
    # float32 to 16 bits: ties, denormals, overflow and NaN payloads among them
    w = torch.cat([special, torch.randn(n + 8, generator=g) * 3])[:n + 8]
    w[torch.rand(n + 8, generator=g) < 0.2] *= 1e-5
    w[torch.rand(n + 8, generator=g) < 0.1] *= 3e4
    w[torch.rand(n + 8, generator=g) < 0.1] = (torch.randint(-3000, 3000, (1,), generator=g) + 0.5).float() / 1024
    w[-1] = float.fromhex("0x1.0020p0")  # (a tie for float16 and bfloat16 alike: rounds to even)
    wv = torch.cat([w, torch.tensor([float("nan")]).view(torch.int32).add(0x123).view(torch.float32)]).to("vk")
    for case, a in {"contiguous": wv[:n], "offset 8": wv[8:], "unaligned": wv[1:n + 1]}.items():
        assert torch.equal(bits(a.to(dtype)), bits(strided(a).to(dtype))), ("from float32", n, case)
print("ok")
"""


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_ternary_and_casts_eight_values_agree(dtype):
    # Contiguous float16/bfloat16 lerp, addcmul, addcdiv and clamp (ternary
    # kernels) and casts to and from float32 whose length is a multiple of 8
    # and whose operands are 16-byte aligned run eight values per access
    # (ternary_f16w, ternary_bf16w, castw_*: M274; on by default on Intel,
    # TORCH_VK_VEC16=1 TORCH_VK_VEC16W=1 turn them on elsewhere); other
    # lengths, unaligned starts and strided views run the one-value kernels.
    # The two give the same bits, NaN, infinities and denormals included.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: new vector paths stay off there until M246's lost devices are understood")
    out = subprocess.run([sys.executable, "-c", TERNARY_CAST_SCRIPT, str(dtype)[6:]], capture_output=True, text=True,
                         env=dict(os.environ, TORCH_VK_VEC16="1", TORCH_VK_VEC16W="1", TORCH_VK_TRACE="1"),
                         timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-2000:] + out.stderr[-3000:]
    label, short = ("f16", "h") if dtype == torch.float16 else ("bf16", "b")
    assert f"ternary_{label}w" in out.stderr, out.stderr[-3000:]
    assert f"castw_{short}2f" in out.stderr and f"castw_f2{short}" in out.stderr, out.stderr[-3000:]
    assert f"ternary_{label} " in out.stderr and f"cast_{label}_f32 " in out.stderr, out.stderr[-3000:]


_MIXED_OPS = {
    "add": lambda a, b: a + b,
    "add alpha": lambda a, b: torch.add(a, b, alpha=0.3),
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "maximum": torch.maximum,
    "atan2": torch.atan2,
}


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_MIXED_OPS))
def test_16bit_float32_mixed_one_launch(dtype, name):
    # A 16-bit and a float32 tensor (as autocast mixes them) into a float32
    # result: binary.slang's f16a/bf16a and f16b/bf16b read the 16-bit
    # operand as it is (#134): one launch, and the bits of the float32 op on
    # the operand widened.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(1)
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 65504.0, 6e-8, 1e-40])
    h = torch.cat([special, torch.randn(1000, generator=g) * 3]).to(dtype).to("vk")
    f32 = torch.cat([special.flip(0), torch.randn(1000, generator=g)]).to("vk")
    f = _MIXED_OPS[name]
    for a, b in ((h, f32), (f32, h)):
        f(a, b)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = f(a, b)
        tv.synchronize()
        assert tv._native.dispatch_count() - before == 1, name
        want = f(a.float(), b.float())
        assert got.dtype == torch.float32
        assert torch.equal(got.cpu().view(torch.int32), want.cpu().view(torch.int32)), name
    # in place, into the float32 tensor
    got, want = f32.clone(), f32.clone()
    got.add_(h)
    want.add_(h.float())
    assert torch.equal(got.cpu().view(torch.int32), want.cpu().view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("op", ["threshold", "hardtanh"])
def test_activation_backward_kernels(dtype, op):
    # threshold_backward (relu's backward) and hardtanh_backward in one
    # binary launch, 16-bit tensors read as they are (#161): the CPU's bits,
    # with values on the thresholds, NaN (threshold), infinities, a threshold that the
    # dtype does not represent (compared unrounded, as the CPU), and strided
    # operands.
    if dtype != torch.float32 and not tv._native.capabilities() & (4 if dtype == torch.float16 else 2):
        pytest.skip(f"no {dtype} storage")
    x = make((64, 50), torch.float32).mul(2).round().div(4)
    if op == "threshold":  # (the CPU's hardtanh_backward gives NaN 0 or grad by layout: its vector and scalar loops differ)
        x.view(-1)[::17] = float("nan")
    x.view(-1)[3::31] = float("inf")
    x.view(-1)[5::29] = 0.0999
    x = x.to(dtype)
    g = make((64, 50), torch.float32, 1).to(dtype)
    if op == "threshold":
        fn = lambda gg, xx: torch.ops.aten.threshold_backward(gg, xx, 0.0999 if dtype != torch.float32 else 0)
    else:
        fn = lambda gg, xx: torch.ops.aten.hardtanh_backward(gg, xx, -0.5, 0.0999)
    for gg, xx in ((g, x), (g.t(), x.t()), (g[::2], x[::2])):
        gv, xv = gg.to("vk"), xx.to("vk")
        with on_gpu():
            fn(gv, xv)
            before = tv._native.dispatch_count()
            got = fn(gv, xv)
            launches = tv._native.dispatch_count() - before
        want = fn(gg, xx)
        assert got.dtype == want.dtype
        assert torch.equal(got.cpu().view(torch.int16 if dtype != torch.float32 else torch.int32),
                           want.view(torch.int16 if dtype != torch.float32 else torch.int32))
        assert launches == 1


@pytest.mark.parametrize("layout", ["channels_last", "channels_last_3d", "permuted", "mixed", "broadcast"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_dims_in_memory_order(layout, dtype):
    # The launchers take dims in the output's memory order (M114): operands
    # laid out as the output merge into one dim whatever PyTorch's dim order
    # (channels last: one launch over one dim, not three strided ones), and
    # mixed layouts and broadcasts keep each operand's own strides. Values
    # as on the CPU, and the output's layout too where the operands agree.
    shape = (3, 8, 5, 7, 2) if layout == "channels_last_3d" else (3, 8, 5, 7)
    x, y = make(shape, torch.float32, 1).to(dtype), make(shape, torch.float32, 2).to(dtype)
    def lay(t, which):
        if layout == "channels_last" or (layout == "mixed" and which == 0):
            return t.to(memory_format=torch.channels_last)
        if layout == "channels_last_3d":
            return t.to(memory_format=torch.channels_last_3d)
        if layout == "permuted":
            return t.permute(2, 0, 3, 1).contiguous().permute(1, 3, 0, 2)
        if layout == "broadcast" and which == 1:
            return t[:, :, :1, :]
        return t
    xc, yc = lay(x, 0), lay(y, 1)
    xv, yv = lay(x.to("vk"), 0), lay(y.to("vk"), 1)
    with on_gpu():
        for f in (torch.add, torch.mul, lambda a, b: torch.ops.aten.threshold_backward(a, b, 0.0),
                  lambda a, b: torch.relu(a), lambda a, b: a.clone().add_(b)):
            want, got = f(xc, yc), f(xv, yv)
            # (mixed: the output's layout is the allocators' choice, not the
            # launchers'; vk's differs from the CPU's there)
            assert layout == "mixed" or got.stride() == want.stride(), (got.stride(), want.stride())
            torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


WIDE_COPY_SCRIPT = r"""
import sys, torch, torch_vulkan as tv
g = torch.Generator().manual_seed(0)
dtypes = [getattr(torch, d) for d in sys.argv[1:]]
def make(shape, dtype):
    if dtype == torch.bool:
        return torch.rand(shape, generator=g) > 0.5
    if dtype.is_floating_point:
        return torch.randn(shape, generator=g).to(dtype)
    info = torch.iinfo(dtype)
    return torch.randint(info.min, info.max, shape, generator=g, dtype=torch.int64).to(dtype)
def bits(t):
    return t.view(torch.uint8) if t.dtype == torch.bool else t
for dtype in dtypes:
    cases = []
    # [Co, N, L] -> [N, Co, L], the convolution output's permute, with inner
    # runs of 1 to 17 elements and long ones (aligned for 4, 8 and 16 bytes)
    for L in [1, 2, 3, 4, 6, 8, 12, 16, 17, 49, 196, 784, 3136]:
        cases.append((make((5, 3, L), dtype), lambda t: t.permute(1, 0, 2)))
    # views: an odd start, odd and even outer strides, slices of the inner dim
    x = make((6, 7, 40), dtype)
    cases += [
        (x, lambda t: t[:, 1:, :]),
        (x, lambda t: t[:, :, 1:33]),
        (x, lambda t: t[:, :, 8:24]),
        (x, lambda t: t[1:5, ::2, 16:]),
        (x, lambda t: t.permute(1, 0, 2)[:, :, 2:]),
        (x.flatten()[1:1 + 6 * 7 * 32].view(6, 7, 32), lambda t: t.permute(1, 0, 2)),
        (make((8, 64, 58, 58), dtype), lambda t: t[:, :, 1:57, 1:57]),
        # 5 to 8 dims (copy8.slang)
        (make((2, 3, 4, 5, 8), dtype), lambda t: t.permute(3, 1, 2, 0, 4)),
        (make((2, 3, 2, 3, 2, 3, 16), dtype), lambda t: t.permute(5, 3, 1, 4, 2, 0, 6)),
        (make((2, 3, 2, 3, 2, 3, 17), dtype), lambda t: t.permute(5, 3, 1, 4, 2, 0, 6)[..., 1:]),
    ]
    for i, (c, f) in enumerate(cases):
        want = f(c).contiguous()
        got = f(c.to("vk")).contiguous().cpu()
        assert torch.equal(bits(got), bits(want)), (dtype, i)
        # into a strided destination too (copy_ into a permuted view)
        out = torch.zeros(want.shape[::-1], dtype=dtype, device="vk").permute(*range(want.dim() - 1, -1, -1))
        out.copy_(f(c.to("vk")))
        assert torch.equal(bits(out.cpu()), bits(want)), (dtype, i, "into a view")
        # fills of the same views, in place in the source (a value whose bytes differ)
        value = True if dtype == torch.bool else 77 if not dtype.is_floating_point else -1.375
        for fill in (lambda t: t.fill_(value), lambda t: t.zero_()):
            want, got = c.clone(), c.to("vk")
            fill(f(want)); fill(f(got))
            assert torch.equal(bits(got.cpu()), bits(want)), (dtype, i, "fill")
# the permute in the convolution's shape moves 16 bytes at a time
y = make((64, 8, 3136), dtypes[0]).to("vk")
sys.stderr.write("MARK\n"); sys.stderr.flush()
y.permute(1, 0, 2).contiguous(); tv.synchronize()
print("ok")
"""


@pytest.mark.parametrize("wide", ["1", "0"])
def test_strided_copies_move_wide_elements(wide):
    # Strided copies and fills of 1-, 2- and 4-byte elements whose innermost
    # dim is contiguous in every operand move it as 4-, 8- or 16-byte elements
    # where its length, the addresses and every outer stride allow (M269;
    # TORCH_VK_MOVE_WIDE=0 turns it off): the same bytes as the CPU's
    dtypes = ["bool", "uint8", "int8", "int16", "float32", "int32"]
    if tv._native.capabilities() & _HALF16[torch.bfloat16]:
        dtypes.insert(0, "bfloat16")
    if tv._native.capabilities() & _HALF16[torch.float16]:
        dtypes.insert(1, "float16")
    out = subprocess.run([sys.executable, "-c", WIDE_COPY_SCRIPT, *dtypes], capture_output=True, text=True,
                         env=dict(os.environ, TORCH_VK_MOVE_WIDE=wide, TORCH_VK_TRACE="1"), timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-2000:] + out.stderr[-3000:]
    last = out.stderr.split("MARK\n")[-1]
    moves = [line.split()[1] for line in last.splitlines() if line.startswith("[torch_vulkan]")]
    size = 2 if dtypes[0] in ("bfloat16", "float16") else 1
    assert moves == (["move_b16"] if wide == "1" else [f"move_b{size}"]), moves

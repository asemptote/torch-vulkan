"""Reductions and scans on "vk" vs the CPU."""

import contextlib
import itertools
import math
import os
import subprocess
import sys

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, NUMERIC, WIDE, check, make, make_complex, on_gpu


_HALF16 = {torch.float16: 4, torch.bfloat16: 2}  # (capability bits: 4 float16, 2 int16 storage)


def red_tol(dtype, n=1000):
    """float32 sums are compared with a tolerance that grows with the length."""
    # Both the GPU and the CPU round; their difference grows like sqrt(n).
    return dict(rtol=1e-5, atol=max(1e-5, 1e-6 * n**0.5)) if dtype == torch.float32 else {}


DIM_CASES = [(None, False), ((0,), False), ((1,), True), ((0, 2), False), ((-1,), True), ((0, 1, 2), False)]


@pytest.mark.parametrize("dims,keepdim", DIM_CASES)
@pytest.mark.parametrize("dtype", NUMERIC + [torch.bool])
def test_sum(dtype, dims, keepdim):
    x = make((7, 33, 5), dtype)
    with on_gpu():
        got = x.to("vk").sum() if dims is None else x.to("vk").sum(dims, keepdim=keepdim)
    want = x.sum() if dims is None else x.sum(dims, keepdim=keepdim)
    assert got.dtype == want.dtype
    check(got, want, **red_tol(dtype))


@pytest.mark.float64
def test_large_and_noncontiguous_sums():
    x = torch.randn(1 << 22, dtype=torch.float64)
    with on_gpu():
        got64 = x.to("vk").sum()  # multi-pass: 4M elements
        got32 = x.float().to("vk").sum()
    check(got64, x.sum(), rtol=1e-12, atol=1e-9)
    check(got32, x.sum().float(), rtol=1e-4, atol=1e-2)
    y = make((40, 50, 60), torch.float64).permute(2, 0, 1)[:, ::2]
    with on_gpu():
        got = y.to("vk").sum((0, 2))
    check(got, y.sum((0, 2)))
    with on_gpu():
        got = y.to("vk").sum(1)
    check(got, y.sum(1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mean_var_std(dtype):
    x = make((9, 70, 3), dtype)
    v = x.to("vk")
    with on_gpu():
        results = [v.mean(), v.mean(1), v.var(), v.var(1, correction=0), v.std((0, 2), keepdim=True), v.std(1)]
    expected = [x.mean(), x.mean(1), x.var(), x.var(1, correction=0), x.std((0, 2), keepdim=True), x.std(1)]
    for got, want in zip(results, expected):
        check(got, want, **red_tol(dtype))


@pytest.mark.parametrize("dtype", NUMERIC)
def test_prod_amax_amin_max_min(dtype):
    x = make((6, 7, 8), dtype)
    if not dtype.is_floating_point:
        x = x % 3 - 1  # keep integer products small
    v = x.to("vk")
    with on_gpu():
        results = [v.prod(1), v.prod(), v.amax(), v.amax((0, 2)), v.amin(1, keepdim=True), v.max(), v.min()]
    expected = [x.prod(1), x.prod(), x.amax(), x.amax((0, 2)), x.amin(1, keepdim=True), x.max(), x.min()]
    for got, want in zip(results, expected):
        assert got.dtype == want.dtype
        check(got, want, **red_tol(dtype))


@pytest.mark.parametrize("dtype", NUMERIC)
def test_max_dim_and_argmax_with_ties(dtype):
    x = (make((5, 300, 4), dtype) % 4) if not dtype.is_floating_point else make((5, 300, 4), dtype).round()
    v = x.to("vk")
    with on_gpu():
        mv, mi = v.max(1)
        nv, ni = v.min(2, keepdim=True)
        am, an, af = v.argmax(1), v.argmin(0), v.argmax()
    wmv, wmi = x.max(1)
    wnv, wni = x.min(2, keepdim=True)
    check(mv, wmv)
    check(mi, wmi)  # ties resolve to the first index, as on the CPU
    check(nv, wnv)
    check(ni, wni)
    check(am, x.argmax(1))
    check(an, x.argmin(0))
    check(af, x.argmax())



@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("shape,dim", [((300, 4096), 0), ((2, 1000, 300), 1), ((5000, 256), 0), ((40, 512), 0)])
def test_column_argmax_per_thread_mode(dtype, shape, dim):
    # max, min, argmax and argmin over a strided dim with many adjacent
    # outputs: one thread per (output, chunk), adjacent threads on adjacent
    # columns, the chunks' partials then reduced by index, so ties and NaN
    # still resolve to the first index across chunks.
    if dtype in _HALF16 and not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip(f"no {dtype} storage")
    x = make(shape, torch.float32).mul(2).round()
    if dtype.is_floating_point:
        x.view(-1)[::173] = float("nan")
    x = x.to(dtype)
    v = x.to("vk")
    with on_gpu():
        mv, mi = v.max(dim)
        nv, ni = v.min(dim)
        am, an = v.argmax(dim), v.argmin(dim)
    wmv, wmi = x.max(dim)
    wnv, wni = x.min(dim)
    torch.testing.assert_close(mv.cpu(), wmv, equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(nv.cpu(), wnv, equal_nan=True, rtol=0, atol=0)
    assert torch.equal(mi.cpu(), wmi) and torch.equal(ni.cpu(), wni)
    assert torch.equal(am.cpu(), x.argmax(dim)) and torch.equal(an.cpu(), x.argmin(dim))

def test_nan_propagation_in_max():
    x = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, 6.0]])
    v = x.to("vk")
    with on_gpu():
        results = [v.max(), v.amax(1), v.argmax(1), v.max(1).values, v.max(1).indices]
    for got, want in zip(results, [x.max(), x.amax(1), x.argmax(1), x.max(1).values, x.max(1).indices]):
        torch.testing.assert_close(got.cpu(), want, equal_nan=True)


@pytest.mark.parametrize("ord", [1, 2, float("inf"), float("-inf")])
def test_vector_norm(ord):
    x = make((30, 40), WIDE)
    v = x.to("vk")
    with on_gpu():
        got_all, got_dim = torch.linalg.vector_norm(v, ord), torch.linalg.vector_norm(v, ord, dim=1)
    check(got_all, torch.linalg.vector_norm(x, ord))
    check(got_dim, torch.linalg.vector_norm(x, ord, dim=1))


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.int64])
def test_any_all(dtype):
    x = make((4, 50), dtype)
    x[1] = 0
    v = x.to("vk")
    with on_gpu():
        results = [v.any(), v.all(), v.any(1), v.all(1)]
    for got, want in zip(results, [x.any(), x.all(), x.any(1), x.all(1)]):
        check(got, want)


@pytest.mark.parametrize("dtype", NUMERIC)
@pytest.mark.parametrize("shape,dim", [((5000,), 0), ((3, 2500), 1), ((70, 6), 0), ((4, 3, 1100), -1), ((4, 3, 1100), 1)])
def test_cumsum(dtype, shape, dim):
    x = make(shape, dtype)
    with on_gpu():
        got = x.to("vk").cumsum(dim)
    want = x.cumsum(dim)
    assert got.dtype == want.dtype  # int32 -> int64, as on the CPU
    check(got, want, **red_tol(dtype, x.size(dim)))



@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,dim", [((5000,), 0), ((3, 2500), 1), ((70, 6), 0), ((4, 3, 1100), 1)])
def test_16bit_cumsum_and_cumprod_read_their_input_as_it_is(dtype, shape, dim):
    # cumsum and cumprod read float16 and bfloat16 as they are (scan.slang's
    # 16-bit variants, #161), accumulating in float32: the bits of the
    # widening route they replace, in fewer launches.
    x = make(shape, torch.float32).to(dtype)
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip(f"no {dtype} storage")
    v = x.to("vk")
    p = (1 + x.float() / 64).to(dtype).to("vk")  # products that stay finite
    with on_gpu():
        before = tv._native.dispatch_count()
        s = v.cumsum(dim)
        launches = tv._native.dispatch_count() - before
        c = p.cumprod(dim)
        ws = v.float().cumsum(dim).to(dtype)
        wc = p.float().cumprod(dim).to(dtype)
    assert s.dtype == dtype and c.dtype == dtype
    assert torch.equal(s.cpu(), ws.cpu()) and torch.equal(c.cpu(), wc.cpu())
    check(s, x.cumsum(dim), **red_tol(dtype, x.size(dim)))
    if x.size(dim) <= 1024:  # one chunk: the scan and the copy into out
        assert launches <= 2

@pytest.mark.float64
def test_cumprod():
    x = 1 + 0.001 * make((4, 3000), torch.float64)
    with on_gpu():
        got = x.to("vk").cumprod(1)
    check(got, x.cumprod(1))
    i = make((50, 6), torch.int64) % 3 - 1
    with on_gpu():
        got_i = i.to("vk").cumprod(0)
    check(got_i, i.cumprod(0))


def test_empty_reductions():
    e = torch.empty(0, 3, device="vk")
    check(e.sum(0), torch.zeros(3))
    check(e.sum(), torch.tensor(0.0))
    assert e.mean().cpu().isnan()
    check(e.prod(0), torch.ones(3))
    with pytest.raises(RuntimeError):
        e.max()
    with pytest.raises((RuntimeError, IndexError)):  # IndexError on the CPU too
        e.argmax(0)


@pytest.mark.parametrize("dtype", NUMERIC)
def test_column_reductions_per_thread_mode(dtype):
    # Many adjacent outputs with a strided reduced dim: the thread-per-output path.
    x = make((3000, 300), dtype)
    if not dtype.is_floating_point:
        x = x % 5 - 2
    v = x.to("vk")
    with on_gpu():
        results = [v.sum(0), v.amax(0), v.amin(0, keepdim=True), v.any(0), v.prod(0) if not dtype.is_floating_point else v.mean(0)]
    expected = [x.sum(0), x.amax(0), x.amin(0, keepdim=True), x.any(0), x.prod(0) if not dtype.is_floating_point else x.mean(0)]
    for got, want in zip(results, expected):
        check(got, want, **red_tol(dtype, 3000))
    if dtype.is_floating_point:
        with on_gpu():
            got = v.var(0)
        check(got, x.var(0), **red_tol(dtype, 3000))


def _views():
    # (name, CPU tensor, the dims to reduce): reductions over 2 to 4 dims
    # that don't merge into one (reduce.slang's Walk, #293), on each of the
    # three paths: a workgroup per output (the NCHW per-channel sum), a few
    # threads per output (many short outputs), a thread per output and
    # chunk (adjacent outputs, strided reduced dims: channels-last).
    # Odd sizes, so every digit of the walk carries.
    torch.manual_seed(0)
    a = torch.randn(9, 37, 23, 21)  # (N H W = 4347: past 4096, the column path's least)
    b = torch.randn(3, 5, 7, 11, 13)
    return [
        ("nchw (0,2,3)", a, (0, 2, 3)),
        ("nchw (0,3)", a, (0, 3)),
        ("cl (0,2,3)", a.contiguous(memory_format=torch.channels_last), (0, 2, 3)),
        ("cl slice (0,2,3)", a.contiguous(memory_format=torch.channels_last)[:, :, ::2], (0, 2, 3)),
        ("cl wide (0,2,3)", torch.randn(3, 300, 9, 7).contiguous(memory_format=torch.channels_last), (0, 2, 3)),
        ("4 dims", b[..., ::2], (0, 1, 2, 4)),
        ("4 dims, last kept", b[:, ::2], (0, 1, 2, 3)),
        ("cl 3 channels", torch.randn(64, 3, 9, 9).contiguous(memory_format=torch.channels_last), (0, 2, 3)),
        ("20 columns", torch.randn(6000, 20), (0,)),
        ("short rows, 2 dims", torch.randn(777, 6, 5).permute(1, 0, 2), (0, 2)),
        ("3 of 5, permuted", b.permute(4, 2, 0, 3, 1), (0, 2, 4)),
    ]


@pytest.mark.parametrize("case", range(11))
def test_sums_over_dims_that_dont_merge(case):
    # against float64: (float32 sums in another order only differ by rounding)
    name, x, dims = _views()[case]
    v = x.to("vk")
    with on_gpu():
        got = [v.sum(dims), v.amax(dims), v.mean(dims), v.var(dims), torch.linalg.vector_norm(v, dim=dims),
               v.to(torch.bfloat16).sum(dims), (v > 0).sum(dims)]
    x64 = x.double()
    n = x.numel() // got[0].numel()
    want = [x64.sum(dims), x64.amax(dims), x64.mean(dims), x64.var(dims), torch.linalg.vector_norm(x64, dim=dims),
            x.to(torch.bfloat16).double().sum(dims), (x > 0).sum(dims)]
    # float32 sums: within ~80 eps of the sum of |x| (a chunk of 64 summed
    # in turn, then a tree), far below a wrong or missed element's effect
    eps = torch.finfo(torch.float32).eps
    absum = x64.abs().sum(dims)
    bounds = [80 * eps * absum, 0 * absum, 80 * eps * absum / n, 200 * eps * want[3].clamp_min(1),
              80 * eps * want[4], 80 * eps * absum + want[5].abs() * 2 ** -8]
    for i, (g, w) in enumerate(zip(got, want)):
        if i == 6:
            assert torch.equal(g.cpu(), w), name
            continue
        err = (g.cpu().double() - w).abs()
        assert (err <= bounds[i]).all(), (name, i, err.max().item(), bounds[i].min().item())


def test_column_sums_with_few_columns_switched():
    # the test above with a thread per output and chunk for every count of
    # adjacent outputs (TORCH_VK_REDUCE_COLS=1), in a subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_sums_over_dims_that_dont_merge or test_column_reductions_per_thread_mode"],
                         env=dict(os.environ, TORCH_VK_REDUCE_COLS="1"), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.bool])
@pytest.mark.parametrize("n", [1, 5, 33, 49, 100, 196, 500, 1023])
def test_short_rows_a_few_threads_each(dtype, n):
    # Many outputs of up to ~1000 elements each: reduce.slang's ROW_LANES
    # mode, about 4 elements a thread (M117). Outputs that end mid-workgroup,
    # rows read in place, strided (a channels-last mean over H, W) and over
    # two dims, and every op.
    rows = 777
    x = make((rows, n), dtype)
    if dtype == torch.int64:
        x = x % 5 - 2
    v = x.to("vk")
    floats = dtype.is_floating_point
    with on_gpu():
        got = [v.sum(1), v.amax(1), v.amin(1, keepdim=True), v.any(1), v.all(1), v[::2].sum(-1)]
        if floats:
            got += [v.mean(1), v.var(1), v.std(1), torch.linalg.vector_norm(v, dim=1), v.abs().amax(1)]
        else:
            got += [v.prod(1)]
    want = [x.sum(1), x.amax(1), x.amin(1, keepdim=True), x.any(1), x.all(1), x[::2].sum(-1)]
    if floats:
        xf = x.float()
        want += [xf.mean(1).to(dtype), xf.var(1).to(dtype), xf.std(1).to(dtype),
                 torch.linalg.vector_norm(xf, dim=1).to(dtype), x.abs().amax(1)]
    else:
        want += [x.prod(1)]
    tol = red_tol(dtype, n) if dtype != torch.bfloat16 else dict(rtol=1e-2, atol=1e-2)
    for i, (g, w) in enumerate(zip(got, want)):
        if dtype == torch.bfloat16 and i in (0, 5):  # (the CPU sums bfloat16 in bfloat16 steps)
            w = x.float().sum(1).to(dtype) if i == 0 else x[::2].float().sum(-1).to(dtype)
        if n == 1 and i in (7, 8):  # (var of one element: NaN either way)
            assert g.isnan().all() and w.isnan().all()
            continue
        check(g, w, **tol)
    if floats:
        # a channels-last [N, C, H, W]'s mean over H and W, and a sum over two dims
        y = make((8, 64, 7, 7), dtype).contiguous(memory_format=torch.channels_last)
        with on_gpu():
            got = [y.to("vk").mean((-2, -1)), y.to("vk").contiguous().sum((0, 2))]
        check(got[0], y.float().mean((-2, -1)).to(dtype), **tol)
        check(got[1], y.float().sum((0, 2)).to(dtype), **(tol if dtype != torch.bfloat16 else dict(rtol=2e-2, atol=5e-2)))


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("shape,dim", [((777, 49), 1), ((5, 300, 4), 1), ((3000, 300), 0), ((2, 70000), 1)])
def test_16bit_reductions_write_their_16bit_result(dtype, shape, dim):
    # A 16-bit reduction's 16-bit result is written by the reduction itself
    # (reduce.slang's OUT16), not as float32 then narrowed: one launch for
    # sum, mean, amax and vector norms, two for var and std (the mean first);
    # a reduction in several passes writes its last as 16-bit too, reading
    # the float32 partials (M117, M172). Values as the CPU's float32
    # reduction rounded once.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage")
    x = make(shape, torch.float32, 5).to(dtype)
    v = x.to("vk")
    xf = x.float()
    passes = 2 if shape in ((2, 70000), (3000, 300)) else 1  # (column sums of 3000 in chunks)
    for name, fn, base in [("sum", lambda t: t.sum(dim), 1), ("mean", lambda t: t.mean(dim), 1),
                           ("amax", lambda t: t.amax(dim), 1), ("norm", lambda t: torch.linalg.vector_norm(t, dim=dim), 1),
                           ("var", lambda t: t.var(dim), 2), ("std", lambda t: t.std(dim), 2)]:
        before = tv._native.dispatch_count()
        got = fn(v)
        n = tv._native.dispatch_count() - before
        assert got.dtype == dtype
        want = fn(xf).to(dtype)
        torch.testing.assert_close(got.cpu(), want, rtol=8e-3 if dtype == torch.bfloat16 else 1e-3, atol=1e-3)
        limit = base * passes
        assert n <= limit, (name, n)


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_multipass_reductions_bits(dtype):
    # The last pass of a 16-bit reduction in several passes runs the 16-bit
    # kernel on the float32 partials and rounds once (M172): the bits of the
    # float32 reduction of the widened tensor, rounded, without its narrowing
    # copy. Column sums (a Linear's bias gradient), long rows, and a mean.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage")
    g = torch.Generator().manual_seed(7)
    for shape, fn in [((4096, 256), lambda t: t.sum(0)), ((3000, 300), lambda t: t.sum(0)),
                      ((2, 70000), lambda t: t.sum(1)), ((2, 70000), lambda t: t.mean(1)),
                      ((8192, 64), lambda t: t.amax(0)), ((2, 70000), lambda t: torch.linalg.vector_norm(t, dim=1))]:
        x = (torch.randn(shape, generator=g) * 4).to(dtype).to("vk")
        fn(x)
        before = tv._native.dispatch_count()
        got = fn(x)
        n16 = tv._native.dispatch_count() - before
        xf = x.float()
        before = tv._native.dispatch_count()
        want = fn(xf)
        n32 = tv._native.dispatch_count() - before
        assert got.dtype == dtype
        assert torch.equal(got.cpu().view(torch.int16), want.to(dtype).cpu().view(torch.int16)), shape
        assert n16 <= n32, (shape, n16, n32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,dim", [((5, 300, 4), 1), ((7, 1000), 1), ((1000, 7), 0), ((3, 4, 5), 2)])
def test_16bit_max_and_argmax_read_their_input_as_it_is(dtype, shape, dim):
    # max/min/argmax/argmin along a dimension read float16 and bfloat16 in
    # one argreduce launch (its 16-bit variants), with no widening copy first,
    # and agree with the CPU on ties, NaN and infinities.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip(f"no {dtype} storage")
    x = make(shape, torch.float32).mul(3).round().to(dtype)
    flat = x.view(-1)
    flat[::37] = float("nan")
    flat[5::41] = float("inf")
    flat[9::43] = -float("inf")
    for t in (x, x.transpose(0, -1)):  # contiguous and strided
        d = dim if t is x else (len(shape) - 1 - dim if dim in (0, len(shape) - 1) else dim)
        v = t.to("vk")
        with on_gpu():
            before = tv._native.dispatch_count()
            mv, mi = v.max(d)
            launches = tv._native.dispatch_count() - before
            nv, ni = v.min(d, keepdim=True)
            am, an = v.argmax(d), v.argmin(d)
        wmv, wmi = t.max(d)
        wnv, wni = t.min(d, keepdim=True)
        assert mv.dtype == dtype and nv.dtype == dtype
        torch.testing.assert_close(mv.cpu(), wmv, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(nv.cpu(), wnv, equal_nan=True, rtol=0, atol=0)
        assert torch.equal(mi.cpu(), wmi) and torch.equal(ni.cpu(), wni)
        assert torch.equal(am.cpu(), t.argmax(d)) and torch.equal(an.cpu(), t.argmin(d))
        if t is x:
            assert launches == 1  # one argreduce, writing both outputs (M73); widening and the stores made four


def test_reductions_write_their_result_in_place():
    # A reduction with one pass writes its result into the output itself
    # (direct_out): one launch, no copy; outputs it cannot use (a dtype that
    # differs, a strided out, out overlapping the input) still get a copy.
    x = make((32, 1000), torch.float32)
    v = x.to("vk")
    with on_gpu():
        for f in (lambda t: t.sum(1), lambda t: t.mean(0), lambda t: t.amax(1), lambda t: t.argmax(1),
                  lambda t: t.max(1), lambda t: t.var(1)):
            f(v)
            before = tv._native.dispatch_count()
            got = f(v)
            assert tv._native.dispatch_count() - before <= 2  # (var: its mean, then the sum)
            want = f(x)
            for g, w in zip(got if isinstance(got, tuple) else (got,), want if isinstance(want, tuple) else (want,)):
                check(g, w, rtol=1e-5, atol=1e-5)
        out = torch.empty(64, device="vk")[::2]  # strided: a copy
        torch.sum(v, 1, out=out)
        check(out, x.sum(1), rtol=1e-5, atol=1e-5)
        z = v[:, :32].clone()
        torch.sum(z, 1, out=z[0])  # overlapping: a copy
    check(z[0], x[:, :32].sum(1), rtol=1e-5, atol=1e-5)
    with on_gpu():
        before = tv._native.dispatch_count()
        v.sum(1)
        assert tv._native.dispatch_count() - before == 1
        before = tv._native.dispatch_count()
        v.max(1)
        assert tv._native.dispatch_count() - before == 1


SCAN_DIRECT_SCRIPT = r"""
import hashlib, torch, torch_vulkan as tv
HALF = {torch.float16: 4, torch.bfloat16: 2}  # (capability bits, as _HALF16)
dtypes = [torch.float32, torch.int32, torch.int64, torch.bool]
dtypes += [torch.float64] if tv._native.capabilities() & 1 else []
dtypes += [d for d, b in HALF.items() if tv._native.capabilities() & b]
cases = [((5000,), 0), ((3, 2500), 1), ((3, 2500), 0), ((2500, 3), 0), ((70, 6), 0), ((4, 3, 1100), 1),
         ((4, 1, 7), 1), ((1, 5, 1), 0), ((1, 5, 1), 2), ((1, 5, 1), 1), ((4101, 17), 0), ((3, 1030, 40), 1),
         ((2, 2048, 33), 1), ((1100, 300), 0)]
g = torch.Generator().manual_seed(0)
def source(shape, dt, prod):
    if dt == torch.bool:
        return torch.randint(0, 2, shape, generator=g).bool()
    if dt.is_floating_point:
        x = torch.randn(shape, generator=g)
        return (1 + x / 64 if prod else x).to(dt)
    return torch.randint(-1, 2, shape, generator=g).to(dt) if prod else torch.randint(-50, 50, shape, generator=g).to(dt)
def digest(t):
    return hashlib.sha1(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
for dt in dtypes:
    for shape, dim in cases:
        for prod in (False, True):
            v = source(shape, dt, prod).to("vk")
            f = (lambda a, d: a.cumprod(d)) if prod else (lambda a, d: a.cumsum(d))
            views = {"contiguous": v}
            if v.dim() >= 2:  # non-contiguous inputs: transposed, and every other element of the last dim
                views["transposed"] = v.transpose(0, -1).contiguous().transpose(0, -1)
                views["strided"] = torch.cat([v, v], -1)[..., ::2]
            for name, a in views.items():
                r = f(a, dim)
                o = torch.empty(a.shape, dtype=r.dtype, device="vk").transpose(0, -1).contiguous().transpose(0, -1)
                torch.cumprod(a, dim, out=o) if prod else torch.cumsum(a, dim, out=o)
                print(dt, shape, dim, "prod" if prod else "sum", name, digest(r), digest(o))
            if dt == torch.float32:
                w = v.clone()
                w.cumprod_(dim) if prod else w.cumsum_(dim)  # (in place: out overlaps the input)
                print(dt, shape, dim, "prod" if prod else "sum", "in place", digest(w))
                print(dt, shape, dim, "prod" if prod else "sum", "to float64" if tv._native.capabilities() & 1 else "",
                      digest(v.cumsum(dim, dtype=torch.float64)) if tv._native.capabilities() & 1 else "")
        if dt.is_floating_point:  # cummax and cummin: ties, NaNs and infinities among the values
            x = (torch.randint(-3, 4, shape, generator=g).float() / 2).to(dt)
            x.view(-1)[::7] = float("nan")
            x.view(-1)[3::11] = float("inf")
            x.view(-1)[5::13] = -float("inf")
            v = x.to("vk")
            for a in [v] + ([v.transpose(0, -1)] if v.dim() >= 2 else []):
                for f in (torch.cummax, torch.cummin):
                    r = f(a, dim)
                    print(dt, shape, dim, f.__name__, digest(r.values), digest(r.indices))
"""


def test_direct_scans_give_the_buffered_routes_bits():
    # cumsum and cumprod write their output directly (M268): along the
    # innermost dim by scan.slang's FINAL, along another dim of a contiguous
    # tensor by colscan.slang, scan.slang's arithmetic in the same order. The
    # same bits as the route through a float32 (int64) buffer and a copy
    # (TORCH_VK_SCAN_DIRECT=0), for every dtype, dims of length 1, several
    # chunks, non-contiguous inputs and outputs, and in place. And cummax and
    # cummin of float16 and bfloat16, read as they are by cumbest.slang's
    # 16-bit variants: the bits of the float32 route between casts.
    runs = []
    for flag in ("0", "1"):
        out = subprocess.run([sys.executable, "-c", SCAN_DIRECT_SCRIPT], env=dict(os.environ, TORCH_VK_SCAN_DIRECT=flag),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
        runs.append(out.stdout.splitlines())
    assert len(runs[0]) > 100 and len(runs[0]) == len(runs[1])
    for a, b in zip(*runs):
        assert a == b, (a, b)


def test_direct_scans_launch_no_copy():
    # Along the last dim: scan.slang alone; along another (contiguous): colscan.slang alone.
    for shape, dim, kernel in [((8, 3000), 1, "scan_f32"), ((3000, 8), 0, "colscan_f32"), ((4, 100, 5), 1, "colscan_f32")]:
        out = subprocess.run([sys.executable, "-c", f"import torch, torch_vulkan as tv\n"
                              f"x = torch.randn({shape}).to('vk'); tv.synchronize()\n"
                              f"import sys; print('GO', file=sys.stderr, flush=True)\n"
                              f"x.cumsum({dim}); tv.synchronize()"],
                             env=dict(os.environ, TORCH_VK_TRACE="1"), capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-3000:]
        launches = [l.split()[1] for l in out.stderr.split("GO", 1)[1].splitlines() if l.startswith("[torch_vulkan]")]
        assert kernel in launches and set(launches) <= {kernel, "scan_f32"}, launches  # (scan_f32: the chunk totals)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_16bit_cummax_reads_its_input_as_it_is(dtype):
    # cumbest.slang's 16-bit variants: no casts around the scan (M268)
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip(f"no {dtype} storage")
    label = {torch.float16: "f16", torch.bfloat16: "bf16"}[dtype]
    out = subprocess.run([sys.executable, "-c", f"import sys, torch, torch_vulkan as tv\n"
                          f"x = torch.randn(64, 3000).to(torch.{str(dtype)[6:]}).to('vk'); tv.synchronize()\n"
                          f"print('GO', file=sys.stderr, flush=True)\n"
                          f"x.cummax(1); tv.synchronize()"],
                         env=dict(os.environ, TORCH_VK_TRACE="1"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    launches = [l.split()[1] for l in out.stderr.split("GO", 1)[1].splitlines() if l.startswith("[torch_vulkan]")]
    assert f"cumbest_{label}" in launches and not any(k.startswith("cast") for k in launches), launches

"""Data movement and indexing on "vk" vs the CPU (M9)."""

import itertools

import pytest
import torch
import torch.nn.functional as F

from _util import ALL, ARM32, COMPLEX, FLOATS, NUMERIC, check, make, make_complex, on_gpu

import torch_vulkan as tv

SMALL = [torch.uint8, torch.int8, torch.int16, torch.float16, torch.bfloat16]
EVERY = ALL + COMPLEX + SMALL


def sample(shape, dtype, seed=0):
    if dtype in COMPLEX:
        return make_complex(shape, dtype, seed)
    if dtype in SMALL:
        return make(shape, torch.float32, seed).mul(20).to(dtype)
    return make(shape, dtype, seed)


@pytest.mark.parametrize("src,dst", list(itertools.product(ALL + SMALL, ALL + SMALL)))
def test_casts_small_dtypes(src, dst):
    x = sample((5, 7), src)
    with on_gpu():
        got = x.to("vk").to(dst)
    check(got, x.to(dst))


@pytest.mark.parametrize("dtype", EVERY)
def test_strided_copy_and_fill(dtype):
    x = sample((6, 8), dtype)
    v = x.to("vk")
    with on_gpu():
        t = v.t().contiguous()
        v[::2, 1::3] = v[1::2, ::3].clone()
        v[:, 0].fill_(1)
    check(t, x.t().contiguous())
    x[::2, 1::3] = x[1::2, ::3].clone()
    x[:, 0].fill_(1)
    check(v, x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.complex64, torch.float16])
def test_index_select_gather_take(dtype):
    x = sample((5, 6, 4), dtype)
    idx = torch.tensor([4, 0, 3, 2, 2])
    idx2 = torch.tensor([3, 0, 1])
    g = torch.randint(0, 6, (5, 3, 4))
    t = torch.tensor([[0, -1], [7, 100]])
    v = x.to("vk")
    with on_gpu():
        got = [v.index_select(0, idx.to("vk")), v.index_select(2, idx2.to("vk")), torch.gather(v, 1, g.to("vk")),
               v.transpose(0, 2).take(t.to("vk"))]
    want = [x.index_select(0, idx), x.index_select(2, idx2), torch.gather(x, 1, g), x.transpose(0, 2).take(t)]
    for a, b in zip(got, want):
        check(a, b)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int32, torch.bool])
def test_advanced_indexing(dtype):
    x = sample((5, 6, 7), dtype)
    v = x.to("vk")
    i0, i2 = torch.tensor([[0, 4], [3, -2]]), torch.tensor([1, 6])
    mask = make((5, 6), torch.float32) > 0
    cases = [
        lambda t, d: t[d(i0)],
        lambda t, d: t[:, d(i0)],
        lambda t, d: t[d(i0), :, d(i2)],  # non-adjacent: indexed dims go first
        lambda t, d: t[d(mask)],
        lambda t, d: t[1:4, d(torch.tensor([0, 5])), ::2],
        lambda t, d: t[d(torch.tensor([True, False, True, True, False]))],
    ]
    for case in cases:
        with on_gpu():
            got = case(v, lambda i: i.to("vk"))
        check(got, case(x, lambda i: i))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.complex128])
def test_index_put(dtype):
    x = sample((5, 6), dtype)
    vals = sample((2, 6), dtype, 3)
    v = x.to("vk")
    with on_gpu():
        v[torch.tensor([3, 0]).to("vk")] = vals.to("vk")
        v[:, torch.tensor([1, -1]).to("vk")] = sample((), dtype, 4).to("vk")
        v[v.real > 0.5 if dtype.is_complex else v > 0.5] = 0
    x[torch.tensor([3, 0])] = vals
    x[:, torch.tensor([1, -1])] = sample((), dtype, 4)
    x[x.real > 0.5 if dtype.is_complex else x > 0.5] = 0
    check(v, x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_scatter_index_copy_fill_put(dtype):
    x = sample((4, 5), dtype)
    src = sample((4, 5), dtype, 2)
    perm = torch.stack([torch.randperm(5) for _ in range(3)])  # unique per row: deterministic
    v = x.to("vk")
    with on_gpu():
        got = [
            torch.scatter(v, 1, perm.to("vk"), src.to("vk")),
            torch.scatter(v, 1, perm[:, :2].to("vk"), 7),
            v.index_copy(0, torch.tensor([3, 1]).to("vk"), src[:2].to("vk")),
            v.clone().index_fill_(1, torch.tensor([0, -1]).to("vk"), -2),
            v.t().clone().put_(torch.tensor([0, 19, -3]).to("vk"), src[0, :3].to("vk")),
        ]
    want = [
        torch.scatter(x, 1, perm, src),
        torch.scatter(x, 1, perm[:, :2], 7),
        x.index_copy(0, torch.tensor([3, 1]), src[:2]),
        x.clone().index_fill_(1, torch.tensor([0, -1]), -2),
        x.t().clone().put_(torch.tensor([0, 19, -3]), src[0, :3]),
    ]
    for a, b in zip(got, want):
        check(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.float16])
def test_scatter_expanded_index(dtype):
    # an index expanded along other dims than the scattered one (grid_sampler's
    # double backward, #113): its distinct rows sorted once, the expanded dims
    # as the width; an index smaller than out, several expanded dims, every
    # reduction
    g = torch.Generator().manual_seed(3)
    out = sample((3, 4, 9, 2), dtype)
    src = sample((3, 5, 12, 2), dtype, 1)
    cases = [
        (2, torch.randint(0, 9, (3, 1, 12, 1), generator=g).expand(3, 4, 12, 2)),
        (2, torch.randint(0, 9, (2, 1, 7, 1), generator=g).expand(2, 3, 7, 2)),
        (0, torch.randint(0, 3, (3, 1, 1, 1), generator=g).expand(3, 4, 9, 2)[:, :, :8]),
        (1, torch.randint(0, 4, (1, 5, 1, 2), generator=g).expand(3, 5, 6, 2)),
    ]
    for dim, index in cases:
        v, vi, vs = out.to("vk"), index.to("vk"), src.to("vk")
        with on_gpu():
            got = [v.scatter_add(dim, vi, vs)] + [
                v.scatter_reduce(dim, vi, vs, reduce, include_self=include)
                for reduce in ("sum", "prod", "amax", "amin", "mean") for include in (True, False)]
        want = [out.scatter_add(dim, index, src)] + [
            out.scatter_reduce(dim, index, src, reduce, include_self=include)
            for reduce in ("sum", "prod", "amax", "amin", "mean") for include in (True, False)]
        for a, b in zip(got, want):
            check(a, b, **({"rtol": 1e-2, "atol": 1e-2} if dtype == torch.float16 else {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_nonzero_masked(dtype):
    x = sample((4, 3, 5), dtype)
    mask = make((3, 5), torch.float32) > 0
    src = sample((60,), dtype, 5)
    v = x.to("vk")
    with on_gpu():
        got = [torch.nonzero(v), torch.argwhere(v), torch.masked_select(v, mask.to("vk")),
               v.clone().masked_scatter_(mask.to("vk"), src.to("vk")), torch.count_nonzero(v, dim=(0, 2)),
               torch.nonzero(v.flatten()), torch.nonzero(v, as_tuple=True)[1]]
    want = [torch.nonzero(x), torch.argwhere(x), torch.masked_select(x, mask), x.clone().masked_scatter_(mask, src),
            torch.count_nonzero(x, dim=(0, 2)), torch.nonzero(x.flatten()), torch.nonzero(x, as_tuple=True)[1]]
    for a, b in zip(got, want):
        check(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.complex64, torch.float16])
def test_cat_flip_roll(dtype):
    a, b, c = sample((3, 4), dtype), sample((2, 4), dtype, 1), sample((3, 2), dtype, 2)
    va, vb, vc = a.to("vk"), b.to("vk"), c.to("vk")
    with on_gpu():
        got = [torch.cat([va, vb]), torch.cat([va, vc], 1), torch.stack([va, va.flip(0)]), va.flip(0, 1),
               va.t().flip(1), va.roll(1, 0), va.roll((-5, 2), (1, 0)), va.roll(3), torch.cat([va, va.new_empty(0)])]
    want = [torch.cat([a, b]), torch.cat([a, c], 1), torch.stack([a, a.flip(0)]), a.flip(0, 1), a.t().flip(1),
            a.roll(1, 0), a.roll((-5, 2), (1, 0)), a.roll(3), torch.cat([a, a.new_empty(0)])]
    for g, w in zip(got, want):
        check(g, w)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int16, torch.float32, torch.int64, torch.complex128])
def test_flip_many_dims(dtype):
    """flip as one strided copy with negated strides (#112): few dims and
    many (5 to 8 after merging: copy8; more: the host's loop), views with
    offsets and transposes, expanded (stride-0) dims, channels-last kept."""
    x = sample((3, 4, 2, 5, 3, 2, 2, 3), dtype)
    v = x.to("vk")
    w = sample((4, 3, 5, 6), dtype, 1)
    vw = w.to("vk")
    cases = [
        lambda t, u: t.flip(0),
        lambda t, u: t.flip(-1, 3, 1),
        lambda t, u: t.flip(*range(8)),
        lambda t, u: t[1:, :, :, 2:].flip(2, 3, 5),
        lambda t, u: t.permute(3, 0, 7, 1, 6, 2, 5, 4).flip(0, 2, 4),
        lambda t, u: t.reshape(3, 4, 2, 5, 3, 2, 2, 3, 1).flip(8, 7, 0),
        lambda t, u: t.reshape(3, 2, 2, 2, 5, 3, 2, 1, 2, 3).flip(1, 4, 9),  # (10 dims: past copy8)
        lambda t, u: u.flip(2, 3),
        lambda t, u: u[:, 1:2].expand(4, 3, 5, 6).flip(1, 2),
        lambda t, u: u.contiguous(memory_format=torch.channels_last).flip(1, 3),
        # (a channels-last weight transposed and flipped, as the transposed
        # convolution of an input gradient takes it: written in the
        # result's memory order, M118)
        lambda t, u: u.contiguous(memory_format=torch.channels_last).transpose(0, 1).flip(2, 3),
        lambda t, u: t.permute(7, 2, 0, 5, 1, 3, 6, 4).flip(1, 6),
        lambda t, u: u[..., ::2].flip(-1),
        lambda t, u: u[0, 0, 0, 0].flip(0),
        lambda t, u: u[:0].flip(1),
    ]
    for case in cases:
        with on_gpu():
            got = case(v, vw)
        want = case(x, w)
        check(got, want)
        assert got.stride() == want.stride()


@pytest.mark.parametrize("mode,dims", [("reflect", 1), ("reflect", 2), ("reflect", 3), ("replicate", 1),
                                       ("replicate", 2), ("replicate", 3)])
def test_padding(mode, dims):
    x = make((2, 3) + (5,) * dims, torch.float32)
    pad = (2, 1, 0, 3, 1, 1)[: 2 * dims]
    with on_gpu():
        got = F.pad(x.to("vk"), pad, mode=mode)
    check(got, F.pad(x, pad, mode=mode))


@pytest.mark.parametrize("mode", ["reflect", "replicate"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_padding_backward(mode, dtype):
    # shaders/padgrad.slang: each input element gathers the outputs that read
    # it, in the CPU's order, so the gradients are the CPU's bit for bit; one
    # launch; negative padding crops
    pads = {1: [(2, 3), (4, 0), (-1, 2), (0, 0)],
            2: [(2, 1, 0, 3), (1, 1, 4, 4), (-2, 1, 1, -1)],
            3: [(1, 2, 2, 1, 0, 3), (3, 0, -1, 1, 2, 2)]}
    for dims, cases in pads.items():
        for pad in cases:
            x = make((2, 3) + (5, 6, 7)[:dims], dtype)
            out = F.pad(x, pad, mode=mode)
            g = make(tuple(out.shape), dtype, 1)
            xg = x.clone().requires_grad_()
            F.pad(xg, pad, mode=mode).backward(g)
            vx = x.to("vk").requires_grad_()
            with on_gpu():
                vout = F.pad(vx, pad, mode=mode)
                before = tv._native.dispatch_count()
                vout.backward(g.to("vk"))
                n = tv._native.dispatch_count() - before
            assert torch.equal(vx.grad.cpu(), xg.grad), (dims, pad)
            assert n <= 2, n  # (the kernel, and accumulating into .grad)


def test_channel_shuffle():
    x = make((2, 6, 3, 2), torch.float32)
    with on_gpu():
        got = F.channel_shuffle(x.to("vk"), 3)
    check(got, F.channel_shuffle(x, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.int64, torch.float16, torch.uint8])
def test_sequences(dtype):
    if ARM32 and dtype == torch.float16:
        pytest.skip("a 32-bit Arm CPU's float16 linspace runs in native float16 arithmetic, x86's in float32")
    with on_gpu():
        got = [torch.arange(3, 50, 4, dtype=dtype, device="vk"), torch.arange(10, dtype=dtype, device="vk"),
               torch.linspace(-3, 40, 37, dtype=dtype, device="vk"), torch.eye(4, 6, dtype=dtype, device="vk")]
    want = [torch.arange(3, 50, 4, dtype=dtype), torch.arange(10, dtype=dtype),
            torch.linspace(-3, 40, 37, dtype=dtype), torch.eye(4, 6, dtype=dtype)]
    for g, w in zip(got, want):
        check(g, w)
    if dtype.is_floating_point:
        with on_gpu():
            got = [torch.arange(-1.5, 2.25, 0.25, dtype=dtype, device="vk"),
                   torch.logspace(-2, 2, 9, dtype=dtype, device="vk")]
        # float16: PyTorch rounds the exponents to half before pow; we round once.
        tol = dict(rtol=1e-2, atol=1e-3) if dtype == torch.float16 else {}
        check(got[0], torch.arange(-1.5, 2.25, 0.25, dtype=dtype))
        check(got[1], torch.logspace(-2, 2, 9, dtype=dtype), **tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_linspace_16_bit(dtype):
    # Bit for bit as the CPU (PyTorch 2.15 on: float32 step and arithmetic,
    # one rounding), over ranges whose elements land between 16-bit values.
    if ARM32:
        pytest.skip("not yet compared with a 32-bit Arm CPU's PyTorch 2.15")
    cases = [(-3, 40, 37), (0, 1, 1000), (-1, 1, 257), (0.1, 0.7, 333), (1000, -999, 4097),
             (-65504 if dtype == torch.float16 else -3e38, 7, 101), (2.5, 2.5, 9)]
    for start, end, steps in cases:
        with on_gpu():
            got = torch.linspace(start, end, steps, dtype=dtype, device="vk")
        want = torch.linspace(start, end, steps, dtype=dtype)
        assert torch.equal(got.cpu(), want), (start, end, steps)


def test_equal_isin():
    a = make((5, 4), torch.int64)
    b = a.clone()
    b[2, 1] += 1
    test = torch.tensor([3, -7, 11, 0])
    va = a.to("vk")
    with on_gpu():
        results = [torch.equal(va, a.to("vk")), torch.equal(va, b.to("vk")), torch.equal(va, va[:2])]
        isin = [torch.isin(va, test.to("vk")), torch.isin(va, test.to("vk"), invert=True)]
    assert results == [True, False, False]
    check(isin[0], torch.isin(a, test))
    check(isin[1], torch.isin(a, test, invert=True))


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_equal_unsigned(dtype):
    a = torch.tensor([[0, 1, 2 ** 15, 7], [3, 9, 65535, 2]]).to(dtype)
    b = a.clone()
    b[1, 2] = 4
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        results = [torch.equal(va, va.clone()), torch.equal(va, vb), torch.equal(va, va[:1]),
                   torch.equal(va[0, 0], va[0, 0].clone()), torch.equal(va.t(), va.t().contiguous())]
    assert results == [True, False, False, True, True]


def test_out_of_range_index_raises_on_sync():
    v = torch.arange(10.0).to("vk")
    with on_gpu():
        bad = v[torch.tensor([1, 10]).to("vk")]  # queued; checked when the host next waits
    with pytest.raises(IndexError, match="index out of range"):
        bad.cpu()
    with pytest.raises(IndexError):
        torch.gather(v, 0, torch.tensor([-11]).to("vk"))
        tv.synchronize()
    with pytest.raises(IndexError):  # gather and index_select take no negative indices, as on the CPU
        v.index_select(0, torch.tensor([-1]).to("vk")).cpu()
    check(v[torch.tensor([1, -1]).to("vk")], torch.tensor([1.0, 9.0]))  # the error is cleared


def test_nonzero_tiles_and_shapes():
    # nonzero by tiles of 4096 elements (M136): tile edges, sparse, dense,
    # empty and full masks, up to 8 dims, zeros of both signs and NaN, into
    # a strided out, and masked_select and boolean indexing through it
    g = torch.Generator().manual_seed(11)
    for shape in [(4095,), (4096,), (4097,), (12289,), (3, 5000), (2, 3, 4, 5, 6, 7, 2, 3), (70000,), ()]:
        for p in (0.0, 0.001, 0.5, 1.0):
            x = (torch.rand(shape, generator=g) < p).float() * torch.randn(shape, generator=g)
            if x.numel() > 2:
                x.view(-1)[:3] = torch.tensor([-0.0, float("nan"), 0.0])
            with on_gpu():
                got = [torch.nonzero(x.to("vk")), torch.masked_select(x.to("vk"), x.to("vk") > 0),
                       x.to("vk")[x.to("vk") != 0]]
            want = [torch.nonzero(x), torch.masked_select(x, x > 0), x[x != 0]]
            for a, b in zip(got, want):
                assert torch.equal(a.cpu(), b) or torch.allclose(a.cpu(), b, equal_nan=True), shape
    x = torch.rand(20, 30, 40, generator=g) < 0.1
    out = torch.empty(torch.nonzero(x).shape[::-1], dtype=torch.long, device="vk").t()  # (strided: a temporary)
    torch.nonzero(x.to("vk"), out=out)
    assert torch.equal(out.cpu(), torch.nonzero(x))
    m = torch.randint(0, 3, (9000,), generator=g, dtype=torch.uint8)
    with on_gpu():
        got = torch.nonzero(m.to("vk"))
    assert torch.equal(got.cpu(), torch.nonzero(m))

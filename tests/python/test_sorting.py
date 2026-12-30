"""Sorting, searching, order statistics and accumulation on "vk" vs the CPU (M10)."""

import pytest
import torch

from _util import FLOATS, HAS_FLOAT64, check, make, on_gpu

SORTABLE = [torch.float32, torch.float64, torch.int32, torch.int64, torch.bool, torch.uint8, torch.int8,
            torch.int16, torch.float16, torch.bfloat16]


def sample(shape, dtype, seed=0, ties=False):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=g).bool()
    if ties or not (dtype.is_floating_point):
        lo = 0 if dtype == torch.uint8 else -5
        return torch.randint(lo, 6, shape, generator=g).to(dtype)
    return torch.randn(shape, generator=g).to(dtype)


@pytest.mark.parametrize("dtype", SORTABLE)
@pytest.mark.parametrize("descending", [False, True])
def test_sort_stable_matches_cpu(dtype, descending):
    for shape, dim in [((7, 33), 1), ((5, 6, 4), 1), ((3000,), 0), ((4, 2500), -1), ((1,), 0), ((2, 0), 1)]:
        x = sample(shape, dtype, ties=True)
        with on_gpu():
            v, i = torch.sort(x.to("vk"), dim=dim, descending=descending, stable=True)
        wv, wi = torch.sort(x, dim=dim, descending=descending, stable=True)
        check(v, wv)
        check(i, wi)


def test_sort_floats_nan_and_signed_zero():
    x = torch.tensor([3.0, float("nan"), -0.0, 0.0, -float("inf"), 1.0, float("nan"), float("inf"), -2.0])
    for desc in (False, True):
        with on_gpu():
            v, i = torch.sort(x.to("vk"), descending=desc, stable=True)
        wv, wi = torch.sort(x, descending=desc, stable=True)
        check(v, wv, equal_nan=True)
        check(i, wi)
        assert torch.equal(torch.signbit(v.cpu()), torch.signbit(wv))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_topk_kthvalue_median_mode(dtype):
    x = sample((6, 41), dtype, ties=dtype == torch.int64)
    v = x.to("vk")
    with on_gpu():
        got = [torch.topk(v, 5, dim=1), torch.topk(v, 3, dim=0, largest=False), torch.kthvalue(v, 7, dim=1),
               torch.kthvalue(v, 2, dim=0, keepdim=True), torch.median(v, dim=1), torch.median(v),
               torch.mode(v, dim=1), torch.argsort(v, dim=1, stable=True), torch.msort(v)]
    want = [torch.topk(x, 5, dim=1), torch.topk(x, 3, dim=0, largest=False), torch.kthvalue(x, 7, dim=1),
            torch.kthvalue(x, 2, dim=0, keepdim=True), torch.median(x, dim=1), torch.median(x),
            torch.mode(x, dim=1), torch.argsort(x, dim=1, stable=True), torch.msort(x)]
    for k, (g, w) in enumerate(zip(got, want)):
        if k in (0, 1, 2, 3, 4, 6):
            # Which of several equal elements topk, kthvalue, median and mode
            # report is unspecified (the CPU uses unstable partial sorts):
            # compare values, and check the indices point at them.
            check(g.values, w.values)
            dim = 0 if k in (1, 3) else 1
            idx, vals = g.indices, w.values
            if idx.dim() < v.dim():
                idx, vals = idx.unsqueeze(dim), vals.unsqueeze(dim)
            check(torch.gather(v, dim, idx), vals)
        elif isinstance(w, tuple):
            for a, b in zip(g, w):
                check(a, b)
        else:
            check(g, w)


def test_median_nanmedian_with_nan():
    x = make((5, 9), torch.float32)
    x[1, 3] = x[1, 7] = float("nan")
    x[4] = float("nan")
    v = x.to("vk")
    with on_gpu():
        got = [torch.median(v, 1), torch.nanmedian(v, 1), torch.nanmedian(v)]
    want = [torch.median(x, 1), torch.nanmedian(x, 1), torch.nanmedian(x)]
    for g, w in zip(got[:2], want[:2]):
        check(g.values, w.values, equal_nan=True)
        check(g.indices, w.indices)
    check(got[2], want[2], equal_nan=True)


@pytest.mark.parametrize("n", [1, 8, 9, 17, 33])
def test_nanmedian_all_nan_row_index(n):
    # (which NaN the CPU picks depends on its C++ standard library and n)
    x = make((3, n), torch.float32)
    x[1] = float("nan")
    with on_gpu():
        got = torch.nanmedian(x.to("vk"), 1)
    want = torch.nanmedian(x, 1)
    check(got.values, want.values, equal_nan=True)
    check(got.indices, want.indices)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_unique(dtype):
    x = sample((7, 9), dtype, ties=True)
    v = x.to("vk")
    with on_gpu():
        got = [torch.unique(v, return_inverse=True, return_counts=True), torch.unique(v, sorted=False),
               torch.unique_consecutive(v.flatten().sort().values, return_inverse=True, return_counts=True),
               torch.unique_consecutive(v, return_counts=True)]
    want = [torch.unique(x, return_inverse=True, return_counts=True), torch.unique(x, sorted=False),
            torch.unique_consecutive(x.flatten().sort().values, return_inverse=True, return_counts=True),
            torch.unique_consecutive(x, return_counts=True)]
    for g, w in zip(got, want):
        for a, b in zip(g if isinstance(g, tuple) else (g,), w if isinstance(w, tuple) else (w,)):
            check(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_searchsorted_bucketize(dtype):
    seq = sample((40,), dtype, ties=True).sort().values
    seq2 = sample((3, 40), dtype, 1, ties=True).sort(dim=1).values
    vals = sample((3, 17), dtype, 2, ties=True)
    sorter = torch.randperm(40)
    unsorted = seq[sorter.argsort()]
    with on_gpu():
        got = [torch.searchsorted(seq.to("vk"), vals.to("vk")), torch.searchsorted(seq.to("vk"), vals.to("vk"), right=True),
               torch.searchsorted(seq2.to("vk"), vals.to("vk"), side="right", out_int32=True),
               torch.searchsorted(unsorted.to("vk"), vals.to("vk"), sorter=sorter.argsort().to("vk")),
               torch.bucketize(vals.to("vk"), seq.to("vk")), torch.bucketize(vals.to("vk"), seq.to("vk"), right=True)]
    want = [torch.searchsorted(seq, vals), torch.searchsorted(seq, vals, right=True),
            torch.searchsorted(seq2, vals, side="right", out_int32=True),
            torch.searchsorted(unsorted, vals, sorter=sorter.argsort()),
            torch.bucketize(vals, seq), torch.bucketize(vals, seq, right=True)]
    for g, w in zip(got, want):
        check(g, w)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64, torch.bool])
def test_cummax_cummin_logcumsumexp(dtype):
    x = sample((4, 50), dtype, ties=True)
    if dtype.is_floating_point:
        x[1, 10] = float("nan")
    v = x.to("vk")
    with on_gpu():
        got = [torch.cummax(v, 1), torch.cummin(v, 0)]
    want = [torch.cummax(x, 1), torch.cummin(x, 0)]
    for g, w in zip(got, want):
        check(g.values, w.values, equal_nan=True)
        check(g.indices, w.indices)
    if dtype.is_floating_point:
        y = make((3, 60), dtype) * 5
        y[0, 5] = -float("inf")
        with on_gpu():
            got = torch.logcumsumexp(y.to("vk"), 1)
        check(got, torch.logcumsumexp(y, 1), rtol=1e-5 if dtype == torch.float32 else 1e-12, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.int32, torch.int64, torch.int8,
                                   torch.bool])
@pytest.mark.parametrize("shape, dim", [((1,), 0), ((1023,), 0), ((1025,), 0), ((2, 70000), 1), ((70000, 3), 0),
                                        ((300, 1500), 1), ((4096, 16), 1), ((300, 8), 1), ((5, 4, 3), 1)])
def test_cummax_cummin_scan(dtype, shape, dim):
    # a segmented scan over tiles of 1024 and levels of tiles (cumbest.slang,
    # M186; rows of 8 or more), rows across tiles and tiles across rows, and
    # one thread per row (rowscan.slang; shorter rows): values and indices,
    # the latest on ties, a NaN until the next NaN (as the CPU), -0.0 and 0.0
    # equal
    g = torch.Generator().manual_seed(3)
    if dtype == torch.bool:
        x = torch.rand(shape, generator=g) > 0.7
    elif dtype.is_floating_point:
        x = (torch.randn(shape, generator=g) * 3).round().to(dtype)
        x.view(-1)[5::97] = float("nan")
        x.view(-1)[::89] = -0.0
    else:
        x = torch.randint(-5, 6, shape, generator=g).to(dtype)
    with on_gpu():
        got = [torch.cummax(x.to("vk"), dim), torch.cummin(x.to("vk"), dim)]
    for (gv, gi), (wv, wi) in zip(got, [torch.cummax(x, dim), torch.cummin(x, dim)]):
        assert torch.equal(gi.cpu(), wi)
        check(gv, wv, equal_nan=True)
        if dtype.is_floating_point:
            assert torch.equal(torch.signbit(gv.cpu()), torch.signbit(wv))


def test_cummax_rowscan_route():
    # (developer switch: one thread per row, rowscan.slang, for every shape;
    # the tests above in a fresh process)
    import os
    import subprocess
    import sys

    if "TORCH_VK_CUMBEST" in os.environ:
        pytest.skip("the switch is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_cummax_cummin"], env=dict(os.environ, TORCH_VK_CUMBEST="0"),
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_accumulating_index_ops(dtype):
    x = sample((5, 6), dtype)
    src = sample((5, 6), dtype, 1)
    idx = torch.randint(0, 6, (5, 6))  # many repeats
    rows = torch.tensor([0, 2, 2, 4, 0])
    v = x.to("vk")
    ops = [
        lambda t, d: torch.scatter_add(t, 1, d(idx), d(src)),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "sum", include_self=False),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "prod"),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "amax", include_self=False),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "amin"),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "mean"),
        lambda t, d: torch.scatter(t, 1, d(idx), d(src), reduce="add"),
        lambda t, d: t.index_add(0, d(rows), d(src), alpha=2),
        lambda t, d: t.index_reduce(0, d(rows), d(src), "amax", include_self=False),
        lambda t, d: t.index_reduce(0, d(rows), d(src), "mean"),
        lambda t, d: t.clone().index_put_((d(rows),), d(src), accumulate=True),
        lambda t, d: t.clone().put_(d(torch.tensor([3, 3, -1, 3])), d(src[0, :4]), accumulate=True),
    ]
    for op in ops:
        with on_gpu():
            got = op(v, lambda t: t.to("vk"))
        want = op(x, lambda t: t)
        if dtype.is_floating_point:
            check(got, want, rtol=1e-6, atol=1e-6)
        else:
            check(got, want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_index_add_rows(dtype):
    # Whole rows into a contiguous tensor (indexing.cpp's accumulate_rows, as
    # embedding_bag's sums), in index order as the CPU's loop: exactly equal.
    # The transposed self takes the element-wise route, for comparison.
    src = sample((3000, 4, 5), dtype, 1)
    idx = torch.randint(0, 7, (3000,), generator=torch.Generator().manual_seed(2))
    cases = [
        (sample((7, 4, 5), dtype), 0, src),
        (sample((1, 7, 20), dtype), 1, src.reshape(1, 3000, 20)),
        (sample((5, 4, 7), dtype).transpose(0, 2), 0, src),
    ]
    for self_, dim, s in cases:
        with on_gpu():
            got = self_.to("vk").index_add(dim, idx.to("vk"), s.to("vk"))
            red = self_.to("vk").index_reduce(dim, idx.to("vk"), s.to("vk"), "amax", include_self=False)
        assert torch.equal(got.cpu(), self_.index_add(dim, idx, s))
        assert torch.equal(red.cpu(), self_.index_reduce(dim, idx, s, "amax", include_self=False))


_HALF16 = {torch.float16: 4, torch.bfloat16: 2}  # (capabilities(): 16-bit storage for the dtype)


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_accumulation_in_one_kernel(dtype):
    # 16-bit accumulation (segreduce's f16 / bf16 instances, M170): dst and
    # src read as they are, each run folded in float32 and rounded once. The
    # bits of the float32 ops on widened copies, rounded, which the 16-bit ops
    # ran as before; and the launches of the float32 ops, without the copies.
    import torch_vulkan as tv

    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(7, 40, generator=g) * 50).to(dtype)
    src = (torch.randn(7, 40, generator=g) * 50).to(dtype)
    idx = torch.randint(0, 40, (7, 40), generator=g)
    rows = torch.randint(0, 7, (7,), generator=g)
    many = torch.randint(0, 5, (3000,), generator=g)
    srcm = (torch.randn(3000, 40, generator=g) * 50).to(dtype)
    ops = [
        lambda t, d: torch.scatter_add(t, 1, d(idx), d(src)),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "sum", include_self=False),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "prod"),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "amax", include_self=False),
        lambda t, d: torch.scatter_reduce(t, 1, d(idx), d(src), "mean"),
        lambda t, d: t.index_add(0, d(rows), d(src)),
        lambda t, d: t.index_add(0, d(many), d(srcm)),  # (rows: accumulate_rows)
        lambda t, d: t.index_reduce(0, d(rows), d(src), "mean"),
        lambda t, d: t.clone().index_put_((d(rows),), d(src), accumulate=True),
    ]
    vk = lambda t: t.to("vk")  # noqa: E731
    wide = lambda t: t.to("vk").float() if t.is_floating_point() else t.to("vk")  # noqa: E731
    for k, op in enumerate(ops):
        with on_gpu():
            got = op(vk(x), vk)
            n0 = tv._native.dispatch_count()
            op(vk(x), vk)
            n16 = tv._native.dispatch_count() - n0
            want = op(wide(x), wide).to(dtype)
            n0 = tv._native.dispatch_count()
            op(wide(x), wide)
            n32 = tv._native.dispatch_count() - n0
        assert torch.equal(got.cpu().view(torch.int16), want.cpu().view(torch.int16)), k
        assert n16 <= n32, (k, n16, n32)


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_embedding_backward(dtype):
    # embedding's weight gradient for 16-bit grad_output: grad_output's rows
    # summed in float32 and rounded once (M170), the bits of the float32
    # gradient rounded, in the float32 gradient's launches.
    import torch_vulkan as tv

    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, 50, (8, 300), generator=g)
    ids[0, :5] = 3
    gy = (torch.randn(8, 300, 24, generator=g) * 10).to(dtype)
    for kw in ({}, {"padding_idx": 3}, {"scale_grad_by_freq": True}):
        with on_gpu():
            got = torch.ops.aten.embedding_dense_backward(gy.to("vk"), ids.to("vk"), 50, kw.get("padding_idx", -1),
                                                          kw.get("scale_grad_by_freq", False))
            n0 = tv._native.dispatch_count()
            torch.ops.aten.embedding_dense_backward(gy.to("vk"), ids.to("vk"), 50, kw.get("padding_idx", -1),
                                                    kw.get("scale_grad_by_freq", False))
            n16 = tv._native.dispatch_count() - n0
            want32 = torch.ops.aten.embedding_dense_backward(gy.to("vk").float(), ids.to("vk"), 50,
                                                             kw.get("padding_idx", -1),
                                                             kw.get("scale_grad_by_freq", False))
            n0 = tv._native.dispatch_count()
            torch.ops.aten.embedding_dense_backward(gy.to("vk").float(), ids.to("vk"), 50, kw.get("padding_idx", -1),
                                                    kw.get("scale_grad_by_freq", False))
            n32 = tv._native.dispatch_count() - n0
        assert got.dtype == dtype
        assert torch.equal(got.cpu().view(torch.int16), want32.to(dtype).cpu().view(torch.int16)), kw
        assert n16 <= n32, (kw, n16, n32)
        check(got.float(), torch.ops.aten.embedding_dense_backward(gy.float(), ids, 50, kw.get("padding_idx", -1),
                                                                  kw.get("scale_grad_by_freq", False)),
              rtol=1e-2, atol=1e-2)


def test_accumulation_order_matches_cpu_sum():
    # Many float32 values into one bin: the CPU adds them in order, and so do we.
    vals = torch.randn(10000) * 1e3
    idx = torch.zeros(10000, dtype=torch.int64)
    with on_gpu():
        got = torch.zeros(1).to("vk").index_add(0, idx.to("vk"), vals.to("vk"))
    assert torch.equal(got.cpu(), torch.zeros(1).index_add(0, idx, vals))


def test_bincount_histc():
    x = torch.randint(0, 9, (200,))
    w = torch.rand(200)
    f = torch.randn(300)
    with on_gpu():
        got = [torch.bincount(x.to("vk")), torch.bincount(x.to("vk"), w.to("vk"), minlength=12),
               *([torch.bincount(x.to("vk"), x.to("vk").int())] if HAS_FLOAT64 else []),  # (float64 counts)
               torch.histc(f.to("vk"), 10, -2, 2), torch.histc(f.to("vk"), 7)]
    want = [torch.bincount(x), torch.bincount(x, w, minlength=12), *([torch.bincount(x, x.int())] if HAS_FLOAT64 else []),
            torch.histc(f, 10, -2, 2), torch.histc(f, 7)]
    for g, k in zip(got, want):
        check(g, k, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.int16, torch.uint8, torch.int8])
def test_bincount_counts(dtype):
    # Unweighted counts of up to 4096 bins take shaders/bincount.slang, more
    # the accumulating route (M132).
    g = torch.Generator().manual_seed(1)
    for n, hi, minlength in ((1, 1, 0), (1000, 7, 0), (100003, 127, 5), (1 << 20, 100, 4096), (3000, 4096, 0),
                             (3000, 5000, 0), (5, 3, 6000)):
        if hi > torch.iinfo(dtype).max + 1:
            continue
        x = torch.randint(0, hi, (n,), generator=g).to(dtype)
        with on_gpu():
            got = torch.bincount(x.to("vk"), minlength=minlength)
        want = torch.bincount(x, minlength=minlength)
        assert got.dtype == want.dtype and torch.equal(got.cpu(), want), (n, hi, minlength)


@pytest.mark.parametrize("dtype", FLOATS)
def test_histc_bins_as_the_cpu(dtype):
    # The CPU's bins exactly, values on bin edges included (M132), up to
    # 4096 bins counted by shaders/bincount.slang, more by accumulation.
    g = torch.Generator().manual_seed(2)
    for n in (10, 100003, 1 << 20):
        f = torch.randn(n, generator=g).to(dtype)
        f[: n // 10] = torch.round(f[: n // 10] * 4) / 4
        f[-1] = 2.0
        for args in ((10, -2, 2), (7, 0, 0), (4096, -1, 1), (100, -3, 3), (4096, 0, 0), (5000, -2, 2), (3, 0.5, 0.5)):
            with on_gpu():
                got = torch.histc(f.to("vk"), *args)
            assert torch.equal(got.cpu(), torch.histc(f, *args)), (n, args)


def test_small_reductions():
    x = make((4, 7), torch.float32)
    x[0, 1] = float("nan")
    v = x.to("vk")
    with on_gpu():
        got = [torch.aminmax(v[1:], dim=1), torch.var_mean(v[1:], 1), torch.std_mean(v[1:], correction=0),
               torch.nansum(v), torch.nansum(v, 1), torch.trace(v[:, :4])]
    want = [torch.aminmax(x[1:], dim=1), torch.var_mean(x[1:], 1), torch.std_mean(x[1:], correction=0),
            torch.nansum(x), torch.nansum(x, 1), torch.trace(x[:, :4])]
    for g, w in zip(got, want):
        for a, b in zip(g if isinstance(g, tuple) else (g,), w if isinstance(w, tuple) else (w,)):
            check(a, b, equal_nan=True, rtol=1e-5, atol=1e-5)


def test_large_sort():
    x = torch.randn(1 << 18)
    with on_gpu():
        v, i = torch.sort(x.to("vk"))
    wv, wi = torch.sort(x, stable=True)
    check(v, wv)
    check(i, wi)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool, torch.float16, torch.int32])
def test_unique_along_dim(dtype):
    g = torch.Generator().manual_seed(4)
    xs = [torch.randint(0, 3, (50, 4), generator=g), torch.randint(0, 2, (7, 3, 5), generator=g),
          torch.randint(0, 3, (2000, 3), generator=g), torch.randint(0, 2, (13, 37), generator=g)]
    if dtype.is_floating_point:
        xs.append(torch.tensor([[1.0, 3.0], [1.0, 3.0], [0.0, 2.0], [0.0, -0.0], [0.0, 0.0]]))
        # (with NaNs the CPU's sort is not an order: those run on the CPU, for its result)
        nan = torch.tensor([float("nan"), 0, 0, float("nan"), float("nan"), 1], dtype=dtype)
        got = torch.unique(nan.to("vk"), dim=0, return_inverse=True, return_counts=True)
        for g_, w_ in zip(got, torch.unique(nan, dim=0, return_inverse=True, return_counts=True)):
            check(g_, w_, equal_nan=True)
    for x in [t.to(dtype) for t in xs] + [torch.zeros(0, 3, dtype=dtype)]:
        for dim in range(1 if x.numel() == 0 else x.dim()):
            with on_gpu():
                got = [torch.unique(x.to("vk"), dim=dim, return_inverse=True, return_counts=True),
                       torch.unique_consecutive(x.to("vk"), dim=dim, return_inverse=True, return_counts=True)]
            want = [torch.unique(x, dim=dim, return_inverse=True, return_counts=True),
                    torch.unique_consecutive(x, dim=dim, return_inverse=True, return_counts=True)]
            for gs, ws in zip(got, want):
                for g_, w_ in zip(gs, ws):
                    check(g_, w_, equal_nan=True)
    with pytest.raises(RuntimeError, match="0 sized dimensions"):
        torch.unique(torch.zeros(3, 0, device="vk"), dim=0)


@pytest.mark.parametrize("dtype", SORTABLE)
def test_radix_sort(dtype):
    # long rows sort by the radix sort (M130): tile edges (4096 or 2048
    # entries), several rows (the row number as extra digits), extreme
    # values, NaN and signed zeros, both orders
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64 on this device")
    g = torch.Generator().manual_seed(5)
    for rows, n in [(1, 4095), (1, 4096), (1, 12289), (3, 5000), (300, 2100), (1, 70000), (2, 66000)]:
        if dtype == torch.bool:
            x = torch.randint(0, 2, (rows, n), generator=g).bool()
        elif dtype.is_floating_point:
            x = torch.randn(rows, n, generator=g) * 100
            x[torch.rand(rows, n, generator=g) < 0.03] = float("nan")
            x[torch.rand(rows, n, generator=g) < 0.03] = -0.0
            x[torch.rand(rows, n, generator=g) < 0.03] = 0.0
            x[torch.rand(rows, n, generator=g) < 0.01] = float("inf")
            x = x.to(dtype)
        else:
            info = torch.iinfo(dtype)
            lo, hi = max(info.min, -(1 << 40)), min(info.max, 1 << 40)
            x = torch.randint(lo, hi, (rows, n), generator=g, dtype=torch.int64).to(dtype)
            x[torch.rand(rows, n, generator=g) < 0.2] = 3  # ties
            x[0, :2] = torch.tensor([info.min, info.max], dtype=dtype)
        for descending in (False, True):
            with on_gpu():
                v, i = torch.sort(x.to("vk"), dim=1, descending=descending, stable=True)
            wv, wi = torch.sort(x, dim=1, descending=descending, stable=True)
            check(i, wi)
            check(v, wv, equal_nan=True)
            if dtype.is_floating_point:
                assert torch.equal(torch.signbit(v.cpu()), torch.signbit(wv))


def test_radix_sort_skipped_passes_and_decoded_values():
    # passes whose digit every key shares are skipped on the GPU (small
    # ranges, all equal, constant low bytes); int and float values come from
    # the sorted keys, with the zeros' signs and NaN payloads of the input
    g = torch.Generator().manual_seed(6)
    xs = [torch.randint(0, 1000, (2, 66000), generator=g), torch.full((1, 66000), 7),
          torch.randint(0, 50, (2, 66000), generator=g) * 65536, torch.randint(-3, 3, (1, 70000), generator=g),
          torch.randint(0, 1000, (3, 66000), generator=g).int()]
    for dt, it, nan in ((torch.float32, torch.int32, 0x7fc00123), (torch.float64, torch.int64, 0x7ff8000000000123)):
        if dt == torch.float64 and not HAS_FLOAT64:
            continue
        x = torch.randn(2, 66000, generator=g, dtype=dt)
        x.view(it)[torch.rand(2, 66000, generator=g) < 0.05] = nan
        x.view(it)[torch.rand(2, 66000, generator=g) < 0.05] = -nan  # (negative NaNs)
        x[torch.rand(2, 66000, generator=g) < 0.05] = -0.0
        x[torch.rand(2, 66000, generator=g) < 0.05] = 0.0
        xs.append(x)
    for x in xs:
        for descending in (False, True):
            with on_gpu():
                v, i = torch.sort(x.to("vk"), dim=1, descending=descending, stable=True)
            wv, wi = torch.sort(x, dim=1, descending=descending, stable=True)
            check(i, wi)
            it = {torch.float32: torch.int32, torch.float64: torch.int64}.get(x.dtype)
            assert torch.equal(v.cpu().view(it), wv.view(it)) if it else torch.equal(v.cpu(), wv)
    with on_gpu():
        u = torch.unique(xs[0].to("vk"), return_counts=True)
    w = torch.unique(xs[0], return_counts=True)
    check(u[0], w[0])
    check(u[1], w[1])


@pytest.mark.parametrize("route", [{"TORCH_VK_RADIX_MIN": "1", "TORCH_VK_RADIX_TILE": "2048"},
                                   {"TORCH_VK_RADIX_MIN": "1", "TORCH_VK_RADIX_TILE": "4096"},
                                   {"TORCH_VK_RADIX_MIN": "1000000000"},
                                   {"TORCH_VK_SELECT_MIN": "1"}, {"TORCH_VK_SELECT_MIN": "1000000000"}])
def test_sort_routes(route):
    # (developer switches: the radix sort for every row length, with tiles of
    # 2048 or 4096 entries, or never; radix select for topk, kthvalue and
    # median at every row length, or never; the sorting tests above in a
    # fresh process)
    import os
    import subprocess
    import sys

    if any(k in os.environ for k in route):
        pytest.skip("a sort switch is set: the tests above take that route already")
    env = dict(os.environ, **route)
    sel = (
        "test_sort_stable or test_sort_floats or test_topk or test_large_sort or test_radix_sort or test_unique"
        " or test_accumulating or test_index_add or test_kthvalue or test_median"
    )
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k", sel],
                         env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("dtype", [d for d in SORTABLE if d != torch.bool])  # (no bool topk, as the CPU)
def test_topk_radix_select(dtype):
    # long rows take topk by radix select (M135): the first k of the stable
    # sort (ties in index order), from k = 1 to the whole row, both orders,
    # several rows, ties, extreme values, NaN and signed zeros; rows whose
    # k-th entry is the last of its key digit's bucket stop early
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64 on this device")
    g = torch.Generator().manual_seed(7)
    for rows, n in [(1, 70000), (3, 66000), (2, 4097)]:
        if dtype.is_floating_point:
            x = torch.randn(rows, n, generator=g) * 100
            x[torch.rand(rows, n, generator=g) < 0.03] = float("nan")
            x[torch.rand(rows, n, generator=g) < 0.03] = -0.0
            x[torch.rand(rows, n, generator=g) < 0.03] = 0.0
            x[torch.rand(rows, n, generator=g) < 0.01] = float("inf")
            x = x.to(dtype)
        else:
            info = torch.iinfo(dtype)
            lo, hi = max(info.min, -(1 << 40)), min(info.max, 1 << 40)
            x = torch.randint(lo, hi, (rows, n), generator=g, dtype=torch.int64).to(dtype)
            x[torch.rand(rows, n, generator=g) < 0.2] = 3  # ties
            x[0, :2] = torch.tensor([info.min, info.max], dtype=dtype)
        for largest in (True, False):
            wv, wi = torch.sort(x, dim=1, descending=largest, stable=True)
            for k in (1, 7, 4096, n // 2, n):
                with on_gpu():
                    v, i = torch.topk(x.to("vk"), k, dim=1, largest=largest)
                check(i, wi[:, :k])
                check(v, wv[:, :k], equal_nan=True)
                if dtype.is_floating_point:
                    assert torch.equal(torch.signbit(v.cpu()), torch.signbit(wv[:, :k]))
    # along dim 0 of a 3-D tensor
    x = torch.randint(0, 100, (66000, 2, 3), generator=g).to(dtype)
    with on_gpu():
        v, i = torch.topk(x.to("vk"), 10, dim=0)
    wv, wi = torch.sort(x, dim=0, descending=True, stable=True)
    check(i, wi[:10])
    check(v, wv[:10])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.int64, torch.float16, torch.int8])
def test_kthvalue_and_median_radix_select(dtype):
    # long rows take kthvalue, median and nanmedian by radix select (M135):
    # the entry at the stable sort's position (ties in index order; median's
    # first NaN where a row has one), along dim 1 and dim 0
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64 on this device")
    g = torch.Generator().manual_seed(8)
    rows, n = 3, 70001
    if dtype.is_floating_point:
        x = torch.randn(rows, n, generator=g) * 100
        x[1, torch.rand(n, generator=g) < 0.05] = float("nan")
        x[torch.rand(rows, n, generator=g) < 0.05] = 0.0
        x = x.to(dtype)
    else:
        x = torch.randint(-100, 100, (rows, n), generator=g).to(dtype)  # (many ties)
    sv, si = torch.sort(x, dim=1, stable=True)
    nans = torch.isnan(x).sum(1) if dtype.is_floating_point else torch.zeros(rows, dtype=torch.long)
    for k in (1, 2, 12345, n):
        with on_gpu():
            v, i = torch.kthvalue(x.to("vk"), k, dim=1)
        check(i, si[:, k - 1])
        check(v, sv[:, k - 1], equal_nan=True)
    med = torch.where(nans > 0, n - nans, torch.full_like(nans, (n - 1) // 2))
    nanmed = torch.clamp_min(torch.div(n - nans - 1, 2, rounding_mode="floor"), 0)
    for fn, pos in ((torch.median, med), (torch.nanmedian, nanmed)):
        with on_gpu():
            v, i = fn(x.to("vk"), dim=1)
        check(i, si.gather(1, pos[:, None])[:, 0])
        check(v, sv.gather(1, pos[:, None])[:, 0], equal_nan=True)
    with on_gpu():
        v, i = torch.kthvalue(x.t().to("vk"), 5, dim=0, keepdim=True)
        whole = torch.median(x[0].to("vk"))
    check(i, si[:, 4][None])
    check(whole, sv[0, (n - 1) // 2], equal_nan=True)

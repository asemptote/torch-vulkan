"""Sparse COO and CSR tensors on "vk" (M18) against the CPU."""

import contextlib

import pytest
import torch

import torch_vulkan as tv
from _util import HAS_FLOAT64, WIDE, on_gpu


def dense_of(t):
    return t.cpu().to_dense() if t.layout != torch.strided else t.cpu()


def same(got, want, tol=1e-5):
    assert got.device.type == "vk"
    assert got.layout == want.layout, (got.layout, want.layout)
    g, w = dense_of(got), dense_of(want)
    assert g.dtype == w.dtype and g.shape == w.shape
    if g.is_floating_point() or g.is_complex():
        torch.testing.assert_close(g, w, rtol=tol, atol=tol)
    else:
        assert torch.equal(g, w)


def vk(*ts):
    return [t.to("vk") for t in ts]


INDICES = torch.tensor([[0, 1, 1, 3, 0], [2, 0, 2, 1, 2]])  # (0, 2) twice: uncoalesced
VALUES = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])


def coo():
    return torch.sparse_coo_tensor(INDICES, VALUES, (4, 3))


def test_coo_construction_coalesce_and_conversion():
    s = coo()
    d = torch.randn(4, 3).relu()
    h = torch.randn(3, 4, 5).relu().to_sparse(2)  # hybrid: one dense dim
    with on_gpu():
        sv, dv, hv = vk(s, d, h)
        got = [sv, sv.coalesce(), sv.to_dense(), dv.to_sparse(), dv.to_sparse(1), hv.coalesce(), hv.to_dense(),
               torch.sparse_coo_tensor(*vk(INDICES, VALUES), (4, 3))]
        flags = [sv.is_coalesced(), sv.coalesce().is_coalesced(), sv._nnz(), sv.coalesce()._nnz()]
    want = [s, s.coalesce(), s.to_dense(), d.to_sparse(), d.to_sparse(1), h.coalesce(), h.to_dense(),
            torch.sparse_coo_tensor(INDICES, VALUES, (4, 3))]
    for g, w in zip(got, want):
        same(g, w)
    assert flags == [False, True, 5, 4]
    assert torch.equal(sv.coalesce().indices().cpu(), s.coalesce().indices())
    with pytest.raises(RuntimeError):
        torch.sparse_coo_tensor(*vk(INDICES, VALUES), (2, 3), check_invariants=True)  # an index out of range


def test_coo_arithmetic_and_unary():
    s, d = coo(), torch.randn(4, 3)
    ops = [lambda a, b: b + a, lambda a, b: b.clone().add_(a, alpha=2.5), lambda a, b: a + a.coalesce() * 2,
           lambda a, b: a - a.coalesce() * 2, lambda a, b: a * 3, lambda a, b: a / 2, lambda a, b: a * a.coalesce().neg(),
           lambda a, b: a * b, lambda a, b: -a, lambda a, b: a.abs().sin() + a.abs().sqrt(), lambda a, b: a.pow(2),
           lambda a, b: a.sum(), lambda a, b: torch.sparse.sum(a, 0), lambda a, b: a.t(), lambda a, b: a.clone().zero_(),
           lambda a, b: torch.cat([a, a], 0), lambda a, b: a.unsqueeze(0), lambda a, b: a.narrow_copy(0, 1, 2),
           lambda a, b: b.sparse_mask(a.coalesce()), lambda a, b: a.norm(), lambda a, b: torch.isnan(a)]
    for f in ops:
        with on_gpu():
            got = f(*vk(s, d))
        same(got, f(s, d))
    with pytest.raises(RuntimeError, match="add\\(sparse, dense\\) is not supported"):
        coo().to("vk") + d.to("vk")


@pytest.mark.parametrize("dtype", [torch.float32, WIDE, torch.int64, torch.complex64])
def test_coo_dtypes(dtype):
    x = (torch.randn(5, 6) * 3).relu().to(dtype) if dtype != torch.complex64 else torch.randn(5, 6, dtype=dtype)
    s = x.to_sparse()
    with on_gpu():
        got = [(s.to("vk") * 2).to_dense(), (s.to("vk") + s.to("vk")).coalesce(), x.to("vk").to_sparse()]
    for g, w in zip(got, [(s * 2).to_dense(), (s + s).coalesce(), s]):
        same(g, w)


def test_sparse_matrix_products_and_autograd():
    s = coo()
    m = torch.randn(3, 6)
    big = torch.sparse_coo_tensor(torch.randint(0, 300, (2, 5000)), torch.randn(5000), (300, 400))
    bm = torch.randn(400, 30)
    with on_gpu():
        got = [torch.mm(*vk(s, m)), torch.sparse.mm(*vk(s, m)), torch.addmm(*vk(torch.ones(4, 6), s, m), beta=0.5, alpha=2),
               torch.mv(*vk(s, torch.ones(3))), torch.ones(5, 4, device="vk") @ s.to("vk"), big.to("vk") @ bm.to("vk")]
    want = [torch.mm(s, m), torch.sparse.mm(s, m), torch.addmm(torch.ones(4, 6), s, m, beta=0.5, alpha=2),
            torch.mv(s, torch.ones(3)), torch.ones(5, 4) @ s, big @ bm]
    for g, w in zip(got, want):
        same(g, w, tol=1e-4)
    a, b = s.coalesce().requires_grad_(), m.clone().requires_grad_()
    torch.sparse.mm(a, b).sum().backward()
    av, bv = s.to("vk").coalesce().requires_grad_(), m.to("vk").requires_grad_()
    with on_gpu():
        torch.sparse.mm(av, bv).sum().backward()
    same(av.grad, a.grad)
    same(bv.grad, b.grad)


def test_csr():
    d = torch.randn(5, 4).relu()
    c = d.to_sparse_csr()
    m = torch.randn(4, 3)
    with on_gpu():
        cv, dv, mv = vk(c, d, m)
        got = [cv, cv.to_dense(), dv.to_sparse_csr(), dv.to_sparse().to_sparse_csr(), cv.to_sparse(), cv @ mv,
               torch.addmm(torch.ones(5, 3, device="vk"), cv, mv, beta=0.5, alpha=3), cv.neg().sin(), cv * 2,
               cv.sum(), cv.to_sparse_csc(), torch.sparse_csr_tensor(*vk(c.crow_indices(), c.col_indices(), c.values()),
                                                                     (5, 4))]
        idx = [cv.crow_indices(), cv.col_indices(), torch._convert_indices_from_csr_to_coo(cv.crow_indices(), cv.col_indices()),
               torch._convert_indices_from_coo_to_csr(torch.tensor([0, 0, 2, 3, 3, 5], device="vk"), 6)]
    want = [c, c.to_dense(), d.to_sparse_csr(), d.to_sparse().to_sparse_csr(), c.to_sparse(), c @ m,
            torch.addmm(torch.ones(5, 3), c, m, beta=0.5, alpha=3), c.neg().sin(), c * 2, c.sum(), c.to_sparse_csc(), c]
    for g, w in zip(got, want):
        same(g, w, tol=1e-5)
    for g, w in zip(idx, [c.crow_indices(), c.col_indices(), torch._convert_indices_from_csr_to_coo(c.crow_indices(), c.col_indices()),
                          torch._convert_indices_from_coo_to_csr(torch.tensor([0, 0, 2, 3, 3, 5]), 6)]):
        assert torch.equal(g.cpu(), w)


def test_coo_softmax_sum_backward_bmm_hspmm():
    torch.manual_seed(0)
    s = torch.sparse_coo_tensor(INDICES, VALUES, (4, 3)).coalesce()
    h = torch.randn(3, 4, 5).relu().to_sparse(2)  # (one dense dim)
    sv, hv = vk(s, h)
    with on_gpu():
        for dim in (0, 1):
            same(torch.sparse.softmax(sv, dim), torch.sparse.softmax(s, dim))
            same(torch.sparse.log_softmax(sv, dim), torch.sparse.log_softmax(s, dim))
        same(torch.sparse.softmax(hv, 2), torch.sparse.softmax(h, 2))
        same(torch.sparse.softmax(hv, 0), torch.sparse.softmax(h, 0))
    # gradients: softmax, and sum over sparse and dense dims
    for fn in (lambda t: torch.sparse.softmax(t, 1), lambda t: torch.sparse.log_softmax(t, 0),
               lambda t: torch.sparse.sum(t, [0]), lambda t: torch.sparse.sum(t, [1, 2]),
               lambda t: torch.sparse.sum(t, [0, 1])):
        grads = []
        for t in (h, hv):
            x = t.detach().clone().requires_grad_(True)
            y = fn(x)
            (y.to_dense() if y.layout != torch.strided else y).pow(2).sum().backward()
            grads.append(x.grad)
        same(grads[1], grads[0])
    # bmm, hspmm, and the vector norm
    b3 = torch.randn(2, 4, 3).relu().to_sparse()
    m = torch.randn(2, 3, 5)
    same(torch.bmm(*vk(b3, m)), torch.bmm(b3, m))
    d = torch.randn(3, 6)
    same(torch.hspmm(sv, d.to("vk")), torch.hspmm(s, d))
    assert abs(torch.linalg.vector_norm(sv).item() - torch.linalg.vector_norm(s).item()) < 1e-5


def test_broadcasting_mul_and_explicit_zeros():
    torch.manual_seed(0)
    s = torch.randn(3, 4, 5).relu().to_sparse(2)
    for d in (torch.randn(5), torch.randn(4, 5), torch.randn(2, 3, 4, 5), torch.tensor(2.5)):
        same(s.to("vk") * d.to("vk"), s * d)
        same(d.to("vk") * s.to("vk"), d * s)
    y = torch.randn(3, 4, 1).relu().to_sparse(2)
    same(s.to("vk") * y.to("vk"), s * y)
    # blocked layouts keep explicit zeros through conversions and gradients
    x = torch.tensor([[1.0, 2, 0], [3, 0, 4]])
    for layout, bs in ((torch.sparse_bsc, (2, 1)), (torch.sparse_bsr, (1, 3)), (torch.sparse_csc, None)):
        c = x.to_sparse(layout=layout, blocksize=bs) if bs else x.to_sparse(layout=layout)
        compressed = c.ccol_indices() if layout in (torch.sparse_csc, torch.sparse_bsc) else c.crow_indices()
        plain = c.row_indices() if layout in (torch.sparse_csc, torch.sparse_bsc) else c.col_indices()
        g = torch.arange(6.0).reshape(2, 3) + 1
        grads = []
        for dev in ("cpu", "vk"):
            for f in (lambda t: t.to_dense(masked_grad=True), lambda t: t.to_sparse().to_dense(masked_grad=True)):
                v = c.values().to(dev).clone().requires_grad_(True)
                t = torch.sparse_compressed_tensor(compressed.to(dev), plain.to(dev), v, c.shape, layout=layout)
                grads.append(torch.autograd.grad(f(t), v, g.to(dev))[0].cpu())
        for a, b in zip(grads[:2], grads[2:]):
            assert torch.equal(a, b), (layout, a, b)
        same(c.to("vk").to_sparse(), c.to_sparse())


def test_csr_products_and_sampled_addmm():
    torch.manual_seed(0)
    a, b, v = torch.randn(6, 5).relu(), torch.randn(5, 4), torch.randn(5)
    bias = torch.randn(6, 4)
    for layout in (torch.sparse_csr, torch.sparse_csc):
        ca = a.to_sparse(layout=layout)
        same(torch.addmm(*vk(bias, ca, b), beta=0.5, alpha=2), torch.addmm(bias, ca, b, beta=0.5, alpha=2), 1e-4)
        same(torch.addmv(*vk(bias[:, 0], ca, v), beta=0.5), torch.addmv(bias[:, 0], ca, v, beta=0.5), 1e-4)
        cb = b.to_sparse(layout=layout)
        # (CSR from either layout, as PyTorch's; the reference through dense,
        # as CPU builds without MKL have no sparse @ sparse)
        same(torch.mm(*vk(ca, cb)), torch.mm(ca.to_dense(), cb.to_dense()).to_sparse_csr(), 1e-4)
    # batched sampled_addmm, and the dense op's errors for bad shapes
    m = (torch.randn(2, 4, 4) * (torch.rand(4, 4) > 0.5)).to_sparse_csr()  # (the same pattern per batch)
    x, y = torch.randn(2, 4, 3), torch.randn(2, 3, 4)
    same(torch.sparse.sampled_addmm(*vk(m, x, y), beta=0.5), torch.sparse.sampled_addmm(m, x, y, beta=0.5), 1e-4)
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        torch.mm(*vk(a.to_sparse_csr(), a))


def test_sparse_products_and_reductions_without_dense():
    # sizes whose dense form would not fit: the product and the sums work from the entries
    torch.manual_seed(0)
    n, nnz = 40000, 20000  # (n * n under 2^31: 32-bit hosts count elements in size_t)
    a = torch.sparse_coo_tensor(torch.randint(0, n, (2, nnz)), torch.randn(nnz), (n, n)).coalesce()
    with on_gpu():
        got = torch.sparse.mm(a.to("vk"), a.to("vk"))
    want = torch.sparse.mm(a, a).coalesce()
    assert torch.equal(got.cpu()._indices(), want._indices())
    torch.testing.assert_close(got.cpu()._values(), want._values())
    c = a.to_sparse_csr()
    with on_gpu():
        s = torch.sum(c.to("vk"), (0,), keepdim=True)
    w = torch.sum(c, (0,), keepdim=True)
    assert torch.equal(s.cpu().col_indices(), w.col_indices())
    torch.testing.assert_close(s.cpu().values(), w.values(), rtol=1e-4, atol=1e-5)
    # products that cancel stay as entries, as the CPU's; complex masked prod
    x = torch.sparse_coo_tensor([[0, 0], [0, 1]], [1.0, 1.0], (2, 2))
    y = torch.sparse_coo_tensor([[0, 1], [0, 0]], [1.0, -1.0], (2, 2))
    assert torch.sparse.mm(x.to("vk"), y.to("vk"))._nnz() == torch.sparse.mm(x, y)._nnz() == 1
    z = (torch.randn(6, 7, dtype=torch.complex64) * (torch.rand(6, 7) < 0.6)).to_sparse_csr()
    for d in (0, 1):
        with on_gpu():
            g = torch._sparse_csr_prod(z.to("vk"), [d], True)
        torch.testing.assert_close(g.cpu().to_dense(), torch._sparse_csr_prod(z, [d], True).to_dense())


def test_compressed_batched_and_reducing_products():
    # (PyTorch 2.15's accelerator tests: bmm/baddbmm with a CSR operand,
    # torch.sparse.mm with a reduction, sampled_addmm's checks)
    torch.manual_seed(0)
    a = (torch.randn(3, 4, 5) * (torch.rand(4, 5) < 0.5)).to_sparse_csr()  # batched (one pattern)
    b, c = torch.randn(3, 5, 2), torch.randn(3, 4, 2)
    want = torch.stack([torch.addmm(c[i], a[i].to_dense(), b[i], beta=0.5, alpha=2) for i in range(3)])
    with on_gpu():
        got = torch.baddbmm(*vk(c, a, b), beta=0.5, alpha=2)
        got_bmm = torch.bmm(*vk(a, b))
    same(got, want, 1e-4)
    same(got_bmm, torch.bmm(a.to_dense(), b), 1e-4)
    # one CSR matrix for every batch (indices without a batch dim, as CUDA reads them)
    m = a[0]
    with torch.sparse.check_sparse_tensor_invariants(enable=False):
        mb = torch.sparse_csr_tensor(*vk(m.crow_indices(), m.col_indices(), m.values()), (3, 4, 5),
                                     check_invariants=False)
    with on_gpu():
        out = torch.empty(3, 2, 4, device="vk").mT  # (a transposed out=)
        torch.bmm(mb, b.to("vk"), out=out)
    same(out, torch.stack([m.to_dense() @ b[i] for i in range(3)]), 1e-4)
    # addmm of a dense self and two compressed matrices: dense, as PyTorch's
    s, t = torch.randn(4, 5).relu().to_sparse_csr(), torch.randn(5, 3).relu().to_sparse_csc()
    bias = torch.randn(4, 3)
    r = torch.addmm(*vk(bias, s, t), beta=0.5)
    same(r, torch.addmm(bias, s.to_dense(), t.to_dense(), beta=0.5), 1e-4)
    # torch.sparse.mm with reductions, forward and backward, against the CPU's kernel
    for dtype in (torch.float32, torch.bfloat16):
        x = (torch.randn(5, 6) * (torch.rand(5, 6) < 0.5)).to(dtype).to_sparse_csr()  # (some empty rows)
        w = torch.randn(6, 7, dtype=dtype)
        for reduce in ("sum", "mean", "amax", "amin"):
            xs, ws = [], []
            for dev in ("cpu", "vk"):
                xd, wd = x.to(dev).detach().requires_grad_(), w.to(dev).detach().requires_grad_()
                with on_gpu() if dev == "vk" else contextlib.nullcontext():
                    y = torch.sparse.mm(xd, wd, reduce)
                    (y * torch.arange(7.0, device=dev).to(dtype)).sum().backward()
                xs.append((y, xd.grad))
                ws.append(wd.grad)
            tol = 1e-5 if dtype == torch.float32 else 2e-2
            torch.testing.assert_close(xs[1][0].cpu(), xs[0][0], rtol=tol, atol=tol)
            torch.testing.assert_close(xs[1][1].cpu().to_dense(), xs[0][1].to_dense(), rtol=tol, atol=tol)
            torch.testing.assert_close(ws[1].cpu(), ws[0], rtol=tol, atol=tol)
    # sampled_addmm: PyTorch's checks, and an empty CSR self made unchecked
    d = torch.randn(2, 3, device="vk")
    with pytest.raises(RuntimeError, match="Expected mat1 to be a matrix"):
        torch.sparse.sampled_addmm(d.to_sparse_csr(), d[..., 0, :], d)
    with pytest.raises(RuntimeError, match="Expected mat2 to have strided layout"):
        torch.sparse.sampled_addmm(d.to_sparse_csr(), d, d.mT.to_sparse_csr())
    with torch.sparse.check_sparse_tensor_invariants(enable=False):
        e = torch.empty(5, 5, device="vk", layout=torch.sparse_csr)
    with torch.sparse.check_sparse_tensor_invariants(enable=True):
        assert torch.sparse.sampled_addmm(e, *vk(torch.randn(5, 0), torch.randn(0, 5))).shape == (5, 5)
    # a block size of 0 (built unchecked), and indices on two devices: PyTorch's errors
    bsr = torch.sparse_bsr_tensor(*vk(torch.tensor([0, 1, 1]), torch.tensor([0]), torch.empty(0, 0, 3, 2, 1)),
                                  check_invariants=False)
    with pytest.raises(RuntimeError, match="expected block sizes to be strictly positive"):
        bsr.to_dense()
    with pytest.raises(RuntimeError, match="found at least two devices, vk:0 and cpu!"):
        torch.sparse_csr_tensor(torch.tensor([0, 2, 4], device="vk"), torch.tensor([0, 1, 0, 1]),
                                torch.tensor([1.0, 2, 3, 4], device="vk"), (2, 3), check_invariants=True)
    with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
        torch.addmm(torch.rand(3, 3), torch.rand(3, 3).to_sparse().to("vk"), torch.rand(3, 3, device="vk"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k", [1, 3, 64, 100])
def test_sparse_dense_product_by_rows(dtype, k):
    # (M134: a thread per output element over its row's entries, in entry
    # order: the same sums as each entry's scaled row added in by index_add,
    # bit for bit; rows without entries, duplicate entries, uncoalesced
    # entries out of row order, a strided dense matrix, transposed sparse)
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64 on this device")
    g = torch.Generator().manual_seed(k)
    n, m, nnz = 70, 50, 400
    idx = torch.stack([torch.randint(0, n - 5, (nnz,), generator=g), torch.randint(0, m, (nnz,), generator=g)])
    vals = torch.randn(nnz, generator=g, dtype=dtype)
    dense = torch.randn(k, m, generator=g, dtype=dtype).t()  # (strided)
    s = torch.sparse_coo_tensor(idx, vals, (n, m))
    for a in (s, s.coalesce(), s.coalesce().to_sparse_csr()):
        av, dv = vk(a, dense)
        got = torch.mm(av, dv)
        coo = av.to_sparse() if av.layout != torch.sparse_coo else av
        i, v = coo._indices(), coo._values()
        want = torch.zeros(n, k, device="vk", dtype=dtype).index_add_(0, i[0], dv[i[1]] * v.unsqueeze(1))
        assert torch.equal(got.cpu(), want.cpu())
        same(got, a.to_dense() @ dense, 1e-4 if dtype == torch.float32 else 1e-10)
    # dense @ sparse (the sparse matrix transposed: uncoalesced) and addmm
    x = torch.randn(k, n, generator=g, dtype=dtype)
    same(torch.mm(*vk(x, s)), x @ s.to_dense(), 1e-4 if dtype == torch.float32 else 1e-10)
    bias = torch.randn(n, k, generator=g, dtype=dtype)
    same(torch.addmm(*vk(bias, s, dense), beta=0.5, alpha=2), torch.addmm(bias, s.to_dense(), dense, beta=0.5, alpha=2),
         1e-4 if dtype == torch.float32 else 1e-10)


def test_sparse_dense_product_routes():
    # (developer switch: gathered rows and sums for every dtype; the product
    # tests in a fresh process)
    import os
    import subprocess
    import sys

    if "TORCH_VK_SPMM" in os.environ:
        pytest.skip("the switch is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_sparse_dense_product_by_rows or test_sparse_matrix_products or test_csr"],
                         env=dict(os.environ, TORCH_VK_SPMM="0"), capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]

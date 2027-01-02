"""Dense linear algebra on "vk" vs the CPU."""

import contextlib
import itertools
import math

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, NUMERIC, WIDE, check, make, make_complex, on_gpu


LA_SIZES = [130, 200, 333]  # >= 128 takes the blocked GPU path; 333 is not a multiple of 64


def residual(a, x, b):
    """||A X - B|| / (||A|| ||X||): backward error of a solve."""
    return ((a @ x - b).norm() / (a.norm() * x.norm())).item()


def la_eps(dtype):
    return 1e-12 if dtype == torch.float64 else 1e-4


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("n", LA_SIZES)
def test_lu_factor_solve_inv(dtype, n):
    a, b = make((n, n), dtype, 1), make((n, 3), dtype, 2)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        lu, piv = torch.linalg.lu_factor(va)
        x = torch.linalg.solve(va, vb)
        xv = torch.linalg.solve(va, vb[:, 0])
        inv = torch.linalg.inv(va)
        x2 = torch.linalg.lu_solve(lu, piv, vb)
    wlu, wpiv = torch.linalg.lu_factor(a)
    assert torch.equal(piv.cpu(), wpiv), "same partial-pivoting decisions as LAPACK"
    check(lu, wlu, rtol=1e-8 if dtype == torch.float64 else 1e-3, atol=1e-8 if dtype == torch.float64 else 1e-3)
    assert residual(a, x.cpu(), b) < la_eps(dtype)
    assert residual(a, xv.cpu().unsqueeze(1), b[:, :1]) < la_eps(dtype)
    assert residual(a, x2.cpu(), b) < la_eps(dtype)
    assert residual(a, inv.cpu(), torch.eye(n, dtype=dtype)) < la_eps(dtype)


@pytest.mark.parametrize("dtype", FLOATS)
def test_det_slogdet(dtype):
    a = make((200, 200), dtype, 3) / 10 + torch.eye(200, dtype=dtype)
    with on_gpu():
        d = torch.linalg.det(a.to("vk"))
        sign, logabs = torch.linalg.slogdet(a.to("vk"))
    tol = dict(rtol=1e-9, atol=0) if dtype == torch.float64 else dict(rtol=1e-3, atol=0)
    check(d, torch.linalg.det(a), **tol)
    ws, wl = torch.linalg.slogdet(a)
    check(sign, ws)
    check(logabs, wl, **tol)


def test_singular_matrix_reports_info():
    a = make((150, 150), WIDE)
    a[:, 7] = 0  # singular
    with on_gpu():
        lu, piv, info = torch.linalg.lu_factor_ex(a.to("vk"))
    assert info.item() > 0
    with pytest.raises(torch.linalg.LinAlgError):
        torch.linalg.inv(a.to("vk"))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("n", LA_SIZES)
def test_cholesky(dtype, n):
    m = make((n, n), dtype, 4)
    spd = m @ m.T + n * torch.eye(n, dtype=dtype)
    with on_gpu():
        l = torch.linalg.cholesky(spd.to("vk"))
        u = torch.linalg.cholesky(spd.to("vk"), upper=True)
    tol = dict(rtol=1e-10, atol=1e-10) if dtype == torch.float64 else dict(rtol=1e-4, atol=1e-4)
    check(l, torch.linalg.cholesky(spd), **tol)
    check(u, torch.linalg.cholesky(spd, upper=True), **tol)
    bad = spd.clone()
    bad[100, 100] = -1e6
    with on_gpu():
        _, info = torch.linalg.cholesky_ex(bad.to("vk"))
    assert info.item() == torch.linalg.cholesky_ex(bad)[1].item() > 0


@pytest.mark.float64
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_solve_triangular(upper, unit):
    n = 333
    t = make((n, n), torch.float64, 5) / n + torch.eye(n, dtype=torch.float64) * 2
    t = t.triu() if upper else t.tril()
    b = make((n, 4), torch.float64, 6)
    with on_gpu():
        x = torch.linalg.solve_triangular(t.to("vk"), b.to("vk"), upper=upper, unitriangular=unit)
    check(x, torch.linalg.solve_triangular(t, b, upper=upper, unitriangular=unit), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(1, 65, 1), (2, 130, 3), (1, 200, 8), (3, 129, 9), (1, 300, 64), (2, 100, 70),
                                   (1, 300, 100), (2, 260, 130), (3, 200, 1)])
def test_solve_triangular_shapes_and_layouts(dtype, shape):
    # Right-hand sides up to 64 columns (128 on AMD) with matrices of more
    # than one 64 x 64 block take shaders/trsv.slang; others block inverses
    # and products (M131, M188). Row- and column-major matrices (lu_factor's
    # are column-major), both sides, both triangles, unit diagonals.
    B, n, k = shape
    tol = dict(rtol=1e-9, atol=1e-9) if dtype in (torch.float64, torch.complex128) else dict(rtol=2e-4, atol=2e-4)
    mk = make_complex if dtype.is_complex else make
    a = mk((B, n, n), dtype, 7) / n + 2 * torch.eye(n, dtype=dtype)
    b = mk((B, n, k), dtype, 8)
    for upper, unit, left, colmajor in itertools.product([False, True], [False, True], [True, False], [False, True]):
        am = a.mT.contiguous().mT if colmajor else a
        bb = b if left else b.mT
        with on_gpu():
            x = torch.linalg.solve_triangular(am.to("vk"), bb.to("vk"), upper=upper, left=left, unitriangular=unit)
        check(x, torch.linalg.solve_triangular(am, bb, upper=upper, left=left, unitriangular=unit), **tol)
    lu, piv = torch.linalg.lu_factor(mk((n, n), dtype, 9))
    rhs = mk((n, k), dtype, 10)
    for adjoint in (False, True):
        with on_gpu():
            x = torch.linalg.lu_solve(lu.to("vk"), piv.to("vk"), rhs.to("vk"), adjoint=adjoint)
        check(x, torch.linalg.lu_solve(lu, piv, rhs, adjoint=adjoint), rtol=tol["rtol"] * 100, atol=tol["atol"] * 100)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(5, 1, 1), (40, 3, 2), (7, 16, 16), (9, 33, 5), (4, 64, 1), (3, 64, 8), (2, 64, 9),
                                   (2, 20, 40)])
def test_lu_solve_small(dtype, shape):
    # (at most 64 rows and two workgroups' columns: interchanges and both
    # substitutions in one dispatch, M184, and so the adjoint, M231, also
    # solve's backward and left=False; (2, 64, 9) and (2, 20, 40) have too
    # many columns and take the block inverses' products, as (5, 1, 1) does
    # except on AMD GPUs)
    B, n, k = shape
    tol = dict(rtol=1e-9, atol=1e-9) if dtype in (torch.float64, torch.complex128) else dict(rtol=2e-4, atol=2e-4)
    tol = dict(rtol=tol["rtol"] * 100, atol=tol["atol"] * 100)
    mk = make_complex if dtype.is_complex else make
    a = mk((B, n, n), dtype, 11)
    rhs = mk((B, n, k), dtype, 12)
    lu, piv = torch.linalg.lu_factor(a)
    va = a.to("vk").requires_grad_()
    vr = rhs.to("vk").requires_grad_()
    with on_gpu():
        x = torch.linalg.lu_solve(lu.to("vk"), piv.to("vk"), rhs.to("vk"))
        xa = torch.linalg.lu_solve(lu.to("vk"), piv.to("vk"), rhs.to("vk"), adjoint=True)
        xr = torch.linalg.solve(a.to("vk"), rhs.mT.to("vk"), left=False)
        s = torch.linalg.solve(va, vr)
        s.abs().sum().backward()
    check(x, torch.linalg.lu_solve(lu, piv, rhs), **tol)
    check(xa, torch.linalg.lu_solve(lu, piv, rhs, adjoint=True), **tol)
    check(xr, torch.linalg.solve(a, rhs.mT, left=False), **tol)
    ca, cr = a.clone().requires_grad_(), rhs.clone().requires_grad_()
    cs = torch.linalg.solve(ca, cr)
    cs.abs().sum().backward()
    check(s.detach(), cs.detach(), **tol)
    check(va.grad, ca.grad, **tol)
    check(vr.grad, cr.grad, **tol)


def test_lu_solve_small_broadcast_batch():
    # (one matrix against more right-hand sides than a dispatch takes
    # workgroups: the block inverses' products take it, M184)
    a = make((1, 4, 4), torch.float32, 13) + 4 * torch.eye(4)
    rhs = make((70000, 4, 1), torch.float32, 14)
    with on_gpu():
        s = torch.linalg.solve(a.to("vk"), rhs.to("vk"))
    check(s, torch.linalg.solve(a, rhs), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("route", [{"TORCH_VK_TRSV_COLS": "0"}, {"TORCH_VK_TRSV_COLS": "0", "TORCH_VK_TRSM_FUSED": "0"},
                                   {"TORCH_VK_TRSV_COLS": "100000"}, {"TORCH_VK_TRI_INV_SHARED": "0"},
                                   {"TORCH_VK_LU_SOLVE_SMALL": "0"}, {"TORCH_VK_LU_SOLVE_ADJOINT": "0"}],
                         ids=["products", "products_unfused", "substitution", "tri_inv_global", "lu_solve_small",
                              "lu_solve_adjoint_by_triangles"])
def test_solve_triangular_routes(route):
    # (developer switches: block inverses and products for every solve, with
    # the inverses in one launch or (unfused) one per block; or substitution
    # for every solve of more than one block; or small LU solves, or only
    # their adjoints, by the triangles (M184, M231); the solve tests above in
    # a fresh process)
    import os
    import subprocess
    import sys

    if any(k in os.environ for k in route):
        pytest.skip("the switch is set: the tests above take that route already")
    # (not this test, which "test_solve_triangular" names too: each run of it
    # would start the solve tests again for every route whose switch it lacks)
    sel = ("(test_solve_triangular or test_lu_factor_solve_inv or test_cholesky or test_lu_solve_small)"
           " and not test_solve_triangular_routes")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k", sel],
                         env=dict(os.environ, **route), capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


_BLOCK_INVERSES = r"""
import sys, torch, torch_vulkan
g = torch.Generator().manual_seed(0)
out = {}
wide = bool(torch_vulkan._native.capabilities() & 1)  # (float64 arithmetic)
for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
    for B, n in ((1, 1), (5, 3), (7, 16), (3, 31), (2, 45), (4, 46), (3, 63), (2, 64), (2, 100)):
        a = torch.randn(B, n, n, generator=g, dtype=torch.float64).to(dt) + 4 * torch.eye(n, dtype=dt)
        b = torch.randn(B, n, 2, generator=g, dtype=torch.float64).to(dt)
        a, b = a.to("vk"), b.to("vk")
        for up in (False, True):
            for unit in (False, True):
                t = a.triu() if up else a.tril()
                out[f"{dt} {n} {up} {unit}"] = torch.linalg.solve_triangular(t, b, upper=up, unitriangular=unit).cpu()
        out[f"{dt} {n} inv"] = torch.linalg.inv(a).cpu()
        out[f"{dt} {n} lu"] = torch.linalg.lu_factor(a)[0].cpu()
torch.save(out, sys.argv[1])
"""


def test_block_inverses_in_shared_memory_match_tri_inv(tmp_path):
    # Block inverses (triangular solves, inv, blocked LU) through
    # shaders/trinv.slang, with the columns in shared memory, give
    # factor.slang's TRI_INV results bit for bit (M195); TORCH_VK_TRI_INV_SHARED=0
    # forces TRI_INV, as on devices without the shared memory.
    import os
    import subprocess
    import sys

    res = []
    for flag in ("1", "0"):
        path = tmp_path / f"out{flag}.pt"
        run = subprocess.run([sys.executable, "-c", _BLOCK_INVERSES, str(path)], capture_output=True, text=True,
                             env=dict(os.environ, TORCH_VK_TRI_INV_SHARED=flag), timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        res.append(torch.load(path))
    for k in res[0]:
        assert res[0][k].numpy().tobytes() == res[1][k].numpy().tobytes(), k


@pytest.mark.parametrize("dtype", NUMERIC + [torch.bool, torch.complex64])
@pytest.mark.parametrize("diagonal", [0, 2, -3])
def test_tril_triu(dtype, diagonal):
    x = make((3, 7, 9), dtype) if not dtype.is_complex else make_complex((3, 7, 9), dtype)
    v = x.to("vk")
    with on_gpu():
        results = [v.tril(diagonal), v.triu(diagonal), v.transpose(1, 2).triu(diagonal)]
        w = v.clone()
        w.tril_(diagonal)
    for got, want in zip(results + [w], [x.tril(diagonal), x.triu(diagonal), x.transpose(1, 2).triu(diagonal), x.tril(diagonal)]):
        check(got, want)


# (the feature bit the bits kernel needs: 2 int16, 8 int8, as capabilities())
_NARROW = {torch.float16: 2, torch.bfloat16: 2, torch.int16: 2, torch.int8: 8, torch.uint8: 8,
           torch.float8_e4m3fn: 8}


@pytest.mark.parametrize("dtype", list(_NARROW), ids=str)
def test_tril_triu_narrow_dtypes_one_launch(dtype):
    # 1- and 2-byte dtypes move their bits through triangle_b8 / triangle_b2
    # (zero is all zero bits): one launch, not a widening copy, the wider
    # kernel and a narrowing copy (M125). The CPU's bits, NaN payloads and
    # signed zeros included.
    if not tv._native.capabilities() & _NARROW[dtype]:
        pytest.skip("no 8- or 16-bit integer kernels on this device")
    g = torch.Generator().manual_seed(5)
    bits = torch.randint(-128 if dtype.itemsize == 1 else -32768, 128 if dtype.itemsize == 1 else 32768,
                         (3, 7, 9), generator=g, dtype=torch.int8 if dtype.itemsize == 1 else torch.int16)
    x = bits.view(dtype)
    v = x.to("vk")
    for diagonal in (0, 2, -3):
        for f in (lambda t: t.tril(diagonal), lambda t: t.triu(diagonal), lambda t: t.transpose(1, 2).triu(diagonal)):
            with on_gpu():
                f(v)
                tv.synchronize()
                before = tv._native.dispatch_count()
                got = f(v)
                tv.synchronize()
                launches = tv._native.dispatch_count() - before
            assert launches == 1
            assert got.dtype == dtype
            # (the CPU's tril of the bits, as it has no float8 tril: zero is
            # all zero bits in each of these dtypes)
            assert torch.equal(got.cpu().view(bits.dtype), f(bits))
            if dtype in (torch.float16, torch.bfloat16):
                assert torch.equal(got.cpu().view(bits.dtype), f(x).view(bits.dtype))
    with on_gpu():
        w = v.clone()
        w.tril_(1)
    assert torch.equal(w.cpu().view(bits.dtype), bits.tril(1))


@pytest.mark.float64
def test_small_and_batched_linalg_use_cpu_correctly():
    a = make((4, 50, 50), torch.float64) + 50 * torch.eye(50, dtype=torch.float64)
    check(torch.linalg.inv(a.to("vk")), torch.linalg.inv(a), rtol=1e-10, atol=1e-10)
    q, r = torch.linalg.qr(a[0].to("vk"))  # QR stays on the CPU in this milestone
    check(q @ r, a[0], rtol=1e-10, atol=1e-10)

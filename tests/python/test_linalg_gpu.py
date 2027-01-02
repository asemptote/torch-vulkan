"""Linear algebra entirely on the GPU (M13): every size, batches, QR, eigh, SVD,
least squares. Eigenvectors and singular vectors are unique only up to sign,
so those are checked by reconstruction and orthonormality."""

import pytest
import torch

from _util import COMPLEX, check, make, make_complex, on_gpu

FLOATS = [torch.float32, torch.float64]


def tol(dtype, scale=1.0):
    return dict(rtol=1e-4 * scale, atol=1e-4 * scale) if dtype == torch.float32 else dict(rtol=1e-10 * scale,
                                                                                          atol=1e-10 * scale)


def well_conditioned(shape, dtype, seed=0):
    a = make(shape, dtype, seed)
    return a + shape[-1] * torch.eye(shape[-1], dtype=dtype)


def spd(shape, dtype, seed=0):
    a = make(shape, dtype, seed)
    return a @ a.transpose(-2, -1) + shape[-1] * torch.eye(shape[-1], dtype=dtype)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(3, 3), (1, 1), (4, 5, 5), (2, 3, 70, 70), (130, 130)])
def test_lu_family(dtype, shape):
    a = well_conditioned(shape, dtype)
    b = make(shape[:-1] + (3,), dtype, 1)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        got = [torch.linalg.solve(va, vb), torch.linalg.inv(va), torch.linalg.det(va), torch.linalg.slogdet(va),
               torch.linalg.lu_factor(va), torch.linalg.lu_solve(*torch.linalg.lu_factor(va), vb),
               torch.linalg.lu_solve(*torch.linalg.lu_factor(va), vb, adjoint=True),
               torch.linalg.solve(va, vb.transpose(-2, -1), left=False) if shape[-1] == 3 else None]
    want = [torch.linalg.solve(a, b), torch.linalg.inv(a), torch.linalg.det(a), torch.linalg.slogdet(a),
            torch.linalg.lu_factor(a), torch.linalg.lu_solve(*torch.linalg.lu_factor(a), b),
            torch.linalg.lu_solve(*torch.linalg.lu_factor(a), b, adjoint=True),
            torch.linalg.solve(a, b.transpose(-2, -1), left=False) if shape[-1] == 3 else None]
    for g, w in zip(got, want):
        if w is None:
            continue
        for x, y in zip(g if isinstance(g, tuple) else (g,), w if isinstance(w, tuple) else (w,)):
            check(x, y, **tol(dtype, 10))


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("case", ["random", "ties", "zero column", "zeros", "no pivoting"])
@pytest.mark.parametrize("shape", [(300, 300), (2, 130, 130), (200, 90), (90, 200), (4, 256, 256), (6, 100, 48),
                                   (2, 520, 70)])
def test_lu_panel_pivots(dtype, case, shape):
    # the panel over many workgroups (shaders/getrf.slang; 32 rows each, rows
    # kept in place and swapped after the panel), short panels on one
    # workgroup (PANEL: up to 128 rows, 256 for 4 or more matrices; M133),
    # and on AMD taller ones on one workgroup a strip at a time
    # (shaders/getrf_tall.slang, 1, 2 or 4 rows a thread; M187): LAPACK's
    # pivots (the lowest position on ties), info and factors
    a = make_complex(shape, dtype, 5) if dtype.is_complex else make(shape, dtype, 5)
    if case == "ties":
        # (seeded: torch seeds its CPU generator anew in each process, so an
        # unseeded input could not be rebuilt after a failure)
        a = torch.randint(-2, 3, shape, generator=torch.Generator().manual_seed(5)).to(dtype)
    elif case == "zero column":
        a[..., 40] = 0
    elif case == "zeros":
        a = torch.zeros(shape, dtype=dtype)
    elif case == "no pivoting":
        n = min(shape[-2:])
        a[..., :n, :n] += n * torch.eye(n, dtype=dtype)
    pivot = case != "no pivoting"
    with on_gpu():
        vlu, vpiv, vinfo = torch.linalg.lu_factor_ex(a.to("vk"), pivot=pivot)
    lu, piv, info = vlu.cpu(), vpiv.cpu(), vinfo.cpu()
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    if pivot:
        wlu, wpiv, winfo = torch.linalg.lu_factor_ex(a)
        assert torch.equal(info, winfo)
        if case != "ties":  # (integer entries: later pivots can tie within rounding)
            assert torch.equal(piv, wpiv)
            check(vlu, wlu, **tol(real, 100))
    else:
        assert torch.equal(piv, torch.arange(1, piv.shape[-1] + 1, dtype=piv.dtype).expand_as(piv))
    P, L, U = torch.lu_unpack(lu, piv)
    size = max(float(a.abs().max()), 1.0)
    torch.testing.assert_close((P @ L @ U) / size, a / size, **tol(real, 100))


def sylvester_hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("n", [16, 64, 256, 512, 1024])
@pytest.mark.parametrize("permuted", [False, True])
def test_lu_exact_ties(dtype, n, permuted):
    # Hadamard matrices (entries +-1): every step's pivot column has exact
    # ties, and the eliminations stay exact (multipliers 0 or +-1, entries
    # powers of two), so every route must give LAPACK's pivots (the lowest
    # position among the largest), info and factors exactly, whatever the
    # GPU's rounding or its subgroups. (Random matrices' near-ties can go
    # either way: CPU LAPACK's own pivots differ between CPUs, M187.)
    a = sylvester_hadamard(n)
    if permuted:
        a = a[torch.randperm(n, generator=torch.Generator().manual_seed(n))]
    a = a.to(dtype)
    with on_gpu():
        vlu, vpiv, vinfo = torch.linalg.lu_factor_ex(a.to("vk"))
    wlu, wpiv, winfo = torch.linalg.lu_factor_ex(a)
    assert torch.equal(vpiv.cpu(), wpiv)
    assert torch.equal(vinfo.cpu(), winfo)
    assert torch.equal(vlu.cpu(), wlu)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("case", ["random", "ties", "zero column", "zeros", "no pivoting"])
@pytest.mark.parametrize("shape", [(1, 1), (5, 2, 2), (300, 8, 8), (7, 16, 16), (5, 3, 16), (3, 33, 33), (3, 64, 64),
                                   (64, 10), (10, 64), (2, 5, 7), (2, 7, 5), (2, 65, 64), (5, 17, 17)])
def test_lu_small_pivots(dtype, case, shape):
    # matrices of at most 16 rows and columns, or of 64 when fewer than 4, in
    # one dispatch, several to a workgroup (getrf.slang's SMALL, M185;
    # (2, 65, 64) and (5, 17, 17) take the panels): LAPACK's pivots, info
    # and factors, as test_lu_panel_pivots
    a = make_complex(shape, dtype, 6) if dtype.is_complex else make(shape, dtype, 6)
    n = min(shape[-2:])
    if case == "ties":
        a = torch.randint(-2, 3, shape, generator=torch.Generator().manual_seed(7)).to(dtype)
    elif case == "zero column":
        a[..., n // 2] = 0
    elif case == "zeros":
        a = torch.zeros(shape, dtype=dtype)
    elif case == "no pivoting":
        a[..., :n, :n] += n * torch.eye(n, dtype=dtype)
    pivot = case != "no pivoting"
    with on_gpu():
        vlu, vpiv, vinfo = torch.linalg.lu_factor_ex(a.to("vk"), pivot=pivot)
    lu, piv, info = vlu.cpu(), vpiv.cpu(), vinfo.cpu()
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    if pivot:
        wlu, wpiv, winfo = torch.linalg.lu_factor_ex(a)
        if case != "ties":  # (small integer matrices, some singular: a zero pivot or a rounding error)
            assert torch.equal(info, winfo)
            assert torch.equal(piv, wpiv)
            check(vlu, wlu, **tol(real, 100))
    else:
        assert torch.equal(piv, torch.arange(1, piv.shape[-1] + 1, dtype=piv.dtype).expand_as(piv))
    P, L, U = torch.lu_unpack(lu, piv)
    size = max(float(a.abs().max()), 1.0)
    torch.testing.assert_close((P @ L @ U) / size, a / size, **tol(real, 100))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(5, 3), (3, 6), (2, 7, 7), (80, 70)])
def test_rectangular_lu_and_unpack(dtype, shape):
    a = make(shape, dtype)
    with on_gpu():
        P, L, U = torch.linalg.lu(a.to("vk"))
        lu, piv = torch.linalg.lu_factor(a.to("vk")) if shape[-1] == shape[-2] else (None, None)
    wP, wL, wU = torch.linalg.lu(a)
    for g, w in [(P, wP), (L, wL), (U, wU)]:
        check(g, w, **tol(dtype, 10))
    if lu is not None:
        with on_gpu():
            up = torch.lu_unpack(lu, piv)
        for g, w in zip(up, torch.lu_unpack(*torch.linalg.lu_factor(a))):
            check(g, w, **tol(dtype, 10))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(4, 4), (3, 6, 6), (100, 100)])
def test_cholesky_family_and_triangular(dtype, shape):
    a = spd(shape, dtype)
    b = make(shape[:-1] + (2,), dtype, 1)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        L = torch.linalg.cholesky(va)
        U = torch.linalg.cholesky(va, upper=True)
        got = [L, U, torch.cholesky_solve(vb, L), torch.cholesky_inverse(L), torch.cholesky_inverse(U, upper=True),
               torch.linalg.solve_triangular(L, vb, upper=False),
               torch.linalg.solve_triangular(U, vb.transpose(-2, -1), upper=True, left=False),
               torch.linalg.solve_triangular(L, vb, upper=False, unitriangular=True)]
    wL, wU = torch.linalg.cholesky(a), torch.linalg.cholesky(a, upper=True)
    want = [wL, wU, torch.cholesky_solve(b, wL), torch.cholesky_inverse(wL), torch.cholesky_inverse(wU, upper=True),
            torch.linalg.solve_triangular(wL, b, upper=False),
            torch.linalg.solve_triangular(wU, b.transpose(-2, -1), upper=True, left=False),
            torch.linalg.solve_triangular(wL, b, upper=False, unitriangular=True)]
    for g, w in zip(got, want):
        check(g, w, **tol(dtype, 10))
    bad = a.clone()
    bad[..., 1, 1] = -1
    with on_gpu():
        _, info = torch.linalg.cholesky_ex(bad.to("vk"))
    check(info, torch.linalg.cholesky_ex(bad)[1])


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(6, 4), (4, 6), (3, 5, 5), (90, 70), (70, 130), (600, 70)])
def test_qr_family(dtype, shape):
    a = make(shape, dtype)
    va = a.to("vk")
    with on_gpu():
        got = [torch.linalg.qr(va), torch.linalg.qr(va, mode="complete"), torch.linalg.qr(va, mode="r")[1],
               torch.geqrf(va)]
        qr, tau = got[-1]
        k = min(shape[-2:])
        hp = torch.linalg.householder_product(qr[..., :k], tau)
        c = make(shape[:-2] + (shape[-2], 3), dtype, 2).to("vk")
        om = [torch.ormqr(qr, tau, c), torch.ormqr(qr, tau, c, transpose=True)]
    want = [torch.linalg.qr(a), torch.linalg.qr(a, mode="complete"), torch.linalg.qr(a, mode="r")[1], torch.geqrf(a)]
    wqr, wtau = want[-1]
    wc = c.cpu()
    for g, w in zip(got, want):
        for x, y in zip(g if isinstance(g, tuple) else (g,), w if isinstance(w, tuple) else (w,)):
            check(x, y, **tol(dtype, 10))
    check(hp, torch.linalg.householder_product(wqr[..., :k], wtau), **tol(dtype, 10))
    check(om[0], torch.ormqr(wqr, wtau, wc), **tol(dtype, 10))
    check(om[1], torch.ormqr(wqr, wtau, wc, transpose=True), **tol(dtype, 10))


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(6, 4, 4), (5, 17, 9), (5, 9, 17), (4, 1, 5), (4, 5, 1), (3, 64, 64), (2, 64, 33),
                                   (2, 33, 64), (13, 64, 64), (257, 64, 64), (300, 64, 64), (301, 64, 33)])
def test_qr_small(dtype, shape):
    # the whole QR of up to 64 rows and 64 columns in one dispatch, four
    # matrices a workgroup (geqrf.slang's SMALL, M228); 300 of 64 x 64: two
    # dispatches of at most 256 matrices. Batches that leave the last
    # workgroup partly filled, the last matrix at the end of its own
    # allocation: a lane past a matrix's rows must not read beyond it (a
    # select's load; latrd's SMALL lost the AMD iGPU's device so, M227)
    if shape[0] > 256 and dtype != torch.float32:
        pytest.skip("one dtype is enough for the largest batch")
    a = (make_complex if dtype.is_complex else make)(shape, dtype)
    va = a.to("vk")
    with on_gpu():
        qr, tau = torch.geqrf(va)
        q, r = torch.linalg.qr(va)
    wqr, wtau = torch.geqrf(a)
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    check(qr, wqr, **tol(real, 10))
    check(tau, wtau, **tol(real, 10))
    q, r = q.cpu(), r.cpu()
    torch.testing.assert_close(q @ r, a, **tol(real, 10))
    k = min(shape[-2:])
    torch.testing.assert_close(q.mH @ q, torch.eye(k, dtype=dtype).expand(shape[0], k, k), **tol(real, 10))


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("shape", [(64, 64), (600, 70)])
def test_qr_subnormal_columns(dtype, shape):
    # Below the diagonal only subnormals (flushed to zero by some GPUs): each
    # workgroup's part of a column's norm has a subnormal largest entry, which
    # once made a reflector NaN (M181). R is the upper triangle, Q the identity.
    torch.manual_seed(0)
    a = torch.randn(shape, dtype=dtype)
    a = a.triu() + 1e-41 * torch.randn(shape, dtype=dtype).tril(-1)
    with on_gpu():
        q, r = torch.linalg.qr(a.to("vk"))
    q, r = q.cpu(), r.cpu()
    assert torch.isfinite(torch.view_as_real(q) if q.is_complex() else q).all()
    assert torch.isfinite(torch.view_as_real(r) if r.is_complex() else r).all()
    torch.testing.assert_close(r.abs(), a.triu()[: r.shape[0]].abs(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.abs(), torch.eye(*q.shape, dtype=torch.float32), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(5, 5), (2, 9, 9), (64, 64), (1, 1)])
def test_eigh(dtype, shape):
    a = make(shape, dtype)
    a = a + a.transpose(-2, -1)
    va = a.to("vk")
    with on_gpu():
        w, v = torch.linalg.eigh(va)
        wu, _ = torch.linalg.eigh(va, UPLO="U")
        vals = torch.linalg.eigvalsh(va)
    ww = torch.linalg.eigvalsh(a)
    for x in (w, wu, vals):
        check(x, ww, **tol(dtype, 10))
    w, v = w.cpu(), v.cpu()
    eye = torch.eye(shape[-1], dtype=dtype).expand_as(a)
    check_close(v.transpose(-2, -1) @ v, eye, dtype)
    check_close(a @ v, v * w.unsqueeze(-2), dtype)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(300, 3, 3), (7, 2, 2), (65535, 3, 3)])
def test_eigh_small_batches(dtype, shape):
    # 3 x 3: Jacobi with the sweeps in the kernel (EIG_SMALL, M183), up to
    # the most matrices one dispatch takes; 2 x 2: a dispatch per half round
    if shape[0] > 300 and dtype != torch.float32:
        pytest.skip("one dtype is enough for the largest batch")
    gen = make_complex if dtype.is_complex else make
    a = hermitian(gen(shape, dtype, 3), False)
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    with on_gpu():
        w, v = torch.linalg.eigh(a.to("vk"))
    w, v = w.cpu(), v.cpu()
    check_close(w, torch.linalg.eigvalsh(a), real, 100)
    eye = torch.eye(shape[-1], dtype=dtype).expand_as(a)
    check_close(v.mH @ v, eye, real, 100)
    check_close(a @ v, v * w.unsqueeze(-2).to(dtype), real, 100)


def test_eigh_small_route():
    # (developer switch: Jacobi with a dispatch per half round, M183; the
    # tests above in a fresh process)
    import os
    import subprocess
    import sys

    if os.environ.get("TORCH_VK_EIGH_SMALL"):
        pytest.skip("TORCH_VK_EIGH_SMALL is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_eigh and not test_eigh_small_route"],
                         env=dict(os.environ, TORCH_VK_EIGH_SMALL="0"), capture_output=True, text=True, timeout=1200)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(6, 4, 4), (5, 17, 17), (3, 33, 33), (2, 64, 64), (13, 64, 64), (257, 64, 64),
                                   (300, 64, 64), (301, 17, 17)])
def test_eigh_reduce_small(dtype, shape):
    # the tridiagonal reduction of up to 64 rows in one dispatch, four
    # matrices a workgroup (latrd.slang's SMALL, M227); 300 of 64 rows: two
    # dispatches of at most 256 matrices. Batches that leave the last
    # workgroup, and of QL's PACKED the last lanes, partly filled, the last
    # matrix at the end of its own allocation: a lane past a matrix's rows
    # once read beyond it (a select's load) and lost the AMD iGPU's device
    if shape[0] > 256 and dtype != torch.float32:
        pytest.skip("one dtype is enough for the largest batch")
    gen = make_complex if dtype.is_complex else make
    a = hermitian(gen(shape, dtype, 3), False)
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    with on_gpu():
        w, v = torch.linalg.eigh(a.to("vk"))
    w, v = w.cpu(), v.cpu()
    check_close(w, torch.linalg.eigvalsh(a), real, 100)
    eye = torch.eye(shape[-1], dtype=dtype).expand_as(a)
    check_close(v.mH @ v, eye, real, 100)
    check_close(a @ v, v * w.unsqueeze(-2).to(dtype), real, 100)


def hermitian(a, upper):
    t = a.triu(1) if upper else a.tril(-1)
    return t + t.mH + torch.diag_embed(a.diagonal(0, -2, -1).real.to(a.dtype))


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(4, 4), (33, 33), (3, 40, 40), (130, 130)])
def test_eigh_tridiagonal(dtype, shape):
    # n >= 4: Householder reduction (shaders/latrd.slang) and implicit QL
    # with its rotations logged and applied to Z^T (divide and conquer from
    # 64 up), then Q Z
    a = make_complex(shape, dtype, 1) if dtype.is_complex else make(shape, dtype, 1)
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    n = shape[-1]
    va = a.to("vk")
    for upper in (False, True):
        uplo = "U" if upper else "L"
        with on_gpu():
            w, v = torch.linalg.eigh(va, UPLO=uplo)
            vals = torch.linalg.eigvalsh(va, UPLO=uplo)
        h = hermitian(a, upper)
        want = torch.linalg.eigvalsh(h)
        check(w, want, **tol(real, n))
        check(vals, want, **tol(real, n))
        w, v = w.cpu(), v.cpu()
        eye = torch.eye(n, dtype=dtype).expand_as(h)
        check_close(v.mH @ v, eye, real, n)
        check_close(h @ v, v * w.unsqueeze(-2).to(dtype), real, n)


@pytest.mark.parametrize("dtype,n", [(torch.float64, 520), (torch.float32, 1030)])
def test_eigh_tridiagonal_large(dtype, n):
    # divide and conquer (with TORCH_VK_EIGH_QL, past shaders/tridiag.slang's
    # QL_SHARED, QL iterating on d and e in global memory, in passes of
    # bounded work: #118)
    a = make((n, n), dtype, 2)
    h = hermitian(a, False)
    with on_gpu():
        vals = torch.linalg.eigvalsh(a.to("vk"))
    check(vals, torch.linalg.eigvalsh(h), **tol(dtype, n))
    if dtype == torch.float64:
        with on_gpu():
            w, v = torch.linalg.eigh(a.to("vk"))
        w, v = w.cpu(), v.cpu()
        check_close(v.mT @ v, torch.eye(n, dtype=dtype), dtype, n)
        check_close(h @ v, v * w.unsqueeze(-2), dtype, n)


@pytest.mark.parametrize("dtype", FLOATS)
def test_eigh_tridiagonal_degenerate(dtype):
    # repeated, zero and widely scaled eigenvalues, and already (tri)diagonal input
    n = 40
    q, _ = torch.linalg.qr(make((n, n), dtype, 3))
    lam = torch.cat([torch.full((10,), 2.0), torch.zeros(10), torch.linspace(-1, 1, 10), torch.logspace(-6, 6, 10)])
    cases = [torch.eye(n, dtype=dtype), torch.zeros(n, n, dtype=dtype), (q * lam.to(dtype)) @ q.mT,
             torch.diag(torch.arange(n, dtype=dtype)) + torch.diag(torch.ones(n - 1, dtype=dtype), 1) +
             torch.diag(torch.ones(n - 1, dtype=dtype), -1)]
    for a in cases:
        a = (a + a.mT) / 2
        with on_gpu():
            w, v = torch.linalg.eigh(a.to("vk"))
        scale = max(1.0, float(a.abs().max()))
        check(w, torch.linalg.eigvalsh(a), **tol(dtype, n * scale))
        w, v = w.cpu(), v.cpu()
        check_close(v.mT @ v, torch.eye(n, dtype=dtype), dtype, n)
        check_close(a @ v, v * w.unsqueeze(-2), dtype, n * scale)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape,magnitude", [((2, 97, 97), 0), ((65, 65), 0), ((70, 70), -1), ((70, 70), 1)])
def test_eigh_blocked_scaled(dtype, shape, magnitude):
    # the blocked reduction's panel boundaries (shaders/latrd.slang, 32
    # columns: 97 ends on a full panel and a 1 x 1 trailing update), and
    # matrices far from unit size (1e-200 / 1e200; 1e-30 / 1e30 in single
    # precision) through divide and conquer, which pads 70 to 72
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    a = make_complex(shape, dtype, 4) if dtype.is_complex else make(shape, dtype, 4)
    a = (a + a.mH) * (10.0 ** (magnitude * (30 if real == torch.float32 else 200)))
    n = shape[-1]
    with on_gpu():
        w, v = torch.linalg.eigh(a.to("vk"))
    want = torch.linalg.eigvalsh(a)
    size = float(want.abs().max())
    check(w / size, want / size, **tol(real, n))
    w, v = w.cpu(), v.cpu()
    eye = torch.eye(n, dtype=dtype).expand_as(a)
    check_close(v.mH @ v, eye, real, n)
    check_close((a @ v) / size, (v * w.unsqueeze(-2).to(dtype)) / size, real, n)


def check_close(x, y, dtype, scale=10.0):
    torch.testing.assert_close(x, y, **tol(dtype, scale))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape,full", [((7, 4), False), ((4, 7), False), ((7, 4), True), ((4, 7), True),
                                        ((3, 6, 6), False), ((50, 30), False), ((1, 1), True)])
def test_svd(dtype, shape, full):
    a = make(shape, dtype)
    va = a.to("vk")
    with on_gpu():
        U, S, Vh = torch.linalg.svd(va, full_matrices=full)
        sv = torch.linalg.svdvals(va)
    wS = torch.linalg.svdvals(a)
    check(S, wS, **tol(dtype, 10))
    check(sv, wS, **tol(dtype, 10))
    U, S, Vh = U.cpu(), S.cpu(), Vh.cpu()
    k = S.shape[-1]
    check_close(U[..., :, :k] @ torch.diag_embed(S) @ Vh[..., :k, :], a, dtype)
    check_close(U.transpose(-2, -1) @ U, torch.eye(U.shape[-1], dtype=dtype).expand(U.shape[:-2] + (U.shape[-1],) * 2), dtype)
    check_close(Vh @ Vh.transpose(-2, -1), torch.eye(Vh.shape[-2], dtype=dtype).expand(Vh.shape[:-2] + (Vh.shape[-2],) * 2), dtype)


@pytest.mark.parametrize("dtype", FLOATS)
def test_svd_rank_deficient(dtype):
    a = make((6, 2), dtype) @ make((2, 5), dtype, 1)  # rank 2
    with on_gpu():
        U, S, Vh = torch.linalg.svd(a.to("vk"))
    U, S, Vh = U.cpu(), S.cpu(), Vh.cpu()
    check_close(S, torch.linalg.svdvals(a), dtype, 100)
    check_close(U.T @ U, torch.eye(6, dtype=dtype), dtype)
    check_close(U[:, :5] @ torch.diag(S) @ Vh, a, dtype, 100)


def mixed_batch(m, n, dtype, hermitian=False):
    # matrices of norms 1e-8 to 1e8, a zero one and a rank-deficient one (and
    # for eigh, one with each eigenvalue repeated): M203's batch
    g = torch.Generator().manual_seed(m * 1000 + n)

    def rand(*s):
        x = torch.randn(*s, generator=g, dtype=torch.float64)
        return x + 1j * torch.randn(*s, generator=g, dtype=torch.float64) if dtype.is_complex else x

    xs = [rand(m, n) * s for s in (1e-8, 1e-3, 1.0, 1e3, 1e8)]
    xs += [torch.zeros_like(xs[0]), rand(m, max(1, min(m, n) // 3)) @ rand(max(1, min(m, n) // 3), n)]
    if hermitian:
        q = torch.linalg.qr(rand(n, n))[0]
        xs = [x + x.mH for x in xs]
        xs.append(q @ torch.diag(torch.tensor([1.0] * (n // 2) + [2.0] * (n - n // 2))).to(q.dtype) @ q.mH)
    return torch.stack(xs).to(dtype)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("op,shape", [("svd", (30, 20)), ("svd", (20, 30)), ("svd", (40, 2)), ("svd", (600, 60)),
                                      ("eigh", (3, 3)), ("eigh", (40, 40)), ("eigh", (80, 80))])
def test_batched_results_independent_of_the_batch(dtype, op, shape):
    # Each matrix's svd / eigh bit for bit the same alone as in a batch of
    # matrices of other scales: Jacobi (SVD_SMALL, SVD_ROUND, EIG_SMALL),
    # bidiagonalisation (polar_orthonormalize), QL and divide and conquer
    # (stedc's merges). The thresholds, steps and products that the batch's
    # worst matrix chose for all before M203.
    a = mixed_batch(*shape, dtype, hermitian=op == "eigh").to("vk")
    f = (lambda x: torch.linalg.svd(x, full_matrices=False)) if op == "svd" else torch.linalg.eigh
    with on_gpu():
        whole = [t.cpu() for t in f(a)]
        for i in range(a.shape[0]):
            alone = [t.cpu() for t in f(a[i:i + 1])]
            for w, x in zip(whole, alone):
                assert w[i].numpy().tobytes() == x[0].numpy().tobytes(), (i, w[i], x[0])


@pytest.mark.parametrize("shape,scale", [((30, 20), 1e17), ((1100, 20), 1e9)])
def test_svd_jacobi_large_columns(shape, scale):
    # Jacobi's test of two columns' orthogonality, |w_p^H w_q| / (|w_p| |w_q|),
    # overflowed as sqrt(|w_p|^2 |w_q|^2) for squared norms past 1e19 in
    # float32: no pair was rotated, and U came out far from orthonormal (M203)
    a = make(shape, torch.float32) * scale
    with on_gpu():
        U, S, Vh = torch.linalg.svd(a.to("vk"), full_matrices=False)
    U, S, Vh = U.cpu().double(), S.cpu().double(), Vh.cpu().double()
    eye = torch.eye(shape[1], dtype=torch.float64)
    assert (U.T @ U - eye).abs().max() < 1e-4
    assert (Vh @ Vh.T - eye).abs().max() < 1e-4
    assert ((U * S) @ Vh - a.double()).abs().max() < 1e-4 * S[0]


@pytest.mark.parametrize("shape", [(0, 40, 40), (2, 0, 50, 70)])
def test_svd_empty_batch(shape):
    # (no matrices of the bidiagonal path's size: PyTorch's test helpers make these)
    a = torch.randn(shape)
    with on_gpu():
        u, s, vh = torch.linalg.svd(a.to("vk"), full_matrices=False)
    wu, ws, wvh = torch.linalg.svd(a, full_matrices=False)
    assert u.shape == wu.shape and s.shape == ws.shape and vh.shape == wvh.shape


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape,full", [((70, 40), False), ((40, 70), True), ((2, 64, 64), False), ((90, 50), True),
                                        ((600, 60), False), ((70, 600), True)])
def test_svd_bidiagonal(dtype, shape, full):
    # from 32 columns up: one-sided Jacobi with the sweeps in the kernel up to
    # 64 columns and 2^15 entries (M182), else bidiagonal reduction, the
    # Golub-Kahan tridiagonal's divide and conquer, back-transforms; random,
    # rank-deficient and zero matrices
    m, n = shape[-2:]
    r = min(m, n) // 4
    lead = shape[:-2]
    gen = make_complex if dtype.is_complex else make
    cases = [gen(shape, dtype, 4),
             gen(lead + (m, r), dtype, 5) @ gen(lead + (r, n), dtype, 6),
             torch.zeros(shape, dtype=dtype)]
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    for a in cases:
        with on_gpu():
            U, S, Vh = torch.linalg.svd(a.to("vk"), full_matrices=full)
        U, S, Vh = U.cpu(), S.cpu(), Vh.cpu()
        scale = max(1.0, float(torch.linalg.svdvals(a).max()))
        check_close(S, torch.linalg.svdvals(a), real, 10 * scale)
        k = S.shape[-1]
        check_close(U[..., :, :k] @ torch.diag_embed(S).to(dtype) @ Vh[..., :k, :], a, real, 10 * scale)
        eye_u = torch.eye(U.shape[-1], dtype=dtype).expand(U.shape[:-2] + (U.shape[-1],) * 2)
        eye_v = torch.eye(Vh.shape[-2], dtype=dtype).expand(Vh.shape[:-2] + (Vh.shape[-2],) * 2)
        check_close(U.mH @ U, eye_u, real)
        check_close(Vh @ Vh.mH, eye_v, real)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(70, 64, 64), (300, 10, 6), (5, 3, 1)])
def test_svd_small_batches(dtype, shape):
    # (one-sided Jacobi with the sweeps in the kernel, M182: 70 matrices of
    # 64 x 64 take three dispatches of up to 8 sweeps each)
    gen = make_complex if dtype.is_complex else make
    a = gen(shape, dtype, 7)
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    with on_gpu():
        U, S, Vh = torch.linalg.svd(a.to("vk"), full_matrices=False)
    U, S, Vh = U.cpu(), S.cpu(), Vh.cpu()
    check_close(S, torch.linalg.svdvals(a), real, 100)
    check_close(U @ torch.diag_embed(S).to(dtype) @ Vh, a, real, 100)
    eye = torch.eye(S.shape[-1], dtype=dtype).expand(S.shape[:-1] + (S.shape[-1],) * 2)
    check_close(U.mH @ U, eye, real)
    check_close(Vh @ Vh.mH, eye, real)


@pytest.mark.parametrize("dtype", FLOATS)
def test_lstsq(dtype):
    for shape in [(8, 3), (3, 8), (2, 6, 4)]:
        a = make(shape, dtype)
        b = make(shape[:-1] + (2,), dtype, 1)
        with on_gpu():
            got = torch.linalg.lstsq(a.to("vk"), b.to("vk"))
            gd = torch.linalg.lstsq(a.to("vk"), b.to("vk"), driver="gelsd")
        want = torch.linalg.lstsq(a, b)
        wd = torch.linalg.lstsq(a, b, driver="gelsd")
        check(got.solution, want.solution, **tol(dtype, 100))
        check(gd.solution, wd.solution, **tol(dtype, 100))
        check(gd.singular_values, wd.singular_values, **tol(dtype, 100))
        check(gd.residuals, wd.residuals, **tol(dtype, 100))
        check(gd.rank, wd.rank)


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape,rhs", [((8, 3), (8, 2)), ((5, 5), (5, 1)), ((3, 8), (3, 2)), ((2, 6, 4), (2, 6, 3)),
                                       ((300, 20, 20), (300, 20, 1)), ((4, 70, 30), (4, 70, 2)), ((6, 4), (6,))])
def test_lstsq_gels(dtype, shape, rhs):
    # driver="gels": QR, full rank assumed, as LAPACK's (M230): tall, square
    # and wide (the least-norm solution), a vector right side
    gen = make_complex if dtype.is_complex else make
    a, b = gen(shape, dtype), gen(rhs, dtype, 1)
    with on_gpu():
        got = torch.linalg.lstsq(a.to("vk"), b.to("vk"), driver="gels")
    want = torch.linalg.lstsq(a, b, driver="gels")
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    check(got.solution, want.solution, **tol(real, 100))
    check(got.residuals, want.residuals, **tol(real, 100))
    assert got.rank.numel() == 0 and got.singular_values.numel() == 0


@pytest.mark.float64
@pytest.mark.parametrize("driver", ["gels", "gelsy", "gelsd", "gelss"])
@pytest.mark.parametrize("shape", [(6, 4), (4, 4), (4, 6), (3, 6, 4)])
def test_lstsq_vector_rhs_shapes(driver, shape):
    # a 1-D right side (a batch of them for a batch of matrices): every
    # output's shape as the CPU's, the residuals' one column included (the
    # SVD route once dropped it, M230)
    a = make(shape, torch.float64)
    b = make(shape[:-1], torch.float64, 1)
    with on_gpu():
        got = torch.linalg.lstsq(a.to("vk"), b.to("vk"), driver=driver)
    want = torch.linalg.lstsq(a, b, driver=driver)
    for name in ("solution", "residuals", "rank", "singular_values"):
        g, w = getattr(got, name), getattr(want, name)
        assert g.shape == w.shape, (name, g.shape, w.shape)
        if w.numel():
            torch.testing.assert_close(g.cpu(), w, rtol=1e-8, atol=1e-8, msg=name)


@pytest.mark.parametrize("dtype", FLOATS)
def test_matrix_exp(dtype):
    a = make((3, 6, 6), dtype) * torch.tensor([0.01, 1.0, 8.0], dtype=dtype).view(3, 1, 1)
    with on_gpu():
        got = torch.linalg.matrix_exp(a.to("vk"))
    check(got, torch.linalg.matrix_exp(a), **tol(dtype, 100))


@pytest.mark.parametrize("switch,value,sel", [
    # (test_eigh_tridiagonal_large: QL in passes of bounded work, since one
    # dispatch of n ~ 1000 lost the device on the HD 530, #118)
    ("TORCH_VK_EIGH_QL", "1", "test_eigh_tridiagonal or test_eigh_blocked_scaled"),
    ("TORCH_VK_SVD_JACOBI", "1", "test_svd_bidiagonal"),
    ("TORCH_VK_SVD_SMALL", "0", "test_svd or test_lstsq"),
    ("TORCH_VK_EIGH_REDUCE_SMALL", "0", "test_eigh"),
    ("TORCH_VK_EIGH_QL_PACKED", "0", "test_eigh"),
], ids=["eigh_ql", "svd_jacobi", "svd_rounds", "eigh_reduce_steps", "eigh_ql_workgroups"])
def test_forced_routes(switch, value, sel):
    # (the developer switches that force the other route for every size: QL
    # instead of divide and conquer, Jacobi instead of bidiagonalisation, and
    # Jacobi a dispatch per round, with bidiagonalisation from 32 columns
    # (M182), through the tests above that otherwise take the defaults; in a
    # fresh process, as they are read once)
    import os
    import subprocess
    import sys

    if os.environ.get(switch):
        pytest.skip(f"{switch} is set: the tests above take the route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          f"({sel}) and not test_forced_routes"],
                         env=dict(os.environ, **{switch: value}), capture_output=True, text=True, timeout=1200)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("switches", [{"TORCH_VK_QR_GROUPS": "1"},
                                      {"TORCH_VK_QR_STEP": "0"},
                                      {"TORCH_VK_QR_STEP": "0", "TORCH_VK_QR_GROUPS": "1"},
                                      {"TORCH_VK_QR_SMALL": "0"},
                                      {"TORCH_VK_QR_SMALL": "1"}],
                         ids=["one_group", "two_dispatches", "two_dispatches_one_group", "small_by_panels",
                              "small_always"])
def test_qr_panel_routes(switches):
    # (developer switches: the QR panel on one workgroup per matrix, taking
    # every chunk of 256 rows (M180), and with two dispatches per column, DOT
    # and UPD, rather than one (M181); small matrices by the panels instead
    # of SMALL (M228), and SMALL for every batch, as on AMD GPUs it is not
    # for many matrices of 48 columns or more (M290); the QR tests above in
    # a fresh process)
    import os
    import subprocess
    import sys

    if any(k in os.environ for k in ("TORCH_VK_QR_GROUPS", "TORCH_VK_QR_STEP", "TORCH_VK_QR_SMALL")):
        pytest.skip("a QR switch is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_qr_family or test_qr_small or test_qr_subnormal or test_lstsq"],
                         env=dict(os.environ, **switches), capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("switches", [{"TORCH_VK_LU_PANEL_ROWS": "0"},
                                      {"TORCH_VK_LU_PANEL_ROWS": "0", "TORCH_VK_LU_GROUPS": "3"},
                                      {"TORCH_VK_LU_GROUPS": "1"},
                                      {"TORCH_VK_LU_SMALL": "0", "TORCH_VK_LU_PANEL_ROWS": "0"},
                                      {"TORCH_VK_LU_SMALL": "0"},
                                      {"TORCH_VK_LU_TALL": "0"},
                                      {"TORCH_VK_LU_TALL": "1"},
                                      {"TORCH_VK_LU_SMALL_SG": "0"},
                                      {"TORCH_VK_LU_SMALL_SG": "1"},
                                      {"TORCH_VK_LU_SMALL_SG": "tree"},
                                      {"TORCH_VK_LU_LANES": "0"},
                                      {"TORCH_VK_LU_LANES": "1"}],
                         ids=["columns", "three_groups", "one_group", "small_by_columns", "small_by_panel", "no_tall",
                              "tall_everywhere", "no_small_subgroups", "small_subgroups_everywhere", "small_subgroups_tree",
                              "no_lanes", "lanes_everywhere"])
def test_lu_panel_routes(switches):
    # (developer switches: a dispatch per column for every panel, and START
    # and STEP on three workgroups or one, each taking several chunks of 32
    # rows (M137); small matrices by the panels instead of SMALL (M185),
    # by PANEL or a dispatch per column; tall panels by START and the STEPs,
    # or on one workgroup on every GPU that can (M187); SMALL with subgroup
    # reductions off, everywhere it can run or with SMALL's tree (M197);
    # LANES off, or for every matrix of at most 64 rows and columns (M291);
    # the LU tests above in a fresh process)
    import os
    import subprocess
    import sys

    if any(k in os.environ for k in switches):
        pytest.skip("a switch is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_lu_panel_pivots or test_lu_small_pivots or test_rectangular_lu or test_lu_exact_ties"],
                         env=dict(os.environ, **switches), capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


_SMALL_SG = r"""
import sys, torch, torch_vulkan
g = torch.Generator().manual_seed(0)
out = {}
wide = bool(torch_vulkan._native.capabilities() & 1)  # (float64 arithmetic)
def hadamard(m, n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < max(m, n):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h[:m, :n]
for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
    # (wider than tall, and more than 32: 3 matrices, SMALL's route without it)
    for B, m, n in ((5, 17, 17), (64, 24, 24), (6, 32, 32), (5, 31, 31), (5, 32, 20), (5, 32, 8), (5, 24, 1),
                    (3, 20, 32), (3, 48, 48), (3, 64, 64)):
        a = torch.randn(B, m, n, generator=g, dtype=torch.float64)
        if dt.is_complex:
            a = torch.complex(a, torch.randn(B, m, n, generator=g, dtype=torch.float64))
        a = a.to(dt)
        b = a.clone()
        b[0, 3, min(1, n - 1)] = float("nan")
        b[1, :, 0] = float("inf")
        b[2, 4, :] = 0
        ints = torch.randint(-2, 3, (B, m, n), generator=g).to(dt)
        ties = hadamard(m, n).to(dt).expand(B, m, n).contiguous()
        for name, x in (("randn", a), ("special", b), ("ints", ints), ("hadamard", ties)):
            lu, piv, info = torch.linalg.lu_factor_ex(x.to("vk"))
            out[f"{dt} {B} {m}x{n} {name}"] = (lu.cpu(), piv.cpu(), info.cpu())
torch.save(out, sys.argv[1])
"""


def test_lu_small_subgroups_match(tmp_path):
    # getrf_small.slang (SMALL with each pivot from subgroup reductions,
    # M197) gives the route without it (=0: PANEL, or SMALL for fewer than
    # 4 matrices) bit for bit, NaN, infinities, zero pivots and exact ties
    # included: with the reductions (TORCH_VK_LU_SMALL_SG=1, wherever it
    # runs) and with SMALL's tree (=tree).
    import os
    import subprocess
    import sys

    res = []
    for flag in ("0", "1", "tree"):
        path = tmp_path / f"out{flag}.pt"
        run = subprocess.run([sys.executable, "-c", _SMALL_SG, str(path)], capture_output=True, text=True,
                             env=dict(os.environ, TORCH_VK_LU_SMALL_SG=flag), timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        res.append(torch.load(path))
    for other in res[1:]:
        for k in res[0]:
            for x, y in zip(res[0][k], other[k]):
                assert x.numpy().tobytes() == y.numpy().tobytes(), k


_LANES = r"""
import sys, torch, torch_vulkan
g = torch.Generator().manual_seed(1)
out = {}
wide = bool(torch_vulkan._native.capabilities() & 1)  # (float64 arithmetic)
def hadamard(m, n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < max(m, n):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h[:m, :n]
for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
    # (square and tall, 33 to 64 rows; batches that leave the last
    # workgroup partly filled, and enough columns in all for LANES's default)
    for B, m, n in ((129, 33, 33), (93, 48, 48), (65, 64, 64), (257, 64, 64), (301, 40, 40), (70, 64, 60), (257, 64, 17)):
        a = torch.randn(B, m, n, generator=g, dtype=torch.float64)
        if dt.is_complex:
            a = torch.complex(a, torch.randn(B, m, n, generator=g, dtype=torch.float64))
        a = a.to(dt)
        b = a.clone()
        b[0, 3, 1] = float("nan")
        b[1, :, 0] = float("inf")
        b[2, 4, :] = 0
        b[3, :, 5] = 0
        ints = torch.randint(-2, 3, (B, m, n), generator=g).to(dt)
        ties = hadamard(m, n).to(dt).expand(B, m, n).contiguous()
        for name, x in (("randn", a), ("special", b), ("ints", ints), ("hadamard", ties)):
            lu, piv, info = torch.linalg.lu_factor_ex(x.to("vk"))
            out[f"{dt} {B} {m}x{n} {name}"] = (lu.cpu(), piv.cpu(), info.cpu())
            if m == n and name in ("randn", "ints"):
                for k in (1, 3, 8):
                    rhs = torch.randn(B, n, k, generator=g, dtype=torch.float64).to(dt)
                    res = torch.linalg.solve_ex(x.to("vk"), rhs.to("vk"))
                    out[f"{dt} {B} {m}x{n} {name} solve {k}"] = tuple(t.cpu() for t in res)
torch.save(out, sys.argv[1])
"""


def test_lu_lanes_match(tmp_path):
    # getrf.slang's LANES (M291) gives the route without it (PANEL and SWAP)
    # bit for bit, NaN, infinities, zero pivots and exact ties included, and
    # its fused solve LU_SOLVE's: LANES off, on (=1: every matrix of at most
    # 64 rows and columns) with the solve apart (TORCH_VK_LU_FUSED=0), and on
    # with the solve fused.
    import os
    import subprocess
    import sys

    res = []
    for env in ({"TORCH_VK_LU_LANES": "0"}, {"TORCH_VK_LU_LANES": "1", "TORCH_VK_LU_FUSED": "0"},
                {"TORCH_VK_LU_LANES": "1"}):
        path = tmp_path / f"out{len(res)}.pt"
        run = subprocess.run([sys.executable, "-c", _LANES, str(path)], capture_output=True, text=True,
                             env=dict(os.environ, **env), timeout=900)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        res.append(torch.load(path))
    for other in res[1:]:
        for k in res[0]:
            for x, y in zip(res[0][k], other[k]):
                assert x.numpy().tobytes() == y.numpy().tobytes(), k


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(129, 33, 1), (70, 64, 8), (257, 48, 3), (65, 64, 9)])
def test_solve_fused(dtype, shape):
    # A X = B with the factors and the solve in one dispatch (LANES with the
    # right-hand sides, M291, these batches' default on GPUs other than
    # AMD's; 9 right-hand sides take the solve apart): X, the factors' info
    # and the gradients as the CPU's; a vector right-hand side, X A = B, and
    # B broadcast against A (the solve apart)
    B, n, k = shape
    gen = make_complex if dtype.is_complex else make
    a = gen((B, n, n), dtype) + n * torch.eye(n, dtype=dtype)
    b = gen((B, n, k), dtype, 1)
    rtol = 1e-3 if dtype in (torch.float32, torch.complex64) else 1e-10
    with on_gpu():
        got = torch.linalg.solve_ex(a.to("vk"), b.to("vk"))
        vec = torch.linalg.solve(a.to("vk"), b[..., 0].to("vk"))
        right = torch.linalg.solve(a.to("vk"), b.mT.to("vk"), left=False)
        bcast = torch.linalg.solve(a[:1].to("vk"), b.to("vk"))
    check(got.result, torch.linalg.solve(a, b), rtol=rtol, atol=rtol)
    assert (got.info.cpu() == 0).all()
    check(vec, torch.linalg.solve(a, b[..., 0]), rtol=rtol, atol=rtol)
    check(right, torch.linalg.solve(a, b.mT, left=False), rtol=rtol, atol=rtol)
    check(bcast, torch.linalg.solve(a[:1], b), rtol=rtol, atol=rtol)
    ag, bg = a.clone().requires_grad_(), b.clone().requires_grad_()
    av, bv = a.to("vk").requires_grad_(), b.to("vk").requires_grad_()
    w = gen((B, n, k), dtype, 2)
    torch.linalg.solve(ag, bg).mul(w).sum().abs().backward()
    with on_gpu():
        torch.linalg.solve(av, bv).mul(w.to("vk")).sum().abs().backward()
    check(av.grad, ag.grad, rtol=rtol * 10, atol=rtol * 10)
    check(bv.grad, bg.grad, rtol=rtol * 10, atol=rtol * 10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_lu_family_more_matrices_than_a_launch(dtype):
    # More matrices than a launch takes (65535 workgroups a grid dimension):
    # the LU family in pieces, each matrix's results those of a smaller batch
    B, n = 70000, 6
    g = torch.Generator().manual_seed(0)
    a = torch.randn(B, n, n, generator=g, dtype=torch.float64).to(dtype) + 2 * torch.eye(n, dtype=dtype)
    b = torch.randn(B, n, 2, generator=g, dtype=torch.float64).to(dtype)
    a, b = a.to("vk"), b.to("vk")

    def ops(a, b):
        lu, piv = torch.linalg.lu_factor(a)
        return [lu, piv, *torch.linalg.lu(a), *torch.lu_unpack(lu, piv), torch.linalg.solve(a, b),
                torch.linalg.solve(a, b.mT, left=False), torch.linalg.lu_solve(lu, piv, b, adjoint=True),
                torch.linalg.inv(a), torch.linalg.det(a), *torch.linalg.slogdet(a)]

    with on_gpu():
        whole = ops(a, b)
        parts = [ops(a[i:i + 20000], b[i:i + 20000]) for i in range(0, B, 20000)]
    for k, x in enumerate(whole):
        y = torch.cat([p[k].cpu() for p in parts])
        assert x.cpu().numpy().tobytes() == y.numpy().tobytes(), k
    check(whole[11], torch.linalg.inv(a.cpu()), rtol=1e-2, atol=1e-3)  # (some of the 70000 ill-conditioned)


def test_lu_family_split_by_work():
    # 4096 of 64 x 64 in float32 are 2^30 units of work (M201): four launches
    # of 1024, each matrix's results those of a smaller batch
    B, n = 4096, 64
    g = torch.Generator().manual_seed(1)
    a = (torch.randn(B, n, n, generator=g) + 2 * torch.eye(n)).to("vk")
    b = torch.randn(B, n, 2, generator=g).to("vk")

    def ops(a, b):
        lu, piv = torch.linalg.lu_factor(a)
        return [lu, piv, torch.linalg.solve(a, b), torch.linalg.inv(a), torch.linalg.det(a)]

    with on_gpu():
        whole = ops(a, b)
        parts = [ops(a[i:i + 512], b[i:i + 512]) for i in range(0, B, 512)]
    for k, x in enumerate(whole):
        y = torch.cat([p[k].cpu() for p in parts])
        assert x.cpu().numpy().tobytes() == y.numpy().tobytes(), k


_SOLVES = r"""
import sys, torch, torch_vulkan
wide = bool(torch_vulkan._native.capabilities() & 1)  # (float64 arithmetic)
shapes = {"A": (4, 40, 1200), "B": (2, 100, 700), "C": (120, 8, 4)}
out = {}
for case in sys.argv[2].split(","):
    B, n, k = shapes[case]
    for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
        g = torch.Generator().manual_seed(n + k)
        a = (torch.randn(B, n, n, generator=g, dtype=torch.float64) + 2 * n ** 0.5 * torch.eye(n)).to(dt)
        spd = a @ a.mH + n * torch.eye(n, dtype=dt)
        b = torch.randn(B, n, k, generator=g, dtype=torch.float64).to(dt)
        a, spd, b = a.to("vk"), spd.to("vk"), b.to("vk")
        lu, piv = torch.linalg.lu_factor(a)
        L = torch.linalg.cholesky(spd)
        res = {"solve": torch.linalg.solve(a, b), "lu_solve": torch.linalg.lu_solve(lu, piv, b),
               "lu_solve_adj": torch.linalg.lu_solve(lu, piv, b, adjoint=True),
               "tri_left": torch.linalg.solve_triangular(L, b, upper=False),
               "tri_right": torch.linalg.solve_triangular(L.mH, b.mT, upper=True, left=False),
               "triangular_solve": torch.triangular_solve(b, L, upper=False)[0],
               "cholesky_solve": torch.cholesky_solve(b, L)}
        LD, lp = torch.linalg.ldl_factor(spd)
        res["ldl_solve"] = torch.linalg.ldl_solve(LD, lp, b)
        res["cholesky_solve_bcast"] = torch.cholesky_solve(b[:1].reshape(4, n, k // 4), L[:1])
        for name, x in res.items():
            out[f"{case} {dt} {name}"] = x.cpu()
torch.save(out, sys.argv[1])
"""


def test_solves_in_pieces_match(tmp_path):
    # Right-hand sides in slabs of columns, and matrices in pieces, where a
    # launch (TORCH_VK_DENSE_ELEMENTS lowered) or the work bound
    # (TORCH_VK_LU_WORK) takes fewer: every solution the whole's, bit for bit
    # (M202)
    import os
    import subprocess
    import sys

    def run(cases, **env):
        path = tmp_path / f"out{len(list(tmp_path.iterdir()))}.pt"
        r = subprocess.run([sys.executable, "-c", _SOLVES, str(path), cases], capture_output=True, text=True,
                           env=dict(os.environ, **env), timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return torch.load(path)

    whole = run("A,B,C")
    for cases, env in (("A,B", {"TORCH_VK_DENSE_ELEMENTS": "32768"}), ("C", {"TORCH_VK_LU_WORK": "20000"}),
                       ("C", {"TORCH_VK_DENSE_ELEMENTS": "1024"})):
        split = run(cases, **env)
        for k, x in split.items():
            assert x.numpy().tobytes() == whole[k].numpy().tobytes(), (env, k)
    # (the blocked LDL solve too, M220: its triangular solves in slabs)
    blocked = {"TORCH_VK_LDL_BLOCKED": "1"}
    whole = run("A,B", **blocked)
    split = run("A,B", TORCH_VK_DENSE_ELEMENTS="32768", **blocked)
    for k, x in split.items():
        assert x.numpy().tobytes() == whole[k].numpy().tobytes(), k


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("hermitian", [False, True])
def test_ldl_factor_blocked(dtype, hermitian):
    # From 256 rows ldl_factor is sytrf's blocked factorisation (M221):
    # LAPACK's pivots (random matrices have no near ties), its factors and
    # info, across panels of 32 columns, with a 2 x 2 pivot over a panel's
    # edge (left for the next panel) and a zero column (info, kstep 0)
    if hermitian and not dtype.is_complex:
        pytest.skip("hermitian is the symmetric case for real dtypes")
    g = torch.Generator().manual_seed(5)
    B, n = 8, 300
    a = torch.randn(B, n, n, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        a = a + 1j * torch.randn(B, n, n, generator=g, dtype=torch.float64)
    a = ((a + a.mH) if hermitian else (a + a.mT)).to(dtype)
    a[1, 40, :] = 0
    a[1, :, 40] = 0
    LD, piv, info = torch.linalg.ldl_factor_ex(a.to("vk"), hermitian=hermitian)
    wLD, wpiv, winfo = torch.linalg.ldl_factor_ex(a, hermitian=hermitian)
    piv = piv.cpu()
    assert torch.equal(piv, wpiv)
    assert torch.equal(info.cpu(), winfo) and winfo[1].item() > 0
    edges = torch.arange(31, n - 1, 32)
    assert ((piv[:, edges] < 0) & (piv[:, edges] == piv[:, edges + 1])).any()  # (over an edge)
    tol = 1e-3 if dtype in (torch.float32, torch.complex64) else 1e-10
    # (D's last entries carry the most rounding: tolerance by the factors' scale)
    torch.testing.assert_close(LD.cpu(), wLD, rtol=tol, atol=tol * wLD.abs().amax().item())


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
@pytest.mark.parametrize("hermitian", [False, True])
def test_ldl_solve_blocked(dtype, hermitian):
    # From 256 rows ldl_solve is sytrs2's blocked solve (M220): symmetric
    # indefinite matrices (2 x 2 blocks), batched and broadcast
    if hermitian and not dtype.is_complex:
        pytest.skip("hermitian is the symmetric case for real dtypes")
    g = torch.Generator().manual_seed(3)
    n = 300
    a = torch.randn(2, n, n, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        a = a + 1j * torch.randn(2, n, n, generator=g, dtype=torch.float64)
    a = ((a + a.mH) if hermitian else (a + a.mT)).to(dtype)
    b = torch.randn(3, 1, n, 5, generator=g, dtype=torch.float64).to(dtype)
    LD, piv = torch.linalg.ldl_factor(a.to("vk"), hermitian=hermitian)
    assert (piv.cpu() < 0).any()  # (2 x 2 blocks)
    x = torch.linalg.ldl_solve(LD, piv, b.to("vk"), hermitian=hermitian).cpu()
    assert x.shape == (3, 2, n, 5)
    wide = torch.complex128 if dtype.is_complex else torch.float64
    a64, x64, b64 = a.to(wide), x.to(wide), b.to(wide)
    res = torch.linalg.matrix_norm(a64 @ x64 - b64, 1) / (torch.linalg.matrix_norm(a64, 1) * torch.linalg.matrix_norm(x64, 1))
    assert res.max().item() < 50 * torch.finfo(dtype).eps


_FACTS = r"""
import sys, torch, torch_vulkan
wide = bool(torch_vulkan._native.capabilities() & 1)  # (float64 arithmetic)
B = 70  # (pieces of 7 and 8 where they are 8 at most)
out = {}
for case in sys.argv[2].split(","):
    for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
        g = torch.Generator().manual_seed(len(case) + 7)
        def rand(*s):
            return torch.randn(B, *s, generator=g, dtype=torch.float64).to(dt).to("vk")
        res = {}
        if case == "eigh":
            for n in (3, 40, 80):  # (Jacobi, QL, divide and conquer)
                a = rand(n, n)
                res[f"eigh{n}"] = torch.linalg.eigh(a)
                res[f"eigvalsh{n}"] = torch.linalg.eigvalsh(a, UPLO="U")
        elif case == "svd":
            # (Jacobi in one kernel, by rounds, and the bidiagonal route)
            for m, n in ((30, 20), (20, 30), (40, 2), (90, 70)):
                a = rand(m, n)
                res[f"svd{m}"] = torch.linalg.svd(a, full_matrices=False)
                res[f"svd_full{m}"] = torch.linalg.svd(a)
                res[f"svdvals{m}"] = torch.linalg.svdvals(a)
        elif case == "qr":
            for m, n in ((50, 30), (30, 50), (300, 40)):
                a, c = rand(m, n), rand(m, 5)
                res[f"qr{m}"] = torch.linalg.qr(a)
                res[f"qr_complete{m}"] = torch.linalg.qr(a, mode="complete")
                res[f"qr_r{m}"] = torch.linalg.qr(a, mode="r")[1]
                qr, tau = torch.geqrf(a)
                res[f"geqrf{m}"] = (qr, tau)
                res[f"householder{m}"] = torch.linalg.householder_product(qr[..., :min(m, n)], tau)
                res[f"ormqr{m}"] = torch.ormqr(qr, tau, c, transpose=True)
                res[f"ormqr_right{m}"] = torch.ormqr(qr, tau, c.mT, left=False)
        elif case == "ldl":
            n = 24
            a = rand(n, n)
            sym = a + a.mT
            res["ldl"] = torch.linalg.ldl_factor_ex(sym)
            if dt.is_complex:
                res["ldl_herm"] = torch.linalg.ldl_factor_ex(a + a.mH, hermitian=True)
            LD, piv = torch.linalg.ldl_factor(sym)
            res["ldl_solve"] = torch.linalg.ldl_solve(LD, piv, rand(n, 3))
        elif case == "eig":
            for n in (24, 130):  # (the Hessenberg reduction in one kernel, by columns: M222)
                a = rand(n, n)
                res[f"eig{n}"] = torch.linalg.eig(a)
                res[f"eigvals{n}"] = torch.linalg.eigvals(a)
        elif case == "lstsq":
            a, b = rand(30, 20), rand(30, 3)
            res["lstsq"] = tuple(torch.linalg.lstsq(a, b, driver="gelsd"))
        for name, x in res.items():
            for i, t in enumerate(x if isinstance(x, tuple) else (x,)):
                out[f"{case} {dt} {name} {i}"] = t.cpu()
torch.save(out, sys.argv[1])
"""


_EIG_ROUTE = r"""
import sys, torch, torch_vulkan
wide = bool(torch_vulkan._native.capabilities() & 1)
out = {}
for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
    for B, n in ((3, 40), (2, 130)):
        g = torch.Generator().manual_seed(n)
        a = torch.randn(B, n, n, generator=g, dtype=torch.float64).to(dt).to("vk")
        w, v = torch.linalg.eig(a)
        out[f"{dt} {n} w"], out[f"{dt} {n} v"] = w.cpu(), v.cpu()
        out[f"{dt} {n} vals"] = torch.linalg.eigvals(a).cpu()
torch.save(out, sys.argv[1])
"""


def test_eig_by_columns_matches_one_kernel(tmp_path):
    # The Hessenberg reduction by columns over workgroups (M222), a thread a
    # column and a row, does one kernel's arithmetic: eig's and eigvals'
    # results the same bits by either route (each forced; one kernel only up
    # to 130 rows here; the sums spread over lanes, M226, add in another
    # order: the next test)
    import os
    import subprocess
    import sys

    outs = []
    for route in ("0", "1"):
        path = tmp_path / f"eig{route}.pt"
        r = subprocess.run([sys.executable, "-c", _EIG_ROUTE, str(path)], capture_output=True, text=True,
                           env=dict(os.environ, TORCH_VK_EIG_COLUMNS=route, TORCH_VK_EIG_SPREAD="0"), timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        outs.append(torch.load(path))
    assert outs[0].keys() == outs[1].keys() and outs[0]
    for k, x in outs[0].items():
        assert x.numpy().tobytes() == outs[1][k].numpy().tobytes(), k


def test_eig_spread_repeatable(tmp_path):
    # The reduction by columns with its sums spread over lanes (M226) adds
    # each sum within one workgroup in a fixed order: the same bits from run
    # to run (two processes); its accuracy is test_eig_by_columns's (260
    # rows, the route by default)
    import os
    import subprocess
    import sys

    outs = []
    for i in range(2):
        path = tmp_path / f"eig{i}.pt"
        r = subprocess.run([sys.executable, "-c", _EIG_ROUTE, str(path)], capture_output=True, text=True,
                           env=dict(os.environ, TORCH_VK_EIG_COLUMNS="1", TORCH_VK_EIG_SPREAD="1"), timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        outs.append(torch.load(path))
    assert outs[0].keys() == outs[1].keys() and outs[0]
    for k, x in outs[0].items():
        assert x.numpy().tobytes() == outs[1][k].numpy().tobytes(), k


_EIG_PACKED = r"""
import sys, torch, torch_vulkan
wide = bool(torch_vulkan._native.capabilities() & 1)
out = {}
for dt in (torch.float32, torch.float64, torch.complex64, torch.complex128) if wide else (torch.float32, torch.complex64):
    for B, n in ((4, 2), (5, 7), (6, 33), (70, 64)):
        g = torch.Generator().manual_seed(n)
        a = torch.randn(B, n, n, generator=g, dtype=torch.float64).to(dt).to("vk")
        w, v = torch.linalg.eig(a)
        out[f"{dt} {n} w"], out[f"{dt} {n} v"] = w.cpu(), v.cpu()
        out[f"{dt} {n} vals"] = torch.linalg.eigvals(a).cpu()
torch.save(out, sys.argv[1])
"""


def test_eig_packed_matches_one_kernel(tmp_path):
    # HESSENBERG and QR four matrices a workgroup (M229), each matrix's
    # arithmetic as on a workgroup of its own (the sweeps in lockstep): eig's
    # and eigvals' results the same bits by either route, 2 to 64 rows, 70
    # matrices over 18 workgroups
    import os
    import subprocess
    import sys

    outs = []
    for route in ("0", "1"):
        path = tmp_path / f"eig{route}.pt"
        r = subprocess.run([sys.executable, "-c", _EIG_PACKED, str(path)], capture_output=True, text=True,
                           env=dict(os.environ, TORCH_VK_EIG_PACKED=route), timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        outs.append(torch.load(path))
    assert outs[0].keys() == outs[1].keys() and outs[0]
    for k, x in outs[0].items():
        assert x.numpy().tobytes() == outs[1][k].numpy().tobytes(), k


def _eig_cases(n, dtype):
    # Random; near-repeated eigenvalues (a cluster 1e-7 apart and an exact
    # repeat, similar by a well-conditioned X); defective-ish (a 4 x 4
    # Jordan block, eigenvalue 3, in a random matrix's spectrum)
    g = torch.Generator().manual_seed(n)
    cplx = dtype.is_complex

    def rand(*s):
        x = torch.randn(*s, generator=g, dtype=torch.float64)
        return x + 1j * torch.randn(*s, generator=g, dtype=torch.float64) if cplx else x

    yield "random", rand(n, n), 1
    x = torch.eye(n, dtype=torch.float64) + 0.1 * rand(n, n) / n ** 0.5
    d = torch.linspace(-2, 2, n, dtype=torch.float64)
    d[:5] = 1 + 1e-7 * torch.arange(5, dtype=torch.float64)
    d[5:8] = 0.5
    yield "near-repeated", x @ torch.diag(d).to(x.dtype) @ torch.linalg.inv(x), 1
    j = torch.diag(torch.linspace(-2, 2, n, dtype=torch.float64)).to(x.dtype)
    j[:4, :4] = 3 * torch.eye(4, dtype=torch.float64) + torch.diag(torch.ones(3, dtype=torch.float64), 1)
    yield "defective", x @ j @ torch.linalg.inv(x), 4


@pytest.mark.parametrize("dtype", FLOATS + COMPLEX)
def test_eig_by_columns(dtype):
    # eig and eigvals with the Hessenberg reduction by columns (from 256
    # rows, M222) against the CPU: sorted eigenvalues (a defective
    # eigenvalue to eps^(1/4), as its perturbation allows) and A V = V W
    # with unit columns, the largest component of each real
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    eps = torch.finfo(real).eps
    n = 260
    for name, a64, order in _eig_cases(n, dtype):
        a = a64.to(dtype)
        with on_gpu():
            w, v = torch.linalg.eig(a.to("vk"))
            wv = torch.linalg.eigvals(a.to("vk"))
        ww = torch.linalg.eigvals(a)
        key = lambda x: torch.sort(x.real * 1000 + x.imag, -1).values  # noqa: E731
        t = 1e3 * n * eps if order == 1 else 20 * eps ** (1 / order)
        for got in (w.cpu(), wv.cpu()):
            torch.testing.assert_close(key(got), key(ww), rtol=t, atol=t, msg=name)
        w, v = w.cpu(), v.cpu()
        ac = a.to(w.dtype)
        res = (ac @ v - v * w.unsqueeze(-2)).abs().amax() / ac.abs().amax()
        assert res < (1e3 * n * eps if order == 1 else 20 * eps ** (1 / order)), (name, res)
        torch.testing.assert_close(torch.linalg.vector_norm(v, dim=-2), torch.ones(n, dtype=real), msg=name)
        big = torch.gather(v, 0, v.abs().argmax(0, keepdim=True))
        assert (big.imag.abs() <= 10 * eps * big.abs()).all(), name


@pytest.mark.parametrize("route", ["0", "1"], ids=["single_shift", "multishift"])
def test_eig_qr_routes(route):
    # (developer switch: the QR iteration by single shifts on one workgroup a
    # matrix, or by chains of shifts in windows (M224), at every size; the
    # eig tests above in a fresh process: at 260 rows, and the route's bits
    # at 40 and 130)
    import os
    import subprocess
    import sys

    if "TORCH_VK_EIG_MULTISHIFT" in os.environ:
        pytest.skip("the switch is set: the tests above take that route already")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_eig_by_columns"],
                         env=dict(os.environ, TORCH_VK_EIG_MULTISHIFT=route), capture_output=True, text=True,
                         timeout=1800)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


def test_factorisations_in_pieces_match(tmp_path):
    # eigh, svd, the QR family, LDL, lstsq and eig in pieces where a launch
    # (TORCH_VK_DENSE_ELEMENTS lowered) or the work bound (TORCH_VK_LU_WORK)
    # takes fewer matrices than the batch: every result the whole batch's,
    # bit for bit (M206, M222)
    import os
    import subprocess
    import sys

    def run(cases, **env):
        path = tmp_path / f"out{len(list(tmp_path.iterdir()))}.pt"
        r = subprocess.run([sys.executable, "-c", _FACTS, str(path), cases], capture_output=True, text=True,
                           env=dict(os.environ, **env), timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        out = torch.load(path)
        path.unlink()  # (hundreds of MB a run)
        return out

    cases = "eigh,svd,qr,ldl,lstsq,eig"
    whole = run(cases)
    # (pieces of 7 and 8 matrices; then of 11 and 12 by launch, as many
    # elements as 12 of each case's largest matrices)
    runs = [(cases, {"TORCH_VK_LU_WORK": "1"})]
    # (eig by columns at 130 rows too, a thread a column and a row: the same
    # bits as one kernel's, M222)
    runs += [("eig", {"TORCH_VK_LU_WORK": "1", "TORCH_VK_EIG_COLUMNS": "1", "TORCH_VK_EIG_SPREAD": "0"})]
    runs += [(c, {"TORCH_VK_DENSE_ELEMENTS": str(12 * e)})
             for c, e in (("eigh", 80 * 80), ("svd", 90 * 70), ("qr", 300 * 40), ("ldl", 24 * 24), ("lstsq", 30 * 20),
                                     ("eig", 130 * 130))]
    for cs, env in runs:
        split = run(cs, **env)
        assert split.keys() <= whole.keys() and split, (env, sorted(split))
        for k, x in split.items():
            assert x.numpy().tobytes() == whole[k].numpy().tobytes(), (env, k)
    # (and LDL's blocked factorisation and solve, M221)
    blocked = {"TORCH_VK_LDL_BLOCKED": "1"}
    whole = run("ldl", **blocked)
    for env in ({"TORCH_VK_LU_WORK": "1"}, {"TORCH_VK_DENSE_ELEMENTS": str(12 * 24 * 24)}):
        split = run("ldl", **blocked, **env)
        assert split.keys() == whole.keys() and split, (env, sorted(split))
        for k, x in split.items():
            assert x.numpy().tobytes() == whole[k].numpy().tobytes(), (env, k)
    # (the multishift QR, whole and in pieces: one matrix at a time, M224)
    whole = run("eig", TORCH_VK_EIG_MULTISHIFT="1")
    split = run("eig", TORCH_VK_EIG_MULTISHIFT="1", TORCH_VK_LU_WORK="1")
    assert split.keys() == whole.keys() and split
    for k, x in split.items():
        assert x.numpy().tobytes() == whole[k].numpy().tobytes(), ("multishift", k)
    # (the reduction by columns with its sums spread over lanes, whole and in
    # pieces: each matrix in its own workgroups, M226)
    spread = {"TORCH_VK_EIG_COLUMNS": "1", "TORCH_VK_EIG_SPREAD": "1"}
    whole = run("eig", **spread)
    split = run("eig", **spread, TORCH_VK_LU_WORK="1")
    assert split.keys() == whole.keys() and split
    for k, x in split.items():
        assert x.numpy().tobytes() == whole[k].numpy().tobytes(), ("spread", k)

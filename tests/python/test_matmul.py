"""Matrix products on "vk" vs the CPU."""

import contextlib
import itertools
import math
import os
import subprocess
import sys

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, HAS_FLOAT64, NUMERIC, WIDE, check, last_line, make, make_complex, on_gpu


def mm_tol(dtype, k):
    return dict(rtol=1e-4, atol=1e-5 * max(1, k) ** 0.5) if dtype == torch.float32 else dict(rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (3, 5, 7), (64, 64, 64), (65, 17, 130), (200, 300, 150), (5, 0, 4)])
def test_mm_shapes(dtype, m, k, n):
    a, b = make((m, k), dtype, 1), make((k, n), dtype, 2)
    with on_gpu():
        got = a.to("vk") @ b.to("vk")
    check(got, a @ b, **mm_tol(dtype, k))


@pytest.mark.parametrize("dtype", FLOATS)
def test_mm_transposed_and_strided_operands(dtype):
    a, b = make((90, 70), dtype, 1), make((110, 90), dtype, 2)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        results = [va.t() @ vb.t(), (vb @ va)[::2, 1::3], va[10:50].t() @ vb[:, 5:45].t()]
    expected = [a.t() @ b.t(), (b @ a)[::2, 1::3], a[10:50].t() @ b[:, 5:45].t()]
    for got, want in zip(results, expected):
        check(got, want, **mm_tol(dtype, 110))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("m,k,n", [(1, 40, 33), (3, 5, 7), (9, 1000, 129), (65, 17, 130), (200, 300, 150)])
def test_mm_b_stored_along_k(dtype, m, k, n):
    # x @ W.t(), W [n, k] row-major: B stored along k, staged k-first by
    # gemmsg.slang (M121); batched too, and with tails of k, m and n
    x, w = make((m, k), dtype, 1), make((n, k), dtype, 2)
    xb, wb = make((3, m, k), dtype, 3), make((3, n, k), dtype, 4)
    with on_gpu():
        got = x.to("vk") @ w.to("vk").t()
        gotb = xb.to("vk") @ wb.to("vk").transpose(1, 2)
    check(got, x @ w.t(), **mm_tol(dtype, k))
    check(gotb, xb @ wb.transpose(1, 2), **mm_tol(dtype, k))


@pytest.mark.parametrize("dtype", FLOATS)
def test_bmm_and_broadcast_matmul(dtype):
    a, b = make((6, 33, 20), dtype, 1), make((6, 20, 45), dtype, 2)
    c = make((2, 1, 33, 20), dtype, 3)
    with on_gpu():
        got_bmm = torch.bmm(a.to("vk"), b.to("vk"))
        got_mat = c.to("vk") @ b.to("vk")  # (2, 1, 33, 20) @ (6, 20, 45) -> (2, 6, 33, 45)
        got_t = torch.bmm(b.to("vk").transpose(1, 2), a.to("vk").transpose(1, 2))
    check(got_bmm, torch.bmm(a, b), **mm_tol(dtype, 20))
    check(got_mat, c @ b, **mm_tol(dtype, 20))
    check(got_t, torch.bmm(b.transpose(1, 2), a.transpose(1, 2)), **mm_tol(dtype, 20))


@pytest.mark.parametrize("dtype", FLOATS)
def test_addmm_baddbmm_addmv(dtype):
    bias, a, b = make((40,), dtype, 1), make((30, 25), dtype, 2), make((25, 40), dtype, 3)
    with on_gpu():
        got = torch.addmm(bias.to("vk"), a.to("vk"), b.to("vk"), beta=0.5, alpha=2.0)
    check(got, torch.addmm(bias, a, b, beta=0.5, alpha=2.0), **mm_tol(dtype, 25))

    nan_bias = torch.full((30, 40), float("nan"), dtype=dtype)
    with on_gpu():
        got = torch.addmm(nan_bias.to("vk"), a.to("vk"), b.to("vk"), beta=0)  # beta=0 ignores NaN input
    check(got, torch.addmm(nan_bias, a, b, beta=0), **mm_tol(dtype, 25))

    s, b1, b2 = make((4, 30, 40), dtype, 4), make((4, 30, 25), dtype, 5), make((4, 25, 40), dtype, 6)
    with on_gpu():
        got = torch.baddbmm(s.to("vk"), b1.to("vk"), b2.to("vk"), beta=-1.0, alpha=0.25)
    check(got, torch.baddbmm(s, b1, b2, beta=-1.0, alpha=0.25), **mm_tol(dtype, 25))

    v, mat, vec = make((30,), dtype, 7), make((30, 25), dtype, 8), make((25,), dtype, 9)
    with on_gpu():
        results = [torch.addmv(v.to("vk"), mat.to("vk"), vec.to("vk"), beta=2.0), mat.to("vk") @ vec.to("vk"),
                   vec.to("vk") @ mat.to("vk").t(), torch.dot(vec.to("vk"), vec.to("vk"))]
    expected = [torch.addmv(v, mat, vec, beta=2.0), mat @ vec, vec @ mat.t(), torch.dot(vec, vec)]
    for got, want in zip(results, expected):
        check(got, want, **mm_tol(dtype, 25))


def exact_or_mm_tol(dtype, k):
    return dict(rtol=0, atol=0) if not dtype.is_floating_point else mm_tol(dtype, k)


@pytest.mark.parametrize("dtype", NUMERIC)
@pytest.mark.parametrize("rows,k", [(1, 1), (7, 3), (64, 64), (130, 257), (1000, 37), (9, 0), (3, 2000)])
def test_matrix_vector_products(dtype, rows, k):
    # shaders/gemv.slang: one output column (mat @ vec, threads along k for a
    # row-major mat, along rows for a transposed one) or one output row
    # (vec @ mat), each with addmv's beta / alpha
    mat, vec, bias = make((rows, k), dtype, 1), make((k,), dtype, 2), make((rows,), dtype, 3)
    mat_t = make((k, rows), dtype, 4)
    vm, vv, vb, vt = mat.to("vk"), vec.to("vk"), bias.to("vk"), mat_t.to("vk")
    alpha, beta = (2, -1) if not dtype.is_floating_point else (0.5, 2.0)
    with on_gpu():
        results = [vm @ vv, vt.t() @ vv, vv @ vt, vv @ vm.t(), torch.addmv(vb, vm, vv, beta=beta, alpha=alpha),
                   torch.addmv(vb, vt.t(), vv, beta=beta, alpha=alpha)]
    expected = [mat @ vec, mat_t.t() @ vec, vec @ mat_t, vec @ mat.t(), torch.addmv(bias, mat, vec, beta=beta, alpha=alpha),
                torch.addmv(bias, mat_t.t(), vec, beta=beta, alpha=alpha)]
    for got, want in zip(results, expected):
        check(got, want, **exact_or_mm_tol(dtype, k))


@pytest.mark.parametrize("dtype", FLOATS)
def test_matrix_vector_products_strided_batched_and_nan_bias(dtype):
    a = make((5, 40, 70), dtype, 1)
    x = make((5, 70, 3), dtype, 2)
    va, vx = a.to("vk"), x.to("vk")
    nan_bias = torch.full((40,), float("nan"), dtype=dtype)
    with on_gpu():
        results = [
            torch.bmm(va, vx[:, :, 1:2]),  # strided column of x
            torch.bmm(vx[:, :, 2:3].transpose(1, 2), va.transpose(1, 2)),  # one row: [5, 1, 70] @ [5, 70, 40]
            va[:, ::3, ::2] @ vx[:, ::2, 0:1],  # strided rows and k
            torch.addmv(nan_bias.to("vk"), va[0], vx[0, :, 0], beta=0),  # beta = 0 ignores NaN
            torch.addmv(torch.tensor(1.5, dtype=dtype).to("vk"), va[1], vx[1, :, 0]),  # broadcast bias
            va[2, 7] @ vx[2],  # [70] @ [70, 3]: one row, 3 columns
        ]
    expected = [torch.bmm(a, x[:, :, 1:2]), torch.bmm(x[:, :, 2:3].transpose(1, 2), a.transpose(1, 2)),
                a[:, ::3, ::2] @ x[:, ::2, 0:1], torch.addmv(nan_bias, a[0], x[0, :, 0], beta=0),
                torch.addmv(torch.tensor(1.5, dtype=dtype), a[1], x[1, :, 0]), a[2, 7] @ x[2]]
    for got, want in zip(results, expected):
        check(got, want, **mm_tol(dtype, 70))


@pytest.mark.parametrize("dtype", COMPLEX)
def test_complex_matrix_vector_products(dtype):
    mat, vec, bias = make_complex((50, 33), dtype, 1), make_complex((33,), dtype, 2), make_complex((50,), dtype, 3)
    vm, vv, vb = mat.to("vk"), vec.to("vk"), bias.to("vk")
    with on_gpu():
        results = [vm @ vv, vv.conj() @ vm.t(), torch.addmv(vb, vm, vv, beta=0.5, alpha=2.0), vm.mH @ vb]
    expected = [mat @ vec, vec.conj() @ mat.t(), torch.addmv(bias, mat, vec, beta=0.5, alpha=2.0), mat.mH @ bias]
    tol = mm_tol(torch.float32 if dtype == torch.complex64 else torch.float64, 50)
    for got, want in zip(results, expected):
        check(got, want, **tol)


def test_int64_matrix_vector_product_wraps():
    mat = make((20, 30), torch.int64, 1) * 3_000_000_007
    vec = make((30,), torch.int64, 2) * 1_000_003
    with on_gpu():
        got = mat.to("vk") @ vec.to("vk")
    check(got, mat @ vec, rtol=0, atol=0)


def test_linear_layer_autograd():
    torch.manual_seed(0)
    layer = torch.nn.Linear(50, 20, dtype=WIDE)
    x = make((8, 50), WIDE)
    layer_vk = torch.nn.Linear(50, 20, dtype=WIDE, device="vk")
    layer_vk.load_state_dict(layer.state_dict())
    layer(x).tanh().sum().backward()
    layer_vk(x.to("vk")).tanh().sum().backward()
    check(layer_vk.weight.grad, layer.weight.grad)
    check(layer_vk.bias.grad, layer.bias.grad)


def test_integer_mm_falls_back_correctly():
    a, b = make((7, 9), torch.int64, 1), make((9, 4), torch.int64, 2)
    check(a.to("vk") @ b.to("vk"), a @ b)


GEMM4_SCRIPT = r"""
import torch, torch_vulkan
torch.manual_seed(0)
cases = []
for m, k, n in [(1, 4, 4), (9, 8, 132), (130, 64, 256), (33, 12, 20), (5, 0, 8), (37, 1004, 70), (17, 4, 65)]:
    a, b = torch.randn(m, k), torch.randn(k, n)
    cases.append(((a.to("vk") @ b.to("vk")).cpu(), a @ b))
a, b, c = torch.randn(3, 20, 16), torch.randn(3, 16, 36), torch.randn(20, 36)
cases.append(((a.to("vk") @ b.to("vk")).cpu(), a @ b))
cases.append((torch.addmm(c.to("vk"), a[1].to("vk"), b[1].to("vk"), beta=0.5, alpha=2).cpu(),
              torch.addmm(c, a[1], b[1], beta=0.5, alpha=2)))
for m, k, n in [(64, 30, 50), (40, 33, 66), (70, 64, 61)]:  # K or N not multiples of 4: zero-padded copies
    a, b = torch.randn(m, k), torch.randn(k, n)
    cases.append(((a.to("vk") @ b.to("vk")).cpu(), a @ b))
    ai, bi = torch.randint(-50, 50, (m, k), dtype=torch.int32), torch.randint(-50, 50, (k, n), dtype=torch.int32)
    assert torch.equal((ai.to("vk") @ bi.to("vk")).cpu(), ai @ bi)  # (int32: exact)
    al, bl = ai.long() * 3_000_000_007, bi.long() * 1_000_003  # (int64, wrapping past 2^63)
    assert torch.equal((al.to("vk") @ bl.to("vk")).cpu(), al @ bl)
x, w = torch.randn(64, 32), torch.randn(48, 32)  # x @ W.t() and x.t() @ y: copied row-major first
cases.append(((x.to("vk") @ w.to("vk").t()).cpu(), x @ w.t()))
x, w, bias = torch.randn(12, 64), torch.randn(200, 64), torch.randn(200)  # (gemm4s: as (W x^T)^T, x copied)
cases.append((torch.nn.functional.linear(x.to("vk"), w.to("vk"), bias.to("vk")).cpu(), torch.nn.functional.linear(x, w, bias)))
cases.append((torch.addmm(bias.to("vk"), x.to("vk"), w.to("vk").t(), beta=0.5, alpha=-2).cpu(), torch.addmm(bias, x, w.t(), beta=0.5, alpha=-2)))
cases.append(((x.to("vk").t() @ x.to("vk")).cpu(), x.t() @ x))
x = torch.randn(65, 40)  # (views 16-byte aligned or not)
for v in (x[1:, 4:], x[:, 1:37], x[3:, 2:34]):
    w = torch.randn(v.shape[1], 24)
    cases.append(((v.to("vk") @ w.to("vk")).cpu(), v @ w))
x, w, b = torch.randn(1, 16, 301), torch.randn(20, 16, 7), torch.randn(20)  # (convolution: columns padded to 4)
cases.append((torch.nn.functional.conv1d(x.to("vk"), w.to("vk"), b.to("vk"), padding=9, dilation=3).cpu(),
              torch.nn.functional.conv1d(x, w, b, padding=9, dilation=3)))
print(max(float((g - w).abs().max() / w.abs().max().clamp_min(1)) for g, w in cases))
"""


SUBGROUP_GEMM_SCRIPT = r"""
import torch, torch_vulkan
torch.manual_seed(0)
worst = 0.0
for dt in (torch.float32, torch.float64):
    cases = []
    for m, k, n in [(2, 3, 2), (8, 16, 32), (65, 17, 130), (130, 257, 70), (33, 1, 40), (5, 0, 8), (200, 64, 129)]:
        a, b = torch.randn(m, k, dtype=dt), torch.randn(k, n, dtype=dt)
        cases.append(((a.to("vk") @ b.to("vk")).cpu(), a @ b))
        cases.append(((a.to("vk") @ b.t().contiguous().to("vk").t()).cpu(), a @ b))  # column-major B
        cases.append(((a.t().contiguous().to("vk").t() @ b.to("vk")).cpu(), a @ b))  # column-major A
    a, b, c = torch.randn(3, 40, 24, dtype=dt), torch.randn(3, 24, 50, dtype=dt), torch.randn(40, 50, dtype=dt)
    cases.append(((a.to("vk") @ b.to("vk")).cpu(), a @ b))
    cases.append((torch.baddbmm(c.to("vk"), a.to("vk"), b.to("vk"), beta=0.5, alpha=2).cpu(), torch.baddbmm(c, a, b, beta=0.5, alpha=2)))
    nan = torch.full((40, 50), float("nan"), dtype=dt)
    cases.append((torch.addmm(nan.to("vk"), a[0].to("vk"), b[0].to("vk"), beta=0).cpu(), torch.addmm(nan, a[0], b[0], beta=0)))
    x = torch.randn(70, 90, dtype=dt)
    cases.append(((x.to("vk")[3:, 5:61] @ x.to("vk")[:56, 10:80]).cpu(), x[3:, 5:61] @ x[:56, 10:80]))  # strided views
    for g, w in cases:
        assert not torch.isnan(g).any(), "NaN"
        worst = max(worst, float((g - w).abs().max() / w.abs().max().clamp_min(1)) / (1e-5 if dt == torch.float32 else 1e-13))
print(worst)
"""


@pytest.mark.parametrize("env", [dict(TORCH_VK_SUBGROUP="8"), dict(TORCH_VK_SUBGROUP="16"), dict(TORCH_VK_SUBGROUP="32"),
                                 dict(TORCH_VK_GEMM="tiled")])
@pytest.mark.float64
def test_subgroup_gemm_kernel(env):
    # shaders/gemmsg.slang (the default where the device has subgroup size
    # control) at each subgroup size it is instantiated for (a size outside the
    # device's range falls back to one inside it), and gemm.slang's tiles
    out = subprocess.run([sys.executable, "-c", SUBGROUP_GEMM_SCRIPT], env=dict(os.environ, **env), capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(last_line(out.stdout)) < 1.0  # (errors in units of 1e-5 / 1e-13 of the largest entry)


SUBGROUP_FOURS_SCRIPT = """
import torch, torch_vulkan as tv
# gemmsg.slang reads B's blocks in fours where B is 4-value aligned along
# its contiguous dimension (VEC), one value at a time otherwise: the same
# product with B aligned and with B one element off (VEC 0) must give the
# same bits (M240), for both layouts, tails of k and n, a batch and split k
caps = tv._native.capabilities()
dtypes = [torch.float32] + [d for d, bit in ((torch.float16, 4), (torch.bfloat16, 2)) if caps & bit]
g = torch.Generator().manual_seed(7)
def offset_copy(x):  # x on the GPU at an address one element past alignment
    y = torch.empty(x.numel() + 1, dtype=x.dtype, device="vk")[1:].view(x.shape)
    y.copy_(x)
    return y
checked = 0
for dt in dtypes:
    for shape in ((130, 256, 512), (70, 1001, 512), (70, 512, 1001), (64, 8192, 64), (3, 100, 256, 260)):
        *bt, m, k, n = shape
        a = torch.randn(*bt, m, k, generator=g).to(dt).to("vk")
        for km in (False, True):
            b = torch.randn(*bt, *((n, k) if km else (k, n)), generator=g).to(dt).to("vk")
            prod = (lambda x, y: x @ y.transpose(-1, -2)) if km else (lambda x, y: x @ y)
            fours, ones = prod(a, b).cpu(), prod(a, offset_copy(b)).cpu()
            assert torch.equal(fours.view(torch.uint8), ones.view(torch.uint8)), (dt, shape, km)
            checked += 1
print(checked)
"""


@pytest.mark.parametrize("env", [dict(TORCH_VK_SUBGROUP="8"), dict(TORCH_VK_SUBGROUP="16"), dict(TORCH_VK_SUBGROUP="32")])
def test_subgroup_gemm_fours(env):
    # gemmsg.slang's reads of B in fours against one value at a time (M240),
    # at each subgroup size (float16 and bfloat16 on gemmsg too: TORCH_VK_GEMM)
    if tv._native.kernel_subgroup_size("gemmsg_f32") == 0 or "Mali" in tv.device_name():
        pytest.skip("products do not run on gemmsg here")
    out = subprocess.run([sys.executable, "-c", SUBGROUP_FOURS_SCRIPT],
                         env=dict(os.environ, TORCH_VK_GEMM="subgroup", **env), capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert int(last_line(out.stdout)) >= 10


SUBGROUP_TILES_SCRIPT = r"""
import hashlib, torch, torch_vulkan as tv
if tv._native.kernel_subgroup_size("gemmsg_f32") != 16:
    print("skip")
    raise SystemExit
torch.manual_seed(0)
worst, digest = 0.0, hashlib.sha256()
# few columns (where sg_tile takes 64 x 32 or 128 x 16), few rows, odd sizes,
# B along k (KM), a batch and a broadcast weight
cases = [((96, 1000), (1000, 16), False), ((144, 500), (500, 24), False), ((100, 333), (333, 75), False),
         ((24, 300), (300, 200), False), ((200, 257), (40, 257), True), ((3, 96, 130), (3, 130, 20), False)]
for dt in (torch.float32, torch.bfloat16, torch.float16):
    for sa, sb, km in cases:
        a = torch.randn(sa).to(dt); b = torch.randn(sb).to(dt)
        bv = b.to("vk").transpose(-1, -2) if km else b.to("vk")
        got = (a.to("vk") @ bv).cpu()
        ref = (a.double() @ (b.transpose(-1, -2) if km else b).double())
        worst = max(worst, ((got.double() - ref).abs().max() / ref.abs().max()).item())
        digest.update(got.contiguous().view(torch.uint8).numpy().tobytes())
print(worst)
print(digest.hexdigest())
"""


def test_subgroup_gemm_tiles():
    # gemmsg.slang's three tiles with 16 lanes (M249): each element is summed
    # over k in the same order whatever the tile, so with k unsplit
    # (TORCH_VK_SPLIT_K=1) the three give the same bits
    if tv._native.kernel_subgroup_size("gemmsg_f32") != 16 or "Mali" in tv.device_name():
        pytest.skip("products do not run on 16-lane gemmsg here")
    digests = set()
    for tile in ("0", "1", "2"):
        out = subprocess.run([sys.executable, "-c", SUBGROUP_TILES_SCRIPT],
                             env=dict(os.environ, TORCH_VK_GEMM="subgroup", TORCH_VK_GEMMSG_TILE=tile, TORCH_VK_SPLIT_K="1"),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        worst, digest = out.stdout.split()[-2:]
        assert float(worst) < 2e-2, (tile, worst)
        digests.add(digest)
    assert len(digests) == 1, digests


def test_float4_subgroup_coverage():
    # gemm4s.slang (and conv4s.slang) run with exactly 16 lanes, or not at
    # all; on lavapipe with 512-bit vectors (CI's second pass, 16-lane
    # subgroups) they must run, so CI covers them
    sizes = [tv._native.kernel_subgroup_size(k) for k in ("gemm4s_f32", "conv4s_f32_d1_r8n1")]
    assert all(s in (0, 16) for s in sizes), sizes
    if "llvmpipe" in tv.device_name() and "512 bits" in tv.device_name():
        assert sizes == [16, 16], sizes


def test_subgroup_gemm_coverage():
    # which kernel float products take: a subgroup size the kernel is built for
    # (0 where the device cannot run it); on lavapipe (llvmpipe, 256-bit
    # vectors, the CI's driver) gemmsg must run, with 8 lanes, so CI covers it
    sizes = [tv._native.kernel_subgroup_size(f"gemmsg_{t}") for t in ("f32", "f64")]
    assert all(s in (0, 8, 16, 32) for s in sizes), sizes
    if "llvmpipe" in tv.device_name() and "256 bits" in tv.device_name():
        assert sizes[0] == 8 and (sizes[1] == 8 or not HAS_FLOAT64), sizes


@pytest.mark.parametrize("env", [dict(TORCH_VK_GEMM="float4"), dict(TORCH_VK_GEMM="float4", TORCH_VK_DISABLE="subgroups")])
def test_float4_gemm_kernel(env):
    # the Mali default on any GPU, through its env switch: shaders/gemm4s.slang
    # where the device runs 16-lane subgroups, else (and with subgroups
    # hidden) gemm4.slang
    out = subprocess.run([sys.executable, "-c", GEMM4_SCRIPT], env=dict(os.environ, **env), capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(last_line(out.stdout)) < 1e-5


GEMM4S_16BIT_SCRIPT = r"""
import torch, torch_vulkan as tv
if tv._native.kernel_subgroup_size("gemm4s_f32") != 16:
    print("skip")
    raise SystemExit
torch.manual_seed(0)
worst = 0.0
for dtype in (torch.float16, torch.bfloat16):
    def check(got, a, b, cin=None, alpha=1.0, beta=0.0):
        # the float32 product of the same values, rounded once to dtype: one
        # rounding apart, plus float32 rounding of the sums (in another order)
        global worst
        ref = alpha * (a.float() @ b.float()) + (beta * cin.float() if cin is not None else 0)
        mag = abs(alpha) * (a.float().abs() @ b.float().abs()) + (abs(beta) * cin.float().abs() if cin is not None else 0)
        err = (got.cpu().float() - ref).abs()
        tol = torch.finfo(dtype).eps * ref.abs() + 2**-20 * mag + 2**-24
        worst = max(worst, float((err / tol).max()))
    for m, k, n in [(64, 32, 64), (65, 36, 63), (17, 200, 129), (33, 12, 20), (3, 1004, 70), (40, 6, 9)]:
        a, b = torch.randn(m, k).to(dtype), torch.randn(k, n).to(dtype)
        check(a.to("vk") @ b.to("vk"), a, b)
        check(a.to("vk") @ b.t().contiguous().to("vk").t(), a, b)  # (column-major B)
        check(a.t().contiguous().to("vk").t() @ b.to("vk"), a, b)  # (column-major A)
    a, b, c = torch.randn(3, 20, 16).to(dtype), torch.randn(3, 16, 36).to(dtype), torch.randn(20, 36).to(dtype)
    check(a.to("vk") @ b.to("vk"), a, b)
    check(torch.addmm(c.to("vk"), a[1].to("vk"), b[1].to("vk"), beta=0.5, alpha=2), a[1], b[1], c, 2.0, 0.5)
    x = torch.randn(65, 40).to(dtype)
    v, w = x[1:, 4:], torch.randn(36, 24).to(dtype)  # (a view whose rows start 8 bytes in)
    check(v.to("vk") @ w.to("vk"), v, w)
    big = torch.full((40, 64), 300.0).to(dtype)  # sums past float16's range: inf, as the CPU's
    got = (big.to("vk") @ big.t().contiguous().to("vk")).cpu()
    assert torch.equal(got, (big.float() @ big.float().t()).to(dtype)), got
print(worst)
"""


def test_float4_gemm_16bit():
    # float16 and bfloat16 products in shaders/gemm4s.slang (the Mali default
    # where it runs; elsewhere through TORCH_VK_GEMM=float4): float32 sums,
    # rounded once
    out = subprocess.run([sys.executable, "-c", GEMM4S_16BIT_SCRIPT], env=dict(os.environ, TORCH_VK_GEMM="float4"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    last = last_line(out.stdout)
    if last == "skip":
        pytest.skip("no 16-lane subgroups with shuffles")
    assert float(last) <= 1.0


COOPMAT = {torch.float16: bool(tv._native.capabilities() & 16), torch.bfloat16: bool(tv._native.capabilities() & 32)}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_subgroup_gemm_16bit(dtype):
    # float16 and bfloat16 products where they run on shaders/gemmsg.slang
    # (no 16-bit cooperative matrices; not Arm's gemm4s): its f16 and bf16
    # instances read the operands as they are and round the result once, in
    # one launch, with the bits of the float32 product of widened copies that
    # ran before (M128). Edges, column-major operands (x @ W.t()), batches,
    # alpha, beta, a broadcast bias, a view, and sums past float16's range.
    if COOPMAT[dtype] or tv._native.kernel_subgroup_size("gemmsg_f32") == 0 or "Mali" in tv.device_name():
        pytest.skip("16-bit products do not run on gemmsg here")
    if not tv._native.capabilities() & (4 if dtype == torch.float16 else 2):
        pytest.skip("no 16-bit storage for this dtype")
    g = torch.Generator().manual_seed(4)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(dtype).to("vk")

    def wide(f, *ts):  # (the float32 route: widened copies, rounded once)
        return f(*(t.float() for t in ts)).to(dtype)

    def check(f, *ts, launches=1):
        f(*ts)
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = f(*ts)
        tv.synchronize()
        assert tv._native.dispatch_count() - before == launches
        want = wide(f, *ts)
        assert got.dtype == dtype
        assert torch.equal(got.cpu().view(torch.int16), want.cpu().view(torch.int16))

    for m, k, n in [(64, 32, 64), (65, 36, 63), (17, 200, 129), (33, 12, 20), (300, 1004, 70), (512, 128, 384)]:
        a, b, w = rand(m, k), rand(k, n), rand(n, k)
        check(torch.matmul, a, b)
        check(lambda a, w: a @ w.t(), a, w)  # (B along k: a Linear's forward)
        check(lambda a, b: a.t().contiguous().t() @ b, a, b, launches=2)  # (column-major A: its copy, then one)
        bias = rand(n)
        check(lambda a, w, bias: torch.nn.functional.linear(a, w, bias), a, w, bias)
    a, b, c = rand(3, 20, 16), rand(3, 16, 36), rand(20, 36)
    check(torch.bmm, a, b)
    check(lambda c, a, b: torch.addmm(c, a, b, beta=0.5, alpha=2), c, a[1], b[1])
    x = rand(65, 40)
    check(lambda x, w: x[1:, 4:] @ w, x, rand(36, 24))
    big = torch.full((40, 64), 300.0, dtype=dtype, device="vk")  # (sums past float16's range: inf)
    check(lambda u, v: u @ v.t(), big, big)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_subgroup_gemm_16bit_split(dtype):
    # 16-bit gemmsg products with few output tiles and a long k (weight
    # gradients) split along k as the float32 product does: float32 partial
    # sums, added up and rounded once by splitk.slang's 16-bit instance
    # (M171). The float32 product's launches, and the bits of the float32
    # product of widened copies, with and without Cin (float16 denormals in
    # it included).
    if COOPMAT[dtype] or tv._native.kernel_subgroup_size("gemmsg_f32") == 0 or "Mali" in tv.device_name():
        pytest.skip("16-bit products do not run on gemmsg here")
    if not tv._native.capabilities() & (4 if dtype == torch.float16 else 2):
        pytest.skip("no 16-bit storage for this dtype")
    g = torch.Generator().manual_seed(5)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(dtype).to("vk")

    def launches(f, *ts):
        f(*ts)
        tv.synchronize()
        before = tv._native.dispatch_count()
        f(*ts)
        tv.synchronize()
        return tv._native.dispatch_count() - before

    split = False
    for m, k, n in [(64, 8192, 64), (96, 4100, 130), (20, 3000, 36), (128, 16384, 32)]:
        a, b = rand(m, k), rand(k, n)
        c = rand(m, n)
        if dtype == torch.float16:
            c[0, :8] = torch.tensor([6e-8, -6e-8, 3e-5, -1e-7, 0.0, -0.0, 1e-6, 5e-7], dtype=dtype)  # (denormals)
        for f in (torch.matmul, lambda a, b, c: torch.addmm(c, a, b, beta=0.75, alpha=1.5)):
            ts = (a, b) if f is torch.matmul else (a, b, c)
            n16, n32 = launches(f, *ts), launches(f, *(t.float() for t in ts))
            assert n16 == n32, (m, k, n, n16, n32)
            split = split or n32 > 1
            got, want = f(*ts), f(*(t.float() for t in ts)).to(dtype)
            assert torch.equal(got.cpu().view(torch.int16), want.cpu().view(torch.int16)), (m, k, n)
    if not split:
        pytest.skip("no product split along k on this device")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_coopmat_16bit_gemm(dtype):
    # shaders/gemmcm.slang: 16-bit products accumulated in float32 and rounded
    # once, as the CPU's float32 product of the same values rounded to the
    # 16-bit type: one ulp apart, plus float32 rounding errors of the sums (in
    # another order) relative to the sums of the products' magnitudes; edges
    # of every size, operands staged by pieces along each dim or by values,
    # batches, alpha, beta and a broadcast bias
    if not COOPMAT[dtype]:
        pytest.skip(f"no {dtype} cooperative matrices")

    def want(x, y):
        return (x.float() @ y.float()).to(dtype)

    def close(got, ref, mag):
        got, ref = got.cpu().float(), ref.float()
        tol = torch.finfo(dtype).eps * ref.abs().clamp_min(2**-14) + 2**-20 * mag
        assert ((got - ref).abs() <= tol).all(), (got - ref).abs().max().item()

    for m, k, n in [(64, 32, 64), (65, 33, 63), (17, 200, 129), (128, 1, 96), (3, 1000, 5)]:
        a, b = make((m, k), torch.float32, 1).to(dtype), make((k, n), torch.float32, 2).to(dtype)
        at, bt = a.t().contiguous().t(), b.t().contiguous().t()  # (column-major)
        for x, y in [(a, b), (at, bt), (a, bt), (at, b)]:
            with on_gpu():
                got = x.to("vk") @ y.to("vk")
            close(got, want(a, b), a.float().abs() @ b.float().abs())
        with on_gpu():  # (a strided view: staged value by value)
            got = a.to("vk")[::2] @ b.to("vk")
        close(got, want(a[::2], b), a[::2].float().abs() @ b.float().abs())
    a, b = make((3, 40, 70), torch.float32, 3).to(dtype), make((3, 50, 70), torch.float32, 4).to(dtype)
    bias = make((50,), torch.float32, 5).to(dtype)
    with on_gpu():
        got_t = torch.bmm(a.to("vk"), b.to("vk").transpose(1, 2))
        got_add = torch.addmm(bias.to("vk"), a[0].to("vk"), b[0].to("vk").t(), beta=0.5, alpha=2.0)
    close(got_t, want(a, b.transpose(1, 2)), a.float().abs() @ b.float().abs().transpose(1, 2))
    close(got_add, (0.5 * bias.float() + 2.0 * (a[0].float() @ b[0].float().t())).to(dtype),
          0.5 * bias.float().abs() + 2.0 * (a[0].float().abs() @ b[0].float().abs().t()))


# The products' error bound (issue #94). Each result is a sum of k products
# accumulated in float32 (float64 for float64; 16-bit products are exact in
# float32), a chain of at most n = k + 2 roundings of unit roundoff u: the
# products added in turn, then alpha's product and beta cin's sum. Split into
# S pieces of kc (csrc/linalg.cpp's split_pieces), a chain is a piece's kc
# then splitk.slang's S - 1 additions, kc + S - 1 <= k: the split only
# shortens it, so one bound covers every split and every route. With
# rounding errors taken as independent and mean-zero (Higham and Mary, "A
# new approach to probabilistic rounding error analysis", SIAM J. Sci.
# Comput. 41, 2019, Theorem 3.1), the error is at most
# expm1(lambda sqrt(n) u + n u^2 / (1 - u)) ~ lambda sqrt(n) u times
# sum |a b|, with probability at least 1 - 2 n exp(-lambda^2 (1 - u)^2 / 2)
# per result: lambda = 8 leaves 5e-11 for n ~ 2000, under 1e-4 over the
# script's results. The fixed 2^-20 (16 u) it replaces did not grow with k:
# x.t() @ x's diagonal, sums of 1200 positive squares, comes to about 19 u
# in one float32 chain (0.55 sqrt(n) u; the Mali's unsplit gemm4 was at
# 1.31x of 2^-20, the L40S's split at 1.075x). Lost precision is still
# caught: a partial sum rounded to 16 bits, or one product dropped, is off
# by ~2^-11 or ~1/k of the magnitudes, where the bound is under 2^-15 for
# k <= 2048.
SPLIT_K_SCRIPT = r"""
import math, os, torch, torch_vulkan as tv
torch.manual_seed(0)
coop = {torch.float16: bool(tv._native.capabilities() & 16), torch.bfloat16: bool(tv._native.capabilities() & 32)}
dtypes = [torch.float32] + ([torch.float64] if tv._native.capabilities() & 1 else [])
dtypes += [t for t in (torch.float16, torch.bfloat16) if coop[t]]
LAMBDA = 8.0
worst = 0.0
for dt in dtypes:
    def close(got, a, b, alpha=1.0, beta=0.0, cin=None):
        # against the CPU's product in float64 (rounded once to 16 bits, as
        # the kernels round their float32 sums), in units of the bound above
        u = 2.0**-53 if dt == torch.float64 else 2.0**-24
        n = a.shape[-1] + 2
        a, b = a.double(), b.double()
        ref = alpha * (a @ b) + (beta * cin.double() if cin is not None else 0)
        mag = abs(alpha) * (a.abs() @ b.abs()) + (abs(beta) * cin.double().abs() if cin is not None else 0)
        # (float64: the CPU's reference is a float64 sum too, with its own error)
        tol = math.expm1(LAMBDA * math.sqrt(n) * u + n * u * u / (1 - u)) * mag * (2 if dt == torch.float64 else 1)
        if dt in (torch.float16, torch.bfloat16):
            ref = ref.to(dt).double()
            tol = tol + torch.finfo(dt).eps * ref.abs().clamp_min(torch.finfo(dt).tiny)  # (the rounding to 16 bits)
        tol = tol.clamp_min(torch.finfo(torch.float64).tiny)
        got = got.cpu().double()
        assert not torch.isnan(got).any(), "NaN"
        return float(((got - ref).abs() / tol).max())
    for m, k, n in [(70, 600, 50), (130, 1000, 257), (8, 2048, 300), (2, 513, 2), (200, 300, 16)]:
        a, b = torch.randn(m, k, dtype=dt), torch.randn(k, n, dtype=dt)
        va, vb = a.to("vk"), b.to("vk")
        runs = [(va @ vb).cpu() for _ in range(3)]
        assert all(torch.equal(runs[0], r) for r in runs[1:]), "not reproducible"
        worst = max(worst, close(runs[0], a, b))
        worst = max(worst, close((va.t().contiguous().t() @ vb.t().contiguous().t()).cpu(), a, b))  # column-major
        out = torch.empty(n, m, dtype=dt, device="vk").t()  # (a transposed result)
        torch.mm(va, vb, out=out)
        worst = max(worst, close(out, a, b))
    a, b, c = torch.randn(3, 40, 700, dtype=dt), torch.randn(3, 700, 50, dtype=dt), torch.randn(40, 50, dtype=dt)
    worst = max(worst, close(torch.baddbmm(c.to("vk"), a.to("vk"), b.to("vk"), beta=0.5, alpha=2).cpu(), a, b, 2.0, 0.5, c))
    nan = torch.full((40, 50), float("nan"), dtype=dt)
    worst = max(worst, close(torch.addmm(nan.to("vk"), a[0].to("vk"), b[0].to("vk"), beta=0).cpu(), a[0], b[0]))
    x = torch.randn(1200, 64, dtype=dt)  # (a weight gradient's x.t() @ y)
    worst = max(worst, close((x.to("vk").t() @ x.to("vk")).cpu(), x.t(), x))
    a, b = torch.randn(37, 50000, dtype=dt), torch.randn(50000, 20, dtype=dt)  # (long k, few workgroups: M84, M98)
    worst = max(worst, close((a.to("vk") @ b.to("vk")).cpu(), a, b))
    vbt = b.t().contiguous().to("vk").t()  # (b stored along k, as a weight gradient's g.t(): M121)
    worst = max(worst, close((a.to("vk") @ vbt).cpu(), a, b))
    a, b = torch.randn(300, 3001, dtype=dt), torch.randn(3001, 70, dtype=dt)  # (k pieces in multiples of 32)
    worst = max(worst, close((a.to("vk") @ b.t().contiguous().to("vk").t()).cpu(), a, b))
print(worst)
"""


@pytest.mark.parametrize("env", [dict(TORCH_VK_SPLIT_K="3"), dict(TORCH_VK_SPLIT_K="2", TORCH_VK_GEMM_TILE="m"),
                                 dict(TORCH_VK_SPLIT_K="5", TORCH_VK_GEMM_TILE="s", TORCH_VK_GEMM_GROUP="3"),
                                 dict(TORCH_VK_COMPUTE_UNITS="300")])
def test_split_k_gemm(env):
    # products split along k (shaders/splitk.slang adds the pieces' sums in a
    # fixed order: the same results from run to run) by gemmsg.slang and, where
    # the device has cooperative matrices, gemmcm.slang's tiles (and its
    # banded launch order); TORCH_VK_COMPUTE_UNITS=300 makes the GPU look big
    # enough that the default choice splits these products. (Where no kernel
    # splits k, on Arm GPUs (gemm4s.slang, gemm4.slang) and others without
    # subgroups (gemm.slang), the products run whole, within the same bound.)
    out = subprocess.run([sys.executable, "-c", SPLIT_K_SCRIPT], env=dict(os.environ, **env), capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(last_line(out.stdout)) <= 1.0  # (errors in units of the tolerance)


def test_split_k_without_compute_units():
    # gemmsg.slang's products with few output tiles and a long k (weight
    # gradients) split k on every device that runs them, including those that
    # report no compute units (Intel's integrated GPUs before Arc, lavapipe),
    # whose pieces are sized for 3 (M242): two launches, gemmsg's and
    # splitk.slang's, and the float32 sums' error at most the unsplit one's
    # bound (sqrt(k) units of float32 rounding, relative to |a| |b|)
    if tv._native.kernel_subgroup_size("gemmsg_f32") == 0 or "Mali" in tv.device_name():
        pytest.skip("float32 products do not run on gemmsg here")
    g = torch.Generator().manual_seed(9)
    for m, k, n, bt in [(32, 65536, 32, False), (27, 40000, 32, False), (64, 30000, 64, True)]:
        a = torch.randn(m, k, generator=g)
        b = torch.randn(n, k, generator=g).t() if bt else torch.randn(k, n, generator=g)
        va = a.to("vk")
        vb = b.t().contiguous().to("vk").t() if bt else b.to("vk")
        va @ vb
        tv.synchronize()
        before = tv._native.dispatch_count()
        got = va @ vb
        tv.synchronize()
        assert tv._native.dispatch_count() - before == 2, (m, k, n, bt)
        want, mag = a.double() @ b.double(), a.double().abs() @ b.double().abs()
        err = ((got.cpu().double() - want).abs() / mag).max().item()
        assert err <= k ** 0.5 * 2.0 ** -24, (m, k, n, bt, err)


def test_coopmat_coverage():
    # where the device has 16-bit cooperative matrices, gemmcm runs in
    # subgroups of 32 (TORCH_VK_DISABLE=coopmat hides them, =bfloat16 the
    # bfloat16 ones)
    for dtype, label in ((torch.float16, "f16"), (torch.bfloat16, "bf16")):
        if COOPMAT[dtype]:
            assert tv._native.kernel_subgroup_size(f"gemmcm_{label}") == 32


# torch.set_float32_matmul_precision (docs/log/M41): where the device has
# bfloat16 cooperative matrices, "medium" rounds float32 operands to bfloat16
# and "high" splits each into two bfloat16 parts, multiplied three times.
# Each product's error relative to |a b| is then at most 2^-8 + 2^-8 (+ their
# product) for "medium", and 3 (1 + 2^-8) 2^-16 for "high": the two parts'
# products dropped and the residual past them. The sums add float32's error
# (2^-20 of the products' magnitudes, as the 16-bit tests allow).
PRECISION_BOUND = {"medium": 2**-7 + 2**-16 + 2**-20, "high": 2**-14 + 2**-20}

DISPATCH_PIECES_SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
torch.manual_seed(0)
caps = tv._native.capabilities()
dtypes = [torch.float32, torch.int32] + ([torch.float64] if caps & 1 else [])
dtypes += [torch.float16, torch.bfloat16] if caps & 4 else []
def digest(x):
    return hashlib.sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
lines = []
for dt in dtypes + [torch.complex64, "high"]:
    if dt == "high":  # (float32 on bfloat16 parts, where the device has them)
        if not caps & 32:
            continue
        torch.set_float32_matmul_precision("high")
        dt = torch.float32
    def rand(*shape):
        x = torch.randn(*shape, dtype=torch.complex64 if dt == torch.complex64 else torch.float32)
        return ((x * 20).round().to(dt) if dt == torch.int32 else x.to(dt)).to("vk")
    one = 1 if dt == torch.int32 else 0.5
    out = []
    for m, k, n in [(300, 200, 500), (333, 70, 129), (45, 3000, 40)]:
        a, b = rand(m, k), rand(k, n)
        out += [a @ b, a.t().contiguous().t() @ b, a @ b.t().contiguous().t()]
    a, b, bias = rand(260, 90, ), rand(90, 310), rand(310)
    out.append(torch.addmm(bias, a, b, beta=one, alpha=2 if dt == torch.int32 else 1.5))
    x = rand(400, 300)
    out.append(x[3:390, 5:95] @ x[:90, 1:290])  # (strided views)
    a, b, c = rand(50, 20, 30), rand(50, 30, 10), rand(10)  # (many small matrices: pieces of the batch)
    out += [torch.bmm(a, b), torch.baddbmm(c, a, b, beta=one)]
    a, b = rand(3, 200, 150), rand(3, 150, 170)  # (rows of each matrix)
    out.append(torch.bmm(a, b))
    if dt in (torch.float32, torch.float16, torch.bfloat16):
        w = rand(48, 24, 3, 3)
        out.append(F.conv2d(rand(2, 24, 40, 40), w, padding=1))  # (convolutions' products)
    lines.append(f"{dt} " + " ".join(digest(o) for o in out))
    torch.set_float32_matmul_precision("highest")
print(tv.fallback_counts())
print(tv._native.dispatch_count())
print("\n".join(lines))
"""


@pytest.mark.parametrize("env", [{}, dict(TORCH_VK_GEMM="tiled"), dict(TORCH_VK_GEMM="float4"),
                                 dict(TORCH_VK_SPLIT_K="3")])
def test_products_in_dispatch_pieces_same_bits(env):
    # TORCH_VK_GEMM_DISPATCH_WORK=n (M279) caps the multiply-adds of a
    # product's dispatch (x16 for float64 and int64): past it, the same
    # kernel runs on pieces of the batch, else of whole tiles' rows, at
    # offsets of A, C and Cin. At 2^16 nearly every product here runs a piece
    # per tile row (or per few matrices of a batch), in every route (by
    # default gemmsg.slang or gemmcm.slang, else gemm.slang's tiles,
    # gemm4.slang or gemm4s.slang, and split k): the same bits as whole.
    def run(extra):
        out = subprocess.run([sys.executable, "-c", DISPATCH_PIECES_SCRIPT], env=dict(os.environ, **env, **extra),
                             capture_output=True, text=True, timeout=900)
        assert out.returncode == 0, out.stderr[-3000:]
        lines = out.stdout.strip().splitlines()
        assert lines[0] == "{}", f"ran on the CPU: {lines[0]}"
        return int(lines[1]), lines[2:]
    (n_whole, whole), (n_pieces, pieces) = run({}), run(dict(TORCH_VK_GEMM_DISPATCH_WORK=str(2**16)))
    assert len(whole) >= 3 and n_pieces > n_whole + 100, (n_whole, n_pieces)
    for w, p in zip(whole, pieces, strict=True):
        assert w == p, f"whole: {w}\npieces: {p}"


PRECISION_SCRIPT = r"""
import os, sys, torch, torch_vulkan as tv
precision, bound = sys.argv[1], float(sys.argv[2])
torch.manual_seed(0)
torch.set_float32_matmul_precision(precision)
worst = 0.0
def close(got, x, y, alpha=1.0, beta=0.0, cin=None):
    global worst
    x, y = x.double(), y.double()
    ref = alpha * (x @ y) + (beta * cin.double() if cin is not None else 0)
    mag = abs(alpha) * (x.abs() @ y.abs()) + (abs(beta) * cin.double().abs() if cin is not None else 0)
    err = (got.cpu().double() - ref).abs()
    assert (err <= bound * mag + 1e-30).all(), float((err / mag.clamp_min(1e-30)).max())
    worst = max(worst, float((err / mag.clamp_min(1e-30)).max()))
for m, k, n in [(64, 32, 64), (65, 33, 63), (17, 200, 129), (128, 1, 96), (3, 1000, 5), (300, 700, 260),
                (70, 2048, 50)]:
    a, b = torch.randn(m, k), torch.randn(k, n)
    at, bt = a.t().contiguous().t(), b.t().contiguous().t()  # (column-major)
    for x, y in [(a, b), (at, bt), (a, bt), (at, b)]:
        vx, vy = x.to("vk"), y.to("vk")
        runs = [vx @ vy for _ in range(3)]
        assert all(torch.equal(runs[0].cpu(), r.cpu()) for r in runs[1:]), "not reproducible"
        close(runs[0], a, b)
    close(a.to("vk")[::2] @ b.to("vk"), a[::2], b)  # (a strided view: staged value by value)
    out = torch.empty(n, m, device="vk").t()  # (a transposed result)
    torch.mm(a.to("vk"), b.to("vk"), out=out)
    close(out, a, b)
a, b, c = torch.randn(3, 40, 700), torch.randn(3, 50, 700), torch.randn(40, 50)
close(torch.bmm(a.to("vk"), b.to("vk").transpose(1, 2)), a, b.transpose(1, 2))
close(torch.baddbmm(c.to("vk"), a.to("vk"), b.to("vk").transpose(1, 2), beta=0.5, alpha=2.0), a, b.transpose(1, 2),
      2.0, 0.5, c)
nan = torch.full((40, 50), float("nan"))
close(torch.addmm(nan.to("vk"), a[0].to("vk"), b[0].to("vk").t(), beta=0), a[0], b[0].t())
w, bias = torch.randn(96, 700), torch.randn(96)  # (nn.Linear: x @ w.t() + bias)
close(torch.nn.functional.linear(a[0].to("vk"), w.to("vk"), bias.to("vk")), a[0], w.t(), 1.0, 1.0, bias)
x = torch.randn(1200, 64)  # (a weight gradient's x.t() @ y)
close(x.to("vk").t() @ x.to("vk"), x.t(), x)
print(worst)
"""


def float32_precision_run(precision, env=None, bound=None):
    bound = PRECISION_BOUND[precision] if bound is None else bound
    out = subprocess.run([sys.executable, "-c", PRECISION_SCRIPT, precision, repr(bound)],
                         env=dict(os.environ, **(env or {})), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return float(last_line(out.stdout))


@pytest.mark.parametrize("precision", ["high", "medium"])
def test_float32_matmul_precision(precision):
    # mm, bmm, addmm, baddbmm and linear on every layout and edge, within the
    # precision's bound per product and the same from run to run; where the
    # device has no bfloat16 cooperative matrices, the float32 products of
    # "highest"
    worst = float32_precision_run(precision)
    if COOPMAT[torch.bfloat16]:
        # (the products did run at the lower precision: "medium" loses 8
        # bits; "high"'s largest errors are those of its 16 bits)
        assert worst > (2**-12 if precision == "medium" else 2**-21), worst
    else:
        assert worst == float32_precision_run("highest", bound=PRECISION_BOUND[precision])


@pytest.mark.parametrize("env", [dict(TORCH_VK_SPLIT_K="3"), dict(TORCH_VK_SPLIT_K="2", TORCH_VK_GEMM_TILE="m"),
                                 dict(TORCH_VK_SPLIT_K="5", TORCH_VK_GEMM_TILE="s", TORCH_VK_GEMM_GROUP="3")])
@pytest.mark.parametrize("precision", ["high", "medium"])
def test_float32_matmul_precision_tiles(precision, env):
    # the same on gemmcm.slang's other tiles, banded launches and with k split
    if not COOPMAT[torch.bfloat16]:
        pytest.skip("no bfloat16 cooperative matrices")
    float32_precision_run(precision, env)


@contextlib.contextmanager
def float32_matmul_precision(precision):
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


@pytest.mark.parametrize("precision", ["high", "medium"])
def test_float32_matmul_precision_special_values(precision):
    # infinities and NaN give the float32 product's infinities and NaN (an
    # infinity times a zero is NaN, times a value whose bfloat16 low part is
    # zero is not); values bfloat16 would round to infinity stay finite;
    # the finite results keep the precision's bound
    a, b = make((40, 64), torch.float32, 1), torch.randint(-4, 5, (64, 30)).float()  # (b exact in bfloat16)
    a[3, 5] = float("inf")
    a[7, 9] = -float("inf")
    a[11, 2] = float("nan")
    b[9, 4] = 0.0
    big = torch.full((2, 3), 3.4e38)  # (> bfloat16's largest, 3.39e38)
    with float32_matmul_precision(precision), on_gpu():
        got = (a.to("vk") @ b.to("vk")).cpu()
        got_big = (big.to("vk") @ torch.full((3, 2), 0.25, device="vk")).cpu()
    want = a @ b
    assert torch.equal(torch.isnan(got), torch.isnan(want))
    assert torch.equal(torch.isposinf(got), torch.isposinf(want)) and torch.equal(torch.isneginf(got), torch.isneginf(want))
    fin = torch.isfinite(want)
    mag = a.double().abs().nan_to_num(posinf=0.0) @ b.double().abs()
    assert ((got.double() - (a.double() @ b.double()))[fin].abs() <= PRECISION_BOUND[precision] * mag[fin]).all()
    assert torch.isfinite(got_big).all(), got_big
    assert (got_big - 2.55e38).abs().max() <= 2**-7 * 2.55e38


def test_float32_matmul_precision_scope():
    # The setting is for matrix products: convolutions, pooling and
    # interpolation (written as products here), factorisations and solves
    # give the same bits at "medium" as at "highest", as on CUDA, where
    # cuDNN and cuSOLVER keep their own settings.
    x, w = make((2, 8, 20, 20), torch.float32, 1), make((16, 8, 3, 3), torch.float32, 2)
    sq = make((96, 96), torch.float32, 3)
    spd = sq @ sq.t() + 96 * torch.eye(96)
    vx, vw, vsq, vspd = x.to("vk"), w.to("vk"), sq.to("vk"), spd.to("vk")

    def ops():
        F = torch.nn.functional
        return [F.conv2d(vx, vw, padding=1), F.conv_transpose2d(vx, vw.transpose(0, 1)),
                F.interpolate(vx, size=(37, 29), mode="bilinear"), F.adaptive_avg_pool2d(vx, (7, 6)),
                torch.linalg.cholesky(vspd), torch.linalg.solve(vsq, vspd), *torch.linalg.qr(vsq)]

    with float32_matmul_precision("highest"), on_gpu():
        want = [t.cpu() for t in ops()]
    with float32_matmul_precision("medium"), on_gpu():
        got = [t.cpu() for t in ops()]
        product = (vsq @ vspd).cpu()
    for g, r in zip(got, want):
        assert torch.equal(g, r)
    if COOPMAT[torch.bfloat16]:
        with float32_matmul_precision("highest"):
            assert not torch.equal(product, (vsq @ vspd).cpu())  # (while matmul did change)


# Products past Vulkan's guaranteed 65,535 workgroups along a grid dimension
# (#131): csrc/linalg.cpp's gemm() runs them as products of pieces of C, and
# gemv4.slang, qmm8.slang and qmm4.slang fold their extra workgroups into
# another grid dimension (docs/log/M52).
def test_products_past_the_grid_limit():
    # Operands short along k, so that they stay fast on lavapipe: 4.2M
    # columns or rows pass every kernel's grid along that dimension (64 per
    # workgroup: gemm.slang; 32: gemmsg.slang with CI's 8 lanes), a batch of
    # 70,000 matrices the grid's z, 600,000 rows the 8 rows per workgroup of
    # gemv.slang and gemv4.slang.
    big = 4_200_000
    for dt in [torch.float32] + ([torch.float16] if tv._native.capabilities() & 4 else []):
        tol = dict(rtol=2e-3, atol=1e-3) if dt == torch.float16 else mm_tol(torch.float32, 3)
        a, b = make((9, 3), torch.float32, 1).to(dt), make((3, big), torch.float32, 2).to(dt)
        with on_gpu():
            got = a.to("vk") @ b.to("vk")
        check(got, (a.float() @ b.float()).to(dt), **tol)
        del got
        with on_gpu():  # (rows)
            got = b.to("vk").t() @ a.to("vk").t()
        check(got, (b.float().t() @ a.float().t()).to(dt), **tol)
        del got
    a, b = make((70_000, 2, 3), torch.float32, 3), make((70_000, 3, 2), torch.float32, 4)
    out = torch.empty(2, 70_000, 2, device="vk").transpose(0, 1)  # (a strided out=)
    bias = make((2,), torch.float32, 5)
    with on_gpu():
        torch.bmm(a.to("vk"), b.to("vk"), out=out)
        got_add = torch.baddbmm(bias.to("vk"), a.to("vk"), b.to("vk"), beta=0.5, alpha=2.0)
    check(out, torch.bmm(a, b), **mm_tol(torch.float32, 3))
    check(got_add, torch.baddbmm(bias, a, b, beta=0.5, alpha=2.0), **mm_tol(torch.float32, 3))
    m, v, c, x = (make((600_000, 3), torch.float32, 6), make((3,), torch.float32, 7),
                  make((600_000,), torch.float32, 8), make((4, 3), torch.float32, 9))
    with on_gpu():
        got_mv = torch.addmv(c.to("vk"), m.to("vk"), v.to("vk"), beta=0.5)
        got_vm = v.to("vk") @ m.to("vk").t()
        got_lin = torch.nn.functional.linear(x.to("vk"), m.to("vk"))
    check(got_mv, torch.addmv(c, m, v, beta=0.5), **mm_tol(torch.float32, 3))
    check(got_vm, v @ m.t(), **mm_tol(torch.float32, 3))
    check(got_lin, torch.nn.functional.linear(x, m), **mm_tol(torch.float32, 3))


PIECES_SCRIPT = r"""
import torch, torch_vulkan as tv
torch.manual_seed(0)
caps = tv._native.capabilities()
dtypes = [torch.float32, torch.int32] + ([torch.float64] if caps & 1 else [])
dtypes += [torch.float16, torch.bfloat16] if caps & 4 else []
worst = 0.0
for dt in dtypes + [torch.complex64, "high"]:
    if dt == "high":  # (float32 on bfloat16 parts, shaders/bf16parts.slang, where the device has them)
        if not caps & 32:
            continue
        torch.set_float32_matmul_precision("high")
        dt = torch.float32
    wide = torch.complex128 if dt == torch.complex64 else torch.float64
    def rand(*shape):
        x = torch.randn(*shape, dtype=torch.complex64 if dt == torch.complex64 else torch.float32)
        return (x * 20).round().to(dt) if dt == torch.int32 else x.to(dt)
    def ref(a, b, alpha=1, beta=0, cin=None):
        # the product in float64 (complex128) rounded to dt, and the
        # products' magnitudes
        r = alpha * (a.to(wide) @ b.to(wide)) + (beta * cin.to(wide) if cin is not None else 0)
        mag = abs(alpha) * (a.to(wide).abs() @ b.to(wide).abs()) + (abs(beta) * cin.to(wide).abs() if cin is not None else 0)
        return r.to(dt), mag.double()
    def close(got, want, mag):
        # an ulp of dt (16-bit types) and summation error relative to the
        # products' magnitudes (2^-13 at "high": docs/log/M41)
        global worst
        got = got.cpu()
        assert got.dtype == want.dtype and got.shape == want.shape, (got.dtype, got.shape, want.shape)
        if dt == torch.int32:
            assert torch.equal(got, want)
            return
        assert not torch.isnan(got).any(), "NaN"
        eps = {torch.float16: 2**-10, torch.bfloat16: 2**-7}.get(dt, 0.0)
        rel = 2**-48 if dt == torch.float64 else 2**-13 if torch.get_float32_matmul_precision() == "high" else 2**-20
        tol = eps * want.abs().double() + rel * mag + 1e-30
        worst = max(worst, float(((got.to(wide) - want.to(wide)).abs().double() / tol).max()))
    one, half = (1, 1) if dt == torch.int32 else (1.0, 0.5)
    # (sizes past TORCH_VK_GEMM_PIECE=512: pieces of 512, 256 and 432 for 1200)
    for m, k, n in [(1200, 40, 1300), (1200, 3, 9), (9, 37, 1200), (1, 20, 1300), (1300, 20, 1), (5, 33, 1200)]:
        a, b = rand(m, k), rand(k, n)
        va, vb = a.to("vk"), b.to("vk")
        want, mag = ref(a, b)
        close(va @ vb, want, mag)
        close(va.t().contiguous().t() @ vb.t().contiguous().t(), want, mag)  # (column-major operands)
        out = torch.empty(n, m, dtype=dt, device="vk").t()  # (a transposed result)
        torch.mm(va, vb, out=out)
        close(out, want, mag)
    a, b, bias = rand(1100, 30), rand(30, 1250), rand(1250)
    want, mag = ref(a, b, 2, half, bias.expand(1100, 1250))
    close(torch.addmm(bias.to("vk"), a.to("vk"), b.to("vk"), beta=half, alpha=2), want, mag)
    x = rand(1300, 50)
    want, mag = ref(x[3:1203, 5:45], x[:40, 1:1290])
    close(x.to("vk")[3:1203, 5:45] @ x.to("vk")[:40, 1:1290], want, mag)  # (strided views)
    a, b, c = rand(1100, 3, 5), rand(1100, 5, 4), rand(4)  # (a batch past the piece, a broadcast bias)
    want, mag = ref(a, b, one, one, c.expand(1100, 3, 4))
    close(torch.baddbmm(c.to("vk"), a.to("vk"), b.to("vk")), want, mag)
    a, b = rand(2, 700, 20), rand(2, 20, 600)
    want, mag = ref(a, b)
    close(torch.bmm(a.to("vk"), b.to("vk")), want, mag)
    torch.set_float32_matmul_precision("highest")
if caps & 8 and caps & 4:
    # int8 weights with 600,000 output columns: past the grid's 65,535
    # workgroups of 8 columns (gemv4.slang, or qmm8.slang's ROWS with
    # TORCH_VK_GEMV=scalar)
    a, w, s = torch.randn(2, 16), torch.randint(-128, 128, (600_000, 16), dtype=torch.int8), torch.rand(600_000) / 50
    want = a.double() @ (w.double() * s.double()[:, None]).t()
    mag = a.double().abs() @ (w.double() * s.double()[:, None]).abs().t()
    got = torch._weight_int8pack_mm(a.to("vk"), w.to("vk"), s.to("vk")).cpu().double()
    worst = max(worst, float(((got - want).abs() / (2**-20 * mag + 2**-24 * want.abs() + 1e-30)).max()))
print(tv.fallback_counts())
print(worst)
"""


@pytest.mark.parametrize("env", [{}, dict(TORCH_VK_GEMM="tiled"), dict(TORCH_VK_GEMM="float4"),
                                 dict(TORCH_VK_GEMV="vector"), dict(TORCH_VK_GEMV="scalar"),
                                 dict(TORCH_VK_SPLIT_K="2")])
def test_products_in_pieces(env):
    # TORCH_VK_GEMM_PIECE=512 runs products with more than 512 rows, columns
    # or matrices in pieces, as gemm() runs those past the grid's limit:
    # each route (by default gemmsg.slang, and gemmcm.slang for 16-bit types
    # and float32 at "high" where the device has cooperative matrices; forced
    # by the other switches: gemm.slang's tiles, gemm4.slang or gemm4s.slang,
    # gemv4.slang, gemv.slang, split k) on pieces at offsets of C, A and B,
    # with cin, strided and transposed operands
    env = dict(os.environ, TORCH_VK_GEMM_PIECE="512", **env)
    out = subprocess.run([sys.executable, "-c", PIECES_SCRIPT], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    lines = out.stdout.strip().splitlines()
    assert lines[-2] == "{}", f"ran on the CPU: {lines[-2]}"
    assert float(lines[-1]) <= 1.0, lines[-1]

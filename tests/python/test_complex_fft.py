"""Complex numbers and FFTs on "vk" vs the CPU."""

import contextlib
import itertools
import math

import pytest
import torch

import torch_vulkan as tv
from _util import ALL, COMPLEX, FLOATS, NUMERIC, check, make, make_complex, on_gpu


def fft_tol(dtype, n):
    eps = 2**-23 if dtype in (torch.complex64, torch.float32) else 2**-52
    return dict(rtol=0, atol=8 * eps * math.log2(max(n, 2)) * n**0.5 * 4)


@pytest.mark.parametrize("dtype", COMPLEX)
def test_complex_arithmetic(dtype):
    a, b = make_complex((7, 9), dtype, 1), make_complex((9,), dtype, 2)
    va, vb = a.to("vk"), b.to("vk")
    with on_gpu():
        results = [va + vb, va - 2 * vb, va * vb, va / vb, -va, va * (1 + 2j), va + 3.5, torch.add(va, vb, alpha=0.5)]
    expected = [a + b, a - 2 * b, a * b, a / b, -a, a * (1 + 2j), a + 3.5, torch.add(a, b, alpha=0.5)]
    for got, want in zip(results, expected):
        assert got.dtype == want.dtype
        check(got, want)
    with on_gpu():
        mag = va.abs()
        conj = va.conj().clone()
        filled = torch.full((3,), 1 - 2j, dtype=dtype, device="vk")
    check(mag, a.abs())
    check(conj, a.conj())
    check(filled, torch.full((3,), 1 - 2j, dtype=dtype))
    check(torch.view_as_real(va), torch.view_as_real(a))
    check(va.real + va.imag, a.real + a.imag)


@pytest.mark.float64
def test_complex_casts():
    x = make((5, 4), torch.float64)
    c = make_complex((5, 4), torch.complex64)
    with on_gpu():
        results = [x.to("vk").to(torch.complex128), c.to("vk").to(torch.complex128), c.to("vk").to(torch.complex64)]
    for got, want in zip(results, [x.to(torch.complex128), c.to(torch.complex128), c]):
        check(got, want)


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize("n", [1, 2, 8, 64, 1024, 3, 5, 12, 100, 1000, 4097, 17, 1009, 17 * 13])
def test_fft_sizes(dtype, n):
    # (4097, 17, 1009 and 17 13: a prime factor past 13, Bluestein's)
    x = make_complex((3, n), dtype)
    with on_gpu():
        got = torch.fft.fft(x.to("vk"))
        back = torch.fft.ifft(got)
    check(got, torch.fft.fft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [16, 100, 257])
def test_rfft_irfft(dtype, n):
    x = make((4, n), dtype)
    with on_gpu():
        spec = torch.fft.rfft(x.to("vk"))
        back = torch.fft.irfft(spec, n=n)
    cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    check(spec, torch.fft.rfft(x), **fft_tol(cdtype, n))
    check(back, x, **fft_tol(cdtype, n))


@pytest.mark.float64
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fftn_dims_and_norms(norm):
    x = make_complex((6, 10, 16), torch.complex128)
    v = x.to("vk")
    with on_gpu():
        results = [torch.fft.fftn(v, norm=norm), torch.fft.fft2(v, norm=norm), torch.fft.ifft(v, dim=0, norm=norm),
                   torch.fft.fft(v.transpose(0, 2), dim=1, norm=norm)]
    expected = [torch.fft.fftn(x, norm=norm), torch.fft.fft2(x, norm=norm), torch.fft.ifft(x, dim=0, norm=norm),
                torch.fft.fft(x.transpose(0, 2), dim=1, norm=norm)]
    for got, want in zip(results, expected):
        check(got, want, **fft_tol(torch.complex128, 960))
    r = make((6, 10, 16), torch.float64)
    with on_gpu():
        got = torch.fft.irfftn(torch.fft.rfftn(r.to("vk"), norm=norm), s=r.shape, norm=norm)
    check(got, r, **fft_tol(torch.complex128, 960))


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize("n", [1 << 11, 1 << 12, 1 << 13, 1 << 15, 1 << 17, 3 << 11])
def test_fft_radix_passes(dtype, n):
    # rows longer than fft.slang's LOCAL_MAX: radix-r passes (fft_radix.slang),
    # log2(n) odd and even (a last radix-2 stage or not), and Bluestein over them
    x = make_complex((2, n), dtype, 3)
    with on_gpu():
        got = torch.fft.fft(x.to("vk"))
        back = torch.fft.ifft(got)
    check(got, torch.fft.fft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize("shape", [(1000, 2), (333, 16), (7, 5, 64), (129, 512), (3, 1024), (70000, 4)])
def test_fft_short_rows(dtype, shape):
    # rows up to fft_radix.slang's BUDGET: one radix-n pass, several rows per
    # workgroup, a partial last block, and more blocks than workgroups
    x = make_complex(shape, dtype, 7)
    n = shape[-1]
    with on_gpu():
        got = torch.fft.fft(x.to("vk"))
        back = torch.fft.ifft(got)
        cols = torch.fft.fft(x.to("vk"), dim=0)
    check(got, torch.fft.fft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))
    check(cols, torch.fft.fft(x, dim=0), **fft_tol(dtype, shape[0] * 4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [2, 4, 6, 30, 2048, 1 << 13, 1 << 15 | 2, 5, 9])
def test_real_transforms_half_length(dtype, n):
    # even lengths: fft.slang's FFT_R2C / FFT_C2R around a half-length FFT
    # (odd ones the full-length path); onesided and full spectra, an input at
    # an odd storage offset, and irfft ignoring X[0]'s and X[n/2]'s imaginary
    # parts as the CPU does
    cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    x = make((3, n + 1), dtype, 4)
    spec_in = make_complex((3, n // 2 + 1), cdtype, 5)
    v, s = x.to("vk"), spec_in.to("vk")
    with on_gpu():
        got = [torch.fft.rfft(v[:, 1:]), torch.fft.fft(v[:, 1:]), torch.fft.irfft(s, n=n),
               torch.fft.hfft(s, n=n), torch.fft.ihfft(v[:, 1:])]
    want = [torch.fft.rfft(x[:, 1:]), torch.fft.fft(x[:, 1:]), torch.fft.irfft(spec_in, n=n),
            torch.fft.hfft(spec_in, n=n), torch.fft.ihfft(x[:, 1:])]
    for g, w in zip(got, want):
        check(g, w, **fft_tol(cdtype, n * 4))


@pytest.mark.float64
def test_real_transforms_nd():
    # rfftn / irfftn over dims in any order: the last dim's half-length real
    # transform, then the others' complex ones
    r = make((6, 8, 10), torch.float64, 6)
    v = r.to("vk")
    with on_gpu():
        got = [torch.fft.rfftn(v, dim=(0, 2)), torch.fft.rfftn(v, dim=(2, 0)), torch.fft.rfft2(v, norm="ortho"),
               torch.fft.irfftn(torch.fft.rfftn(v, dim=(1, 2)), s=(8, 10), dim=(1, 2))]
    want = [torch.fft.rfftn(r, dim=(0, 2)), torch.fft.rfftn(r, dim=(2, 0)), torch.fft.rfft2(r, norm="ortho"),
            torch.fft.irfftn(torch.fft.rfftn(r, dim=(1, 2)), s=(8, 10), dim=(1, 2))]
    for g, w in zip(got, want):
        check(g, w, **fft_tol(torch.complex128, 480))


@pytest.mark.float64
def test_fft_large_float64_accuracy():
    x = make_complex((1 << 16,), torch.complex128)
    with on_gpu():
        got = torch.fft.fft(x.to("vk")).cpu()
    err = (got - torch.fft.fft(x)).abs().max().item()
    assert err < 1e-11, err


def test_complex_views_alias():
    x = make_complex((4, 5), torch.complex64)
    v = x.to("vk")
    with on_gpu():
        v.real.add_(1.0)
        v.imag.mul_(2.0)
        r = torch.view_as_real(v)
        back = torch.view_as_complex(r)
    x.real.add_(1.0)
    x.imag.mul_(2.0)
    check(v, x)
    check(back, x)
    u = make((10,), torch.float32)
    with on_gpu():
        w = u.to("vk").unfold(0, 4, 2) * 1
    check(w, u.unfold(0, 4, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rfft_long_rows(dtype):
    # (rows the register passes take: fft_reg.slang's last pass writes the
    # half spectrum itself, columns paired with their mirrors)
    for bits in (15, 18, 21, 22):
        x = make((2, 1 << bits), dtype, bits)
        with on_gpu():
            got = torch.fft.rfft(x.to("vk"))
        want = torch.fft.rfft(x.double()).to(got.dtype)
        tol = 2e-6 if dtype == torch.float32 else 1e-13
        check(got, want, rtol=0, atol=tol * want.abs().max().item())


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_irfft_long_rows(dtype):
    # (rows the register passes take: fft_reg.slang's first pass folds the
    # half spectrum itself; with extra values past n + 1, which irfft ignores,
    # the input rows are longer than the transform's)
    for bits, extra in ((15, 0), (18, 0), (18, 5), (20, 0), (21, 0), (22, 3)):
        n = 1 << (bits + 1)
        x = make_complex((2, n // 2 + 1 + extra), dtype, bits)
        with on_gpu():
            got = torch.fft.irfft(x.to("vk"), n=n)
        want = torch.fft.irfft(x.to(torch.complex128), n=n).to(got.dtype)
        tol = 2e-6 if dtype == torch.complex64 else 1e-13
        check(got, want, rtol=0, atol=tol * want.abs().max().item())


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize(
    "n", [3, 6, 7, 9, 10, 11, 13, 15, 25, 35, 49, 60, 105, 121, 143, 169, 343, 360, 1000, 1001, 1536, 2000, 2016]
)
@pytest.mark.parametrize("batch", [1, 5, 700])
def test_fft_mixed_radix(dtype, n, batch):
    # lengths 2^a 3^b 5^c 7^d 11^e 13^f in shared memory (fft.slang
    # FFT_MIXED; complex128 from 1024 as two shorter transforms): one or
    # several rows per workgroup, a partial last block of rows
    x = make_complex((batch, n), dtype, 11)
    with on_gpu():
        got = torch.fft.fft(x.to("vk"))
        back = torch.fft.ifft(got)
    check(got, torch.fft.fft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [12, 90, 1000, 1050])
def test_real_transforms_mixed_radix(dtype, n):
    # even lengths at half length (6, 45, 500, 525: mixed radix)
    x = make((4, n), dtype, 3)
    with on_gpu():
        spec = torch.fft.rfft(x.to("vk"))
        back = torch.fft.irfft(spec, n)
    check(spec, torch.fft.rfft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))


@pytest.mark.parametrize("dtype", COMPLEX)
@pytest.mark.parametrize("n", [1050, 2187, 2500, 6144, 10000, 44100, 3**9 * 5, 1859, 11**3 * 13, 13**4, 143000])
def test_fft_four_step(dtype, n):
    # smooth lengths past shared memory as two shorter transforms
    # (csrc/fft.cpp fft_four_step: n1 n2 with both in shared memory, a
    # power of two, or itself split)
    x = make_complex((3, n), dtype, 5)
    with on_gpu():
        got = torch.fft.fft(x.to("vk"))
        back = torch.fft.ifft(got)
    check(got, torch.fft.fft(x), **fft_tol(dtype, n))
    check(back, x, **fft_tol(dtype, n))

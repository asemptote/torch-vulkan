"""Neural-network ops on "vk" vs the CPU (M12), forward and backward."""

import contextlib
import hashlib
import itertools
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from _util import HAS_FLOAT64, MAX_NUMEL, SINGLE_THREADED_CPU, check, last_line, make, on_gpu

import torch_vulkan as tv

TOL = dict(rtol=2e-4, atol=2e-4)


def grads(fn, *tensors):
    """fn's output and the gradients of sum(output * r) w.r.t. tensors (r fixed)."""
    leaves = [t.detach().requires_grad_() for t in tensors]
    out = fn(*leaves)
    r = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out.device, out.dtype)
    (out * r).sum().backward()
    return [out.detach()] + [t.grad for t in leaves]


def compare_with_cpu(fn, *tensors, tol=TOL):
    want = grads(fn, *tensors)
    with on_gpu():
        got = grads(fn, *(t.to("vk") for t in tensors))
    for g, w in zip(got, want):
        check(g, w, **tol)


CONV_CASES = [
    # dims, in_ch, out_ch, kernel, stride, padding, dilation, groups
    (1, 3, 5, 3, 1, 1, 1, 1),
    (1, 4, 6, 4, 2, 0, 2, 2),
    (2, 3, 8, 3, 1, 1, 1, 1),
    (2, 4, 4, (3, 2), (2, 1), (1, 0), (1, 2), 4),
    (2, 6, 9, 5, 3, 2, 1, 3),
    (3, 2, 4, 3, 2, 1, 1, 1),
    # depthwise (one input channel per group: multiply-adds per tap)
    (1, 6, 12, 5, 2, 2, 2, 6),
    (3, 3, 3, 2, 1, 1, 1, 3),
]


@pytest.mark.parametrize("dims,cin,cout,k,stride,pad,dil,groups", CONV_CASES)
def test_conv(dims, cin, cout, k, stride, pad, dil, groups):
    spatial = (11, 9, 7)[:dims]
    x = make((2, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cout, cin // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    compare_with_cpu(lambda x, w, b: conv(x, w, b, stride, pad, dil, groups), x, w, b)


@pytest.mark.parametrize("dims,cin,cout,k,stride,pad,dil,groups", [
    (1, 6, 9, 3, 1, 1, 1, 3), (1, 16, 12, 7, 1, 9, 3, 1), (2, 4, 6, (3, 2), (2, 1), 1, 1, 2)])
def test_conv_one_sample(dims, cin, cout, k, stride, pad, dil, groups):
    # batches of one: the products run per group, the columns as rows along
    # the output positions (convolution.cpp), here with lengths and K not
    # multiples of 4
    spatial = (301, 9, 7)[:dims]
    x = make((1, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cout, cin // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    compare_with_cpu(lambda x, w, b: conv(x, w, b, stride, pad, dil, groups), x, w, b)
    compare_with_cpu(lambda x, w: conv(x, w, None, stride, pad, dil, groups), x, w)


@pytest.mark.parametrize("dims,cin,cout,k,stride,pad,dil,groups,outpad", [
    (1, 3, 5, 3, 2, 1, 1, 1, 1),
    (2, 4, 6, 3, 2, 1, 1, 2, (1, 0)),
    (2, 3, 4, (2, 4), (3, 1), (0, 2), (2, 1), 1, (2, 0)),
    (3, 2, 2, 3, 1, 0, 1, 2, 0),
])
def test_conv_transpose(dims, cin, cout, k, stride, pad, dil, groups, outpad):
    spatial = (6, 5, 4)[:dims]
    x = make((2, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cin, cout // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d][dims - 1]
    compare_with_cpu(lambda x, w, b: conv(x, w, b, stride, pad, outpad, groups, dil), x, w, b)


@pytest.mark.parametrize("dims,n,cin,cout,k,stride,pad,dil,groups,outpad,length", [
    # Kokoro's upsampling convolutions (scaled down): K a multiple of the stride
    (1, 1, 8, 4, 20, 10, 5, 1, 1, 0, 9),
    (1, 1, 6, 4, 12, 6, 3, 1, 1, 0, 9),
    # depthwise stride-2 upsampling, K not a multiple of the stride
    (1, 2, 6, 6, 3, 2, 1, 1, 6, 1, 13),
    # padding past T - 1 (the phase convolution crops its input), output_padding
    (1, 2, 3, 5, 5, 2, 7, 1, 1, 1, 17),
    # dilation coprime to the stride (phases with different taps), output_padding >= stride
    (1, 2, 4, 3, 4, (3,), 2, 2, 1, 1, 10),
    (1, 1, 4, 3, 5, 2, 0, 3, 1, 2, 7),
    # 2-D: strided and stride-1 dims mixed, dilation on the stride-1 dim, groups
    (2, 2, 4, 6, (4, 3), (2, 1), (1, 2), (1, 2), 2, (1, 0), 6),
    (2, 1, 3, 4, 4, 2, 1, 1, 1, 0, 7),
    (2, 2, 4, 4, (5, 3), (3, 2), (2, 0), 1, 4, (2, 1), 5),
    (3, 1, 2, 3, 3, 2, 1, 1, 1, 1, 4),
])
def test_conv_transpose_phases(dims, n, cin, cout, k, stride, pad, dil, groups, outpad, length):
    # strided transposed convolutions run as one convolution per phase
    # (convolution.cpp: conv_transpose_phases)
    spatial = (length, length - 1, length - 2)[:dims]
    x = make((n, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cin, cout // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d][dims - 1]
    compare_with_cpu(lambda x, w, b: conv(x, w, b, stride, pad, outpad, groups, dil), x, w, b)
    compare_with_cpu(lambda x, w: conv(x, w, None, stride, pad, outpad, groups, dil), x, w)


@pytest.mark.parametrize("dims,n,cin,cout,k,stride,pad,dil,groups,outpad,length", [
    (1, 2, 4, 6, 1, 2, 0, 1, 1, 0, 9),
    (1, 1, 3, 3, 1, 3, 1, 2, 3, 2, 8),
    (2, 2, 8, 6, 1, 2, 0, 1, 2, 1, 7),
    (2, 1, 4, 4, (1, 3), (2, 1), (0, 1), (1, 2), 1, (1, 0), 6),
    (2, 1, 4, 4, 1, (3, 2), (1, 0), 1, 1, (2, 1), 5),
    (3, 1, 2, 3, 1, 2, 0, 1, 1, 1, 4),
])
def test_conv_transpose_single_taps(dims, n, cin, cout, k, stride, pad, dil, groups, outpad, length):
    # strided dims with a 1-tap kernel (ResNet's downsampling convolutions'
    # input gradients): a stride-1 product scattered into every s-th output
    # (convolution.cpp: conv_transpose_single_taps, M83)
    spatial = (length, length - 1, length - 2)[:dims]
    x = make((n, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cin, cout // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d][dims - 1]
    compare_with_cpu(lambda x, w, b: conv(x, w, b, stride, pad, outpad, groups, dil), x, w, b)
    compare_with_cpu(lambda x, w: conv(x, w, None, stride, pad, outpad, groups, dil), x, w)


def test_strided_1x1_conv_backward():
    # the input gradient of a strided 1 x 1 convolution, as ResNet's
    # downsampling: single taps, not the zero-inserted gradient
    x = make((4, 16, 14, 14), torch.float32)
    w = make((32, 16, 1, 1), torch.float32, 1)
    g = make((4, 32, 7, 7), torch.float32, 2)
    args = ([0], [2, 2], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False])
    with on_gpu():
        gi, gw, _ = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), *args)
    ei, ew, _ = torch.ops.aten.convolution_backward(g.float(), x.float(), w.float(), *args)
    torch.testing.assert_close(gi.cpu(), ei, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gw.cpu(), ew, rtol=1e-4, atol=1e-4)
    assert gi.cpu()[:, :, 1::2].abs().sum() == 0 and gi.cpu()[:, :, :, 1::2].abs().sum() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int32])
def test_conv_transpose_phases_dtypes(dtype):
    x = make((1, 8, 23), torch.float32)
    w = make((8, 4, 12), torch.float32, 1)
    b = make((4,), torch.float32, 2)
    if dtype == torch.int32:
        x, w, b = (t.mul(4).round().to(dtype) for t in (x, w, b))
        tol = dict(rtol=0, atol=0)
    else:
        x, w, b = (t.to(dtype) for t in (x, w, b))
        tol = dict(rtol=1e-2, atol=1e-2)
    want = F.conv_transpose1d(x.float(), w.float(), b.float(), 6, 3).to(dtype)
    with on_gpu():
        got = F.conv_transpose1d(x.to("vk"), w.to("vk"), b.to("vk"), 6, 3)
    check(got, want, **tol)


@pytest.mark.parametrize("dims,n,cin,cout,k,stride,pad,outpad,groups,length", [
    # ResNet's stride-2 3 x 3 input gradient (scaled down), even and odd sizes
    (2, 2, 8, 6, 3, 2, 1, 1, 1, 7),
    (2, 1, 6, 4, 3, 2, 1, 0, 2, 8),
    # padding 0 (phase 1's outputs start at q = 0), K = 5, stride 3, groups
    (2, 2, 4, 6, (5, 3), (3, 2), (0, 1), (2, 1), 2, 6),
    # one strided dim beside a stride-1 dim, 7 taps (a stem's gradient)
    (2, 1, 3, 5, 7, (2, 1), 3, (1, 0), 1, 9),
    (1, 3, 5, 4, 3, 2, 2, 1, 1, 11),
    (3, 1, 2, 3, 3, 2, 1, 1, 1, 5),
])
def test_conv_transpose_exact_phases(dims, n, cin, cout, k, stride, pad, outpad, groups, length):
    # strided transposed convolutions whose kernel is not a multiple of the
    # stride run one convolution per phase with that phase's own taps
    # (convolution.cpp: conv_transpose_exact_phases, M234); float32 against
    # float64, and int32 exactly
    spatial = (length, length - 1, length - 2)[:dims]
    ks = k if isinstance(k, tuple) else (k,) * dims
    x = make((n, cin) + spatial, torch.float64)
    w = make((cin, cout // groups) + ks, torch.float64, 1)
    b = make((cout,), torch.float64, 2)
    conv = [F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d][dims - 1]
    want = conv(x, w, b, stride, pad, outpad, groups)
    with on_gpu():
        got = conv(x.float().to("vk"), w.float().to("vk"), b.float().to("vk"), stride, pad, outpad, groups).cpu()
    assert got.shape == want.shape
    mag = conv(x.abs(), w.abs(), b.abs(), stride, pad, outpad, groups)
    assert ((got.double() - want).abs() <= 16 * 2**-24 * mag + 1e-30).all()
    xi, wi, bi = (t.mul(3).round().to(torch.int32) for t in (x, w, b))
    with on_gpu():
        got = conv(xi.to("vk"), wi.to("vk"), bi.to("vk"), stride, pad, outpad, groups)
    check(got, conv(xi.double(), wi.double(), bi.double(), stride, pad, outpad, groups).to(torch.int32),
          rtol=0, atol=0)


@pytest.mark.parametrize("exact", ["0", "1"])
def test_conv_transpose_phase_routes_switched(exact):
    # the phase tests with the exact-tap phases forced off and on
    # (TORCH_VK_CONVT_EXACT), in a subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv_transpose and not switched"],
                         env=dict(os.environ, TORCH_VK_CONVT_EXACT=exact), capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


def depthwise_case(dims, mult, k, stride, pad, dil, n, length):
    """A depthwise convolution (5 channels, mult outputs each) and its inputs."""
    c = 5
    spatial = (length, length - 2, length - 1)[:dims]
    x = make((n, c) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((c * mult, 1) + ks, torch.float32, 1)
    b = make((c * mult,), torch.float32, 2)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    return (lambda x, w, b: conv(x, w, b, stride, pad, dil, c)), x, w, b


@pytest.mark.parametrize("dims,mult,k,stride,pad,dil,n,length", [
    (1, 1, 3, 1, 1, 1, 2, 30), (1, 3, 31, 1, 15, 1, 1, 64), (1, 2, 5, 3, 0, 2, 2, 41),
    (2, 1, 3, 1, 1, 1, 2, 12), (2, 1, 3, 2, 1, 1, 3, 13), (2, 2, (7, 5), 1, (3, 2), 1, 1, 15),
    (2, 1, (3, 1), (1, 2), (0, 0), (2, 1), 2, 9), (3, 1, 3, 1, 1, 1, 1, 7), (3, 2, (2, 3, 1), 2, 1, (1, 2, 1), 2, 8),
])
def test_conv_depthwise(dims, mult, k, stride, pad, dil, n, length):
    # one input channel per group, mult outputs each: shaders/dwconv.slang,
    # forward (one launch) and backward (the weight's gradient in one launch);
    # taps past 32, strides, dilations
    fn, x, w, b = depthwise_case(dims, mult, k, stride, pad, dil, n, length)
    compare_with_cpu(fn, x, w, b)
    compare_with_cpu(lambda x, w: fn(x, w, None), x, w)
    with on_gpu():
        before = tv._native.dispatch_count()
        fn(x.to("vk"), w.to("vk"), b.to("vk"))
        assert tv._native.dispatch_count() - before == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int32, torch.int64,
                                   pytest.param(torch.float64, marks=pytest.mark.float64)])
def test_conv_depthwise_dtypes(dtype):
    x = make((2, 6, 17, 13), torch.float32)
    w = make((12, 1, 3, 3), torch.float32, 1)
    b = make((12,), torch.float32, 2)
    if dtype in (torch.int32, torch.int64):
        x, w, b = (t.mul(4).round().to(dtype) for t in (x, w, b))
        want = F.conv2d(x.double(), w.double(), b.double(), 2, 1, 1, 6).to(dtype)
        tol = dict(rtol=0, atol=0)
    elif dtype == torch.float64:
        x, w, b = (t.to(dtype) for t in (x, w, b))
        want = F.conv2d(x, w, b, 2, 1, 1, 6)
        tol = dict(rtol=1e-12, atol=1e-12)
    else:
        # float32 sums rounded once: within one rounding of the exact result
        x, w, b = (t.to(dtype) for t in (x, w, b))
        want = F.conv2d(x.double(), w.double(), b.double(), 2, 1, 1, 6).to(dtype)
        tol = dict(rtol=torch.finfo(dtype).eps, atol=1e-3)
    with on_gpu():
        got = F.conv2d(x.to("vk"), w.to("vk"), b.to("vk"), 2, 1, 1, 6)
    check(got, want, **tol)


@pytest.mark.parametrize("dims,c,m,size,k,stride,pad,dil", [
    (2, 6, 1, (17, 13), 3, 2, 1, 1), (2, 4, 2, (16, 16), 5, 2, 2, 1), (2, 3, 1, (11, 12), 3, (2, 1), 1, 1),
    (2, 5, 1, (15, 14), 3, 3, 0, 2), (1, 4, 3, (29,), 4, 2, 1, 1), (3, 2, 1, (7, 6, 9), 3, 2, 1, 1)])
def test_conv_depthwise_strided_input_grad(dims, c, m, size, k, stride, pad, dil):
    # the input's gradient of a strided depthwise convolution, gathered in
    # one launch (dwconv.slang MODE 4, a block of stride-many input elements
    # an invocation, M191, on AMD and Intel; elsewhere M96's MODE 3, an
    # invocation per element; both switched below), against the CPU
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    x = make((3, c) + size, torch.float32)
    w = make((c * m, 1) + (k,) * dims, torch.float32, 1)
    compare_with_cpu(lambda x, w: conv(x, w, None, stride, pad, dil, c), x, w)
    for dtype in [torch.float16, torch.bfloat16]:
        xh, wh = x.to(dtype), w.to(dtype)
        y = conv(xh.double(), wh.double(), None, stride, pad, dil, c)
        g = make(y.shape, torch.float32, 2).to(dtype)
        args = ([0], [stride] * dims if isinstance(stride, int) else list(stride), [pad] * dims, [dil] * dims,
                False, [0] * dims, c, [True, False, False])
        want = torch.ops.aten.convolution_backward(g.double(), xh.double(), wh.double(), *args)[0]
        with on_gpu():
            got = torch.ops.aten.convolution_backward(g.to("vk"), xh.to("vk"), wh.to("vk"), *args)[0]
        # summed in float32 and rounded once
        check(got, want.to(dtype), rtol=torch.finfo(dtype).eps, atol=2e-2)


@pytest.mark.parametrize("dims,cg,groups,m,size,k,stride,pad,dil", [
    (2, 4, 3, 4, (17, 13), 3, 2, 1, 1), (2, 8, 2, 8, (16, 15), 3, 2, 1, 1), (2, 16, 2, 16, (9, 9), 3, 2, 1, 1),
    (2, 2, 3, 5, (12, 11), 3, (2, 1), 1, 1), (2, 3, 2, 2, (15, 14), 3, 3, 0, 2), (1, 4, 2, 3, (29,), 4, 2, 1, 1),
    (3, 2, 2, 2, (7, 6, 9), 3, 2, 1, 1), (2, 32, 1, 4, (8, 8), 3, 2, 1, 1)])
def test_conv_grouped_strided_input_grad(dims, cg, groups, m, size, k, stride, pad, dil):
    # the input's gradient of a strided grouped convolution (cg input and m
    # output channels a group), gathered in one launch (dwconv.slang MODE 4,
    # M191) for up to 16 input channels a group on AMD and 4 on Intel, else
    # the transposed convolution by phases (and test_strided_input_grad_switched
    # below: MODE 4 for all), against the CPU
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    x = make((3, cg * groups) + size, torch.float32)
    w = make((m * groups, cg) + (k,) * dims, torch.float32, 1)
    compare_with_cpu(lambda x, w: conv(x, w, None, stride, pad, dil, groups), x, w)
    for dtype in [torch.float16, torch.bfloat16]:
        xh, wh = x.to(dtype), w.to(dtype)
        y = conv(xh.double(), wh.double(), None, stride, pad, dil, groups)
        g = make(y.shape, torch.float32, 2).to(dtype)
        args = ([0], [stride] * dims if isinstance(stride, int) else list(stride), [pad] * dims, [dil] * dims,
                False, [0] * dims, groups, [True, False, False])
        want = torch.ops.aten.convolution_backward(g.double(), xh.double(), wh.double(), *args)[0]
        with on_gpu():
            got = torch.ops.aten.convolution_backward(g.to("vk"), xh.to("vk"), wh.to("vk"), *args)[0]
        # summed in float32 and rounded once
        check(got, want.to(dtype), rtol=torch.finfo(dtype).eps, atol=2e-2 * max(1, m * k ** dims // 9) ** 0.5)


@pytest.mark.parametrize("env", [dict(TORCH_VK_DW_INPUT_GRAD="elem"),
                                 dict(TORCH_VK_DW_INPUT_GRAD="block", TORCH_VK_GRP_INPUT_GRAD="32")], ids=str)
def test_strided_input_grad_switched(env):
    # the two tests above with dwconv.slang's MODE 3 (an invocation per
    # element, M96), and with MODE 4 for depthwise and grouped convolutions
    # of up to 32 input channels a group, whatever the GPU (M191), in a
    # subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv_depthwise_strided_input_grad or test_conv_grouped_strided_input_grad"],
                         env=dict(os.environ, **env), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


def test_conv_depthwise_grouped_products():
    # TORCH_VK_DWCONV=0: depthwise convolutions as grouped products (the
    # other route, for comparison), in a subprocess
    script = ("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(__file__) +
              "import test_nn as t\n"
              "for case in [(1, 3, 5, 1, 2, 1, 2, 30), (2, 2, (7, 5), 1, (3, 2), 1, 1, 15), (3, 1, 3, 1, 1, 1, 1, 7)]:\n"
              "    t.compare_with_cpu(*t.depthwise_case(*case))\n"
              "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, TORCH_VK_DWCONV="0"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert last_line(out.stdout) == "ok"


DW2D_CASES = [
    # batch, channels, height, width, kernel, stride, padding, bias, dtype
    (2, 5, 12, 13, 3, 1, 1, True, "float32"), (1, 3, 9, 7, 3, 1, 0, False, "float32"),
    (3, 4, 15, 14, 3, 2, 1, True, "float32"), (2, 3, 16, 17, 3, 2, 0, False, "float32"),
    (2, 3, 11, 10, 5, 1, 2, True, "float32"), (1, 2, 6, 5, 5, 2, 2, True, "float32"),
    (2, 3, 13, 12, 7, 1, 3, False, "float32"), (2, 3, 17, 16, 7, 2, 3, True, "float32"),
    (2, 4, 10, 9, 3, 1, 2, True, "float32"), (1, 2, 5, 1, 3, 1, 1, True, "float32"),
    (2, 4, 14, 11, 3, 1, 1, True, "float16"), (2, 4, 13, 15, 3, 2, 1, True, "bfloat16"),
    (1, 3, 12, 12, 5, 1, 2, False, "bfloat16"), (1, 3, 9, 10, 7, 2, 3, True, "float16"),
    # (many strips a plane: the kernel's quotients by Wo; 16-bit rows of odd
    # widths)
    (1, 2, 300, 27, 3, 1, 1, False, "float32"), (1, 1, 20000, 25, 3, 1, 1, True, "float32"),
    (2, 3, 21, 27, 5, 1, 2, True, "bfloat16"), (2, 3, 23, 25, 3, 2, 1, False, "float16"),
]


# (N, C, H, W, K, padding, dtype) for the input's gradient at stride 2
DW2DX_CASES = [
    (2, 3, 12, 13, 3, (1, 1), "float32"), (1, 2, 11, 10, 3, (0, 0), "float32"),
    (2, 3, 15, 14, 3, (1, 0), "float32"), (1, 3, 9, 17, 3, (2, 3), "float32"),
    (2, 3, 16, 16, 5, (2, 2), "float32"), (1, 2, 13, 11, 5, (1, 3), "float32"),
    (2, 3, 17, 16, 7, (3, 3), "float32"), (1, 2, 12, 15, 7, (0, 2), "float32"),
    (1, 2, 4, 3, 3, (3, 3), "float32"), (2, 2, 33, 29, 3, (1, 1), "float32"),
    (2, 3, 14, 11, 3, (1, 1), "float16"), (2, 3, 13, 15, 3, (1, 0), "bfloat16"),
    (1, 3, 12, 12, 5, (2, 1), "bfloat16"), (1, 3, 11, 10, 7, (3, 3), "float16"),
]


def dw2d_outputs():
    """For each of the DW2D_CASES' outputs on vk, the inputs' gradients of
    stride-1 cases (depthwise convolutions of the output's gradient by the
    flipped kernel, with negative padding where the padding passes K - 1)
    and a case with an infinite and a NaN weight: its dtype, shape and the
    SHA-256 of its bytes, a line each (for
    test_conv_depthwise2d_bit_identical)."""
    outs = []
    for n, c, h, w_, k, s, pad, bias, dt in DW2D_CASES:
        dtype = getattr(torch, dt)
        x = make((n, c, h, w_), torch.float32).to(dtype).to("vk")
        w = make((c, 1, k, k), torch.float32, 1).to(dtype).to("vk")
        b = make((c,), torch.float32, 2).to(dtype).to("vk") if bias else None
        outs.append(F.conv2d(x, w, b, s, pad, 1, c).cpu())
    for k, pad in [(3, 1), (3, 3), (5, 1), (7, 3)]:
        x = make((2, 4, 12, 11), torch.float32).to("vk").requires_grad_()
        w = make((4, 1, k, k), torch.float32, 1).to("vk")
        y = F.conv2d(x, w, None, 1, pad, 1, 4)
        g = make(y.shape, torch.float32, 2).to("vk")
        outs.append(torch.autograd.grad(y, x, g)[0].cpu())
    x = make((2, 4, 9, 8), torch.float32)
    w = make((4, 1, 3, 3), torch.float32, 1)
    w[1, 0, 0, 0] = float("inf")
    w[2, 0, 2, 1] = float("nan")
    outs.append(F.conv2d(x.to("vk"), w.to("vk"), None, 1, 1, 1, 4).cpu())
    # The input's gradient at stride 2 (dw2dx.slang, M237): odd and even
    # sizes, padding 0 to 3 (both parities, each axis), the three K, 16-bit,
    # many blocks a plane, and an infinite and a NaN weight.
    for n, c, h, w_, k, (ph, pw), dt in DW2DX_CASES:
        dtype = getattr(torch, dt)
        x = torch.empty((n, c, h, w_), dtype=dtype, device="vk")
        w = make((c, 1, k, k), torch.float32, 1)
        if dt == "float32" and k == 3 and (ph, pw) == (1, 1):
            w[0, 0, 1, 2] = float("inf")
            w[1, 0, 2, 0] = float("nan")
        ho, wo = (h + 2 * ph - k) // 2 + 1, (w_ + 2 * pw - k) // 2 + 1
        g = make((n, c, ho, wo), torch.float32, 2).to(dtype).to("vk")
        args = (None, [2, 2], [ph, pw], [1, 1], False, [0, 0], c, [True, False, False])
        outs.append(torch.ops.aten.convolution_backward(g, x, w.to(dtype).to("vk"), *args)[0].cpu())
    for t in outs:
        data = t.contiguous().view(torch.uint8).numpy().tobytes()
        print(t.dtype, tuple(t.shape), hashlib.sha256(data).hexdigest())


def test_conv_depthwise2d_bit_identical():
    # 2-D depthwise convolutions in strips (shaders/dw2d.slang, M235; on
    # Intel and AMD GPUs by default, M262) give dwconv.slang MODE 0's results bit for bit,
    # forward and the stride-1 input's gradient, whatever the dtype, sizes,
    # padding (negative included) or bias; dw2dx.slang (M237) gives MODE 4's
    # stride-2 input's gradient bit for bit; and both do run with
    # TORCH_VK_DW2D=1. Each route in a subprocess.
    script = ("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(__file__) +
              "import test_nn as t\n"
              "t.dw2d_outputs()\n"
              "print('ok')\n")
    got = []
    lines = len(DW2D_CASES) + 6 + len(DW2DX_CASES)
    for on in ("0", "1"):
        # MODE 4 for the input's gradient at stride 2 (the default on AMD and
        # Intel), so that dw2dx.slang is checked against it everywhere.
        out = subprocess.run([sys.executable, "-c", script],
                             env=dict(os.environ, TORCH_VK_DW2D=on, TORCH_VK_TRACE="1",
                                      TORCH_VK_DW_INPUT_GRAD="block"),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        assert last_line(out.stdout) == "ok"
        for kernel in ("dw2d_", "dw2dx_"):
            launches = out.stderr.count("[torch_vulkan] " + kernel)
            assert (launches > 0) == (on == "1"), (kernel, out.stderr[-2000:])
        got.append(out.stdout.splitlines()[-lines - 1:-1])
    for other in got[1:]:
        for i, (a, b) in enumerate(zip(got[0], other, strict=True)):
            assert a == b, (i, a, b)


def dw2d_weight_grads():
    """Checks the weight's gradient of each of DW2D_CASES on vk against
    float64 (for test_conv_depthwise2d_weight_grad): within one rounding to
    the dtype plus n eps32 sum |g x| per tap, n the longest chain of float32
    additions dw2dw.slang makes (a lane's strips' taps, then 64 lanes, then
    the pieces), less than N Ho Wo / 16 + 64 + 1024."""
    for n, c, h, w_, k, s, pad, _, dt in DW2D_CASES:
        dtype = getattr(torch, dt)
        x = make((n, c, h, w_), torch.float32).to(dtype)
        w = make((c, 1, k, k), torch.float32, 1).to(dtype)
        y = F.conv2d(x.double(), w.double(), None, s, pad, 1, c)
        g = make(y.shape, torch.float32, 2).to(dtype)
        args = (None, [s, s], [pad, pad], [1, 1], False, [0, 0], c, [False, True, False])
        want = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), *args)[1]
        mag = torch.ops.aten.convolution_backward(g.double().abs(), x.double().abs(), w.double(), *args)[1]
        got = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), *args)[1].cpu().double()
        chain = y.shape[0] * y.shape[2] * y.shape[3] / 16 + 64 + 1024
        bound = chain * 2.0 ** -24 * mag + torch.finfo(dtype).eps / 2 * want.abs()
        err = (got - want).abs()
        assert bool((err <= bound * 1.01 + 1e-30).all()), (n, c, h, w_, k, s, pad, dt, float((err - bound).max()))


def test_conv_depthwise2d_weight_grad():
    # the weight's gradient of 2-D depthwise convolutions by
    # shaders/dw2dw.slang (M236; on Intel and AMD GPUs by default), every tap summed
    # in one pass over x and g, in float32, against float64; in a
    # subprocess with TORCH_VK_DW2D=1 (and checked to have run there)
    script = ("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(__file__) +
              "import test_nn as t\n"
              "t.dw2d_weight_grads()\n"
              "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, TORCH_VK_DW2D="1", TORCH_VK_TRACE="1"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert last_line(out.stdout) == "ok"
    assert "[torch_vulkan] dw2dw_" in out.stderr


def dw2d_backward16():
    """For 16-bit cases of DW2D_CASES and DW2DX_CASES, all three gradients on
    vk against the float32 route's on the widened tensors, rounded once:
    equal (for test_conv_depthwise2d_backward_16bit). Each 16-bit backward
    between "=== backward" and "=== end" lines on stderr, for the trace."""
    cases = [(n, c, h, w_, k, s, (pad, pad), dt) for n, c, h, w_, k, s, pad, _, dt in DW2D_CASES]
    cases += [(n, c, h, w_, k, 2, pad, dt) for n, c, h, w_, k, pad, dt in DW2DX_CASES]
    for n, c, h, w_, k, s, pad, dt in cases:
        for dtype in (torch.float16, torch.bfloat16):
            x = make((n, c, h, w_), torch.float32).to(dtype).to("vk")
            w = make((c, 1, k, k), torch.float32, 1).to(dtype).to("vk")
            ho, wo = (h + 2 * pad[0] - k) // s + 1, (w_ + 2 * pad[1] - k) // s + 1
            g = make((n, c, ho, wo), torch.float32, 2).to(dtype).to("vk")
            args = ([c], [s, s], list(pad), [1, 1], False, [0, 0], c, [True, True, True])
            want = torch.ops.aten.convolution_backward(g.float(), x.float(), w.float(), *args)
            tv.synchronize()
            print("backward", c, flush=True)
            sys.stderr.write("=== backward\n")
            sys.stderr.flush()
            got = torch.ops.aten.convolution_backward(g, x, w, *args)
            tv.synchronize()
            sys.stderr.write("=== end\n")
            sys.stderr.flush()
            for a, b in zip(got, want, strict=True):
                assert a.dtype == dtype
                same = torch.equal(a.cpu().view(torch.int16), b.to(dtype).cpu().view(torch.int16))
                assert same, (n, c, h, w_, k, s, pad, dtype)


def test_conv_depthwise2d_backward_16bit():
    # convolution_backward of 2-D depthwise convolutions in float16 and
    # bfloat16 that the dw2d kernels take runs them in 16-bit storage (M238),
    # not the float32 kernels on widened tensors: with the same bits as
    # those and a rounding cast, on the kernels' 16-bit variants; in a
    # subprocess with TORCH_VK_DW2D=1 and MODE 4 the strided input gradient's
    # route
    script = ("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(__file__) +
              "import test_nn as t\n"
              "t.dw2d_backward16()\n"
              "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", script],
                         env=dict(os.environ, TORCH_VK_DW2D="1", TORCH_VK_TRACE="1", TORCH_VK_DW_INPUT_GRAD="block"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert last_line(out.stdout) == "ok"
    runs = [r.split("=== end")[0] for r in out.stderr.split("=== backward")[1:]]
    channels = [int(line.split()[1]) for line in out.stdout.splitlines() if line.startswith("backward")]
    assert len(runs) == len(channels) > 0
    for r, c in zip(runs, channels, strict=True):
        # (the dw2d kernels' 16-bit variants, none of their float32 ones; a
        # single channel is also an ungrouped convolution, whose weight's
        # gradient cooperative matrices take where there are any: convcmw,
        # with float32 sums over its pieces and one rounding, reduce_f32 and
        # cast_f32_*, not a widened route; the input's stays with dw2d)
        kernels = [line.split()[1] for line in r.splitlines() if line.startswith("[torch_vulkan] dw2d")]
        assert len(kernels) >= (2 if c > 1 else 1) and not any("_f32_" in k for k in kernels), r


def test_subprocesses_reference_on_one_thread():
    # On Termux the scripts that tests run in a subprocess compute their CPU
    # references with one thread too (conftest.py): OpenBLAS there is not
    # thread-safe, and on four threads the CPU's grouped convolution in the
    # test above now and then put one sample's block in another's place (#165).
    if not SINGLE_THREADED_CPU:
        pytest.skip("the CPU's references run multithreaded here")
    out = subprocess.run([sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert last_line(out.stdout) == "1"

def test_conv_depthwise_layouts_and_nonfinite():
    # channels-last and strided inputs; an infinite or NaN weight does not
    # reach the outputs whose window meets it only in the padding, as in
    # oneDNN's depthwise convolution (the CPU's on x86)
    x = make((2, 4, 9, 8), torch.float32)
    w = make((4, 1, 3, 3), torch.float32, 1)
    backend = torch._C._select_conv_backend(x, w, None, (1, 1), (1, 1), (1, 1), False, (0, 0), 4, None)
    if backend != torch._C._ConvBackend.Mkldnn:
        pytest.skip(f"the CPU's convolution here is {backend}, not oneDNN's")
    w[1, 0, 0, 0] = float("inf")
    w[2, 0, 2, 1] = float("nan")
    for xi in (x.contiguous(memory_format=torch.channels_last), x[:, :, ::2], x.transpose(2, 3)):
        want = F.conv2d(xi, w, None, 1, 1, 1, 4)
        with on_gpu():
            got = F.conv2d(xi.to("vk"), w.to("vk"), None, 1, 1, 1, 4)
        check(got, want, **TOL, equal_nan=True)


def few_outputs_case(dims, cin, cout, k, stride, pad, dil, groups, n):
    """A convolution with few output channels per group and its inputs."""
    spatial = (19, 17, 9)[:dims]
    x = make((n, cin) + spatial, torch.float32)
    ks = k if isinstance(k, tuple) else (k,) * dims
    w = make((cout, cin // groups) + ks, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    return (lambda x, w, b: conv(x, w, b, stride, pad, dil, groups)), x, w, b


FEW_OUTPUTS_CASES = [
    # dims, in_ch, out_ch, kernel, stride, padding, dilation, groups, batch
    (2, 64, 3, 7, 1, 3, 1, 1, 2), (2, 9, 1, 3, 2, 1, 1, 1, 3), (2, 8, 4, (4, 3), (2, 1), (1, 2), (1, 2), 1, 1),
    (1, 6, 2, 5, 1, 4, 2, 2, 2), (3, 4, 3, 3, 2, 1, 1, 1, 1), (2, 12, 8, 3, 1, 0, 1, 4, 2),
]


@pytest.mark.parametrize("dims,cin,cout,k,stride,pad,dil,groups,n", FEW_OUTPUTS_CASES)
def test_conv_few_outputs(dims, cin, cout, k, stride, pad, dil, groups, n):
    # up to 4 output channels per group (16 on NVIDIA and AMD GPUs): summed
    # directly by shaders/dwconv.slang (one launch, no im2col columns: M75),
    # forward and backward. The stride-1 cases are too small for conv4s,
    # which takes stride-1 convolutions first where it runs (Intel, Arm,
    # lavapipe): with N * columns under 2048 (convolution.cpp).
    fn, x, w, b = few_outputs_case(dims, cin, cout, k, stride, pad, dil, groups, n)
    compare_with_cpu(fn, x, w, b)
    compare_with_cpu(lambda x, w: fn(x, w, None), x, w)
    with on_gpu():
        xv, wv, bv = x.to("vk"), w.to("vk"), b.to("vk")
        before = tv._native.dispatch_count()
        fn(xv, wv, bv)
        assert tv._native.dispatch_count() - before == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16,
                                   pytest.param(torch.float64, marks=pytest.mark.float64)], ids=str)
def test_conv_few_outputs_dtypes(dtype):
    x = make((2, 10, 17, 13), torch.float32)
    w = make((3, 10, 3, 3), torch.float32, 1)
    b = make((3,), torch.float32, 2)
    x, w, b = (t.to(dtype) for t in (x, w, b))
    want = F.conv2d(x.double(), w.double(), b.double(), 1, 1)
    with on_gpu():
        got = F.conv2d(x.to("vk"), w.to("vk"), b.to("vk"), 1, 1)
    if dtype == torch.float64:
        check(got, want, rtol=1e-12, atol=1e-12)
    else:
        # summed in float32 and rounded once: within one rounding of the exact result
        check(got, want.to(dtype), rtol=torch.finfo(dtype).eps, atol=1e-2)


def test_conv_few_outputs_by_columns():
    # TORCH_VK_CONV_FEW=0: few output channels by im2col columns and a
    # product (the route before M75, and still for more channels), in a
    # subprocess
    script = ("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(__file__) +
              "import test_nn as t\n"
              "for case in t.FEW_OUTPUTS_CASES:\n"
              "    t.compare_with_cpu(*t.few_outputs_case(*case))\n"
              "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, TORCH_VK_CONV_FEW="0"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "ok"


@pytest.mark.parametrize("dims,cin,cout,n,size,bias", [
    (2, 16, 12, 3, (9, 7), True), (2, 40, 8, 2, (6, 6), False), (1, 8, 12, 4, (33,), True),
    (3, 6, 10, 2, (3, 4, 5), False), (2, 5, 16, 1, (1, 1), True)])
def test_conv_pointwise(dims, cin, cout, n, size, bias):
    # 1 x 1, stride 1, no padding, one group, 8 to 16 output channels: one
    # batched product reading x in place (M93), forward and backward (the
    # input gradient is such a convolution where the input has 8 to 16
    # channels)
    x = make((n, cin) + size, torch.float32)
    w = make((cout, cin) + (1,) * dims, torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    if bias:
        compare_with_cpu(lambda x, w, b: conv(x, w, b), x, w, b)
    else:
        compare_with_cpu(lambda x, w: conv(x, w), x, w)
    # a non-contiguous input
    xt = make((n,) + size + (cin,), torch.float32).movedim(-1, 1)
    compare_with_cpu(lambda x, w: conv(x, w), xt, w)


BROADCAST_BMM_SCRIPT = """
import sys; sys.path.insert(0, %r)
import torch, torch.nn.functional as F
import test_nn as t
from _util import make
# 1 x 1 convolutions with more than 16 outputs (the weight as a broadcast
# batch, the positions in place), forward and backward
for (n, cin, cout, size, bias) in [(3, 16, 40, 17, True), (2, 24, 33, 9, False), (1, 48, 20, 16, True)]:
    x = make((n, cin, size, size), torch.float32)
    w = make((cout, cin, 1, 1), torch.float32, 1)
    b = make((cout,), torch.float32, 2)
    if bias:
        t.compare_with_cpu(lambda x, w, b: F.conv2d(x, w, b), x, w, b)
    else:
        t.compare_with_cpu(lambda x, w: F.conv2d(x, w), x, w)
# bmm of a broadcast matrix, and the same products side by side
a = make((7, 300), torch.float32)
bb = make((5, 300, 290), torch.float32, 1)
t.compare_with_cpu(lambda a, b: torch.bmm(a.expand(5, 7, 300), b), a, bb)
print("ok")
"""


@pytest.mark.parametrize("mode", ["1", "0"])
def test_broadcast_bmm_in_place(mode):
    # TORCH_VK_BCAST_BMM=1: a broadcast A's batch as one batched product
    # reading B and writing the result in place (M244), on every GPU; =0: the
    # batches side by side (before M244). A trace of the forward with 1 must
    # show no copies.
    env = dict(os.environ, TORCH_VK_BCAST_BMM=mode)
    out = subprocess.run([sys.executable, "-c", BROADCAST_BMM_SCRIPT % os.path.dirname(__file__)], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert last_line(out.stdout) == "ok"
    if mode == "1":
        script = ("import torch, torch.nn.functional as F, torch_vulkan as tv\n"
                  "x = torch.randn(2, 16, 20, 20).to('vk'); w = torch.randn(40, 16, 1, 1).to('vk')\n"
                  "tv.synchronize(); print('--', flush=True); import sys; print('--', file=sys.stderr, flush=True)\n"
                  "F.conv2d(x, w); tv.synchronize()\n")
        out = subprocess.run([sys.executable, "-c", script], env=dict(env, TORCH_VK_TRACE="1"),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        launches = [s for s in out.stderr.split("--\n", 1)[-1].splitlines() if s.startswith("[torch_vulkan] ")]
        assert launches and not any("im2col" in s or " move_" in s for s in launches), launches


CONV1X1_BMM_SCRIPT = """
import hashlib, sys, torch, torch.nn.functional as F, torch_vulkan as tv
sys.path.insert(0, %r)
from _util import make
# 1 x 1 convolutions' outputs and gradients, one hash per case
for n, c, co, hw, bias in [(3, 24, 40, 9, True), (2, 16, 12, 15, False), (1, 8, 32, 7, True), (4, 40, 64, 14, False)]:
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = make((n, c, hw, hw), torch.float32).to(dtype).to("vk").requires_grad_()
        w = make((co, c, 1, 1), torch.float32, 1).to(dtype).to("vk").requires_grad_()
        b = make((co,), torch.float32, 2).to(dtype).to("vk").requires_grad_() if bias else None
        y = F.conv2d(x, w, b)
        y.backward(make(tuple(y.shape), torch.float32, 3).to(dtype).to("vk"))
        h = hashlib.sha256()
        for t in (y, x.grad, w.grad) + ((b.grad,) if bias else ()):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        print(n, c, co, hw, dtype, h.hexdigest()[:16])
print("ok")
"""


def test_conv1x1_bmm_same_bits():
    # TORCH_VK_CONV1X1_BMM=1: 1 x 1 convolutions' forwards and input
    # gradients by bmm with the weight repeated per sample, reading x in
    # place (M265; by default on AMD's GPUs from 14 x 14); =0: the columns
    # route. The same sums in the same order: the same bits, in every dtype.
    # (TORCH_VK_BCAST_BMM=0 in both, so that Intel's broadcast product in
    # place does not take them first.) A trace of the forward with 1 must
    # show no copies of x or y: one move (the weight repeated), no im2col.
    runs = {}
    for mode in ("0", "1"):
        env = dict(os.environ, TORCH_VK_CONV1X1_BMM=mode, TORCH_VK_BCAST_BMM="0")
        out = subprocess.run([sys.executable, "-c", CONV1X1_BMM_SCRIPT % os.path.dirname(__file__)], env=env,
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        assert last_line(out.stdout) == "ok"
        runs[mode] = out.stdout
    assert runs["0"] == runs["1"], (runs["0"], runs["1"])
    script = ("import sys, torch, torch.nn.functional as F, torch_vulkan as tv\n"
              "x = torch.randn(2, 16, 20, 20).to('vk'); w = torch.randn(40, 16, 1, 1).to('vk')\n"
              "tv.synchronize(); print('--', file=sys.stderr, flush=True)\n"
              "F.conv2d(x, w); tv.synchronize()\n")
    out = subprocess.run([sys.executable, "-c", script],
                         env=dict(os.environ, TORCH_VK_CONV1X1_BMM="1", TORCH_VK_BCAST_BMM="0", TORCH_VK_TRACE="1"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    launches = [s for s in out.stderr.split("--\n", 1)[-1].splitlines() if s.startswith("[torch_vulkan] ")]
    moves = [s for s in launches if " move_" in s]
    assert launches and not any("im2col" in s for s in launches) and len(moves) <= 1, launches


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16,
                                   pytest.param(torch.float64, marks=pytest.mark.float64)], ids=str)
def test_conv_pointwise_dtypes(dtype):
    x, w, b = make((3, 24, 10, 9), dtype), make((16, 24, 1, 1), dtype, 1), make((16,), dtype, 2)
    want = F.conv2d(x.double(), w.double(), b.double())
    with on_gpu():
        got = F.conv2d(x.to("vk"), w.to("vk"), b.to("vk"))
    if dtype == torch.float64:
        check(got, want, rtol=1e-12, atol=1e-12)
    else:
        check(got, want.to(dtype), rtol=2 * torch.finfo(dtype).eps, atol=3e-2)


@pytest.mark.parametrize("dims,cin,cout,n,size", [
    (2, 16, 24, 3, (9, 7)), (2, 40, 3, 2, (6, 6)), (1, 8, 12, 4, (33,)), (3, 6, 10, 2, (3, 4, 5))])
def test_conv_pointwise_weight_grad(dims, cin, cout, n, size):
    # 1 x 1, stride 1, no padding, one group: the weight's gradient as a
    # batched product of g and x read in place, summed over the batch (M94)
    x = make((n, cin) + size, torch.float32)
    w = make((cout, cin) + (1,) * dims, torch.float32, 1)
    conv = [F.conv1d, F.conv2d, F.conv3d][dims - 1]
    compare_with_cpu(lambda x, w: conv(x, w), x, w)
    xt = make((n,) + size + (cin,), torch.float32).movedim(-1, 1)  # non-contiguous
    compare_with_cpu(lambda x, w: conv(x, w), xt, w)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n,cin,cout,size", [(3, 16, 24, (9, 7)), (8, 24, 16, (64, 64)), (2, 13, 10, (5, 11))])
def test_conv_pointwise_weight_grad_16bit(dtype, n, cin, cout, size):
    # where 16-bit products run on cooperative matrices: each sample's
    # product and the sum over the batch in float32, rounded once (M94)
    x, g = make((n, cin) + size, dtype), make((n, cout) + size, dtype, 2)
    w = make((cout, cin, 1, 1), dtype, 1)
    args = ([0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [False, True, False])
    want = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), *args)[1]
    with on_gpu():
        got = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), *args)[1]
    check(got, want.to(dtype), rtol=torch.finfo(dtype).eps, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n, c, co, hw, k, pad", [
    (4, 16, 24, (28, 28), 3, 1),   # 784 positions: the rows route where it is measured faster
    (2, 128, 64, (14, 13), 3, 1),  # 128 channels, 182 positions
    (3, 40, 8, (9, 7), 3, 0),      # few positions: columns
    (2, 5, 7, (20, 20), 5, 2),     # a 5 x 5 kernel
])
def test_conv_weight_grad_stride1_against_float64(dtype, n, c, co, hw, k, pad):
    # 2-D weight gradients at stride 1 by im2col columns or (M233) im2col
    # rows, whichever this GPU takes (and both, in the subprocess test
    # below), against float64: within 64 eps of the sum of |x| |g| that
    # each element of the gradient sums (the two routes sum in different
    # orders), rounded once for bfloat16
    torch.manual_seed(0)
    x = torch.randn(n, c, *hw).to(dtype)
    w = torch.randn(co, c, k, k).to(dtype)
    oh, ow = hw[0] + 2 * pad - k + 1, hw[1] + 2 * pad - k + 1
    g = torch.randn(n, co, oh, ow).to(dtype)
    args = ([0], [1, 1], [pad, pad], [1, 1], False, [0, 0], 1, [False, True, False])
    with on_gpu():
        got = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), *args)[1]
    x64, g64 = x.double(), g.double()
    want = torch.ops.aten.convolution_backward(g64, x64, w.double(), *args)[1]
    mag = torch.ops.aten.convolution_backward(g64.abs(), x64.abs(), w.double(), *args)[1]
    bound = 64 * torch.finfo(torch.float32).eps * mag
    if dtype == torch.bfloat16:
        bound = bound + want.abs() * 2 ** -8
    err = (got.cpu().double() - want).abs()
    assert (err <= bound + 1e-30).all(), float((err / bound.clamp_min(1e-300)).max())


@pytest.mark.parametrize("rows", ["0", "1"])
def test_conv_weight_grad_stride1_routes_switched(rows):
    # the test above with the rows route forced off and on
    # (TORCH_VK_GW_ROWS_S1), in a subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv_weight_grad_stride1_against_float64"],
                         env=dict(os.environ, TORCH_VK_GW_ROWS_S1=rows), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.float64
def test_conv_pointwise_weight_grad_float64():
    x, w = make((3, 12, 8, 5), torch.float64), make((20, 12, 1, 1), torch.float64, 1)
    g = make((3, 20, 8, 5), torch.float64, 2)
    want = torch.ops.aten.convolution_backward(g, x, w, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1,
                                               [False, True, False])[1]
    with on_gpu():
        got = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), [0], [1, 1], [0, 0], [1, 1],
                                                  False, [0, 0], 1, [False, True, False])[1]
    check(got, want, rtol=1e-12, atol=1e-12)


def _conv_coop(dtype):
    # whether 16-bit convolutions of dtype run as convcm.slang and
    # convcmw.slang: the dtype's cooperative matrices (16 float16, 32
    # bfloat16); with less than 38 KiB of shared memory (no 2048), on the
    # medium tile instead of the large one (M241)
    return bool(tv._native.capabilities() & (16 if dtype == torch.float16 else 32))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("groups, n, bias", [(1, 3, True), (1, 2, False), (4, 1, True), (4, 3, True), (8, 2, False)])
def test_conv_16bit_cooperative_matrices(dtype, groups, n, bias):
    # Where 16-bit products run on cooperative matrices (#134), a 16-bit
    # convolution's columns stay 16-bit and the product accumulates in
    # float32 (the bias in the sum): fewer launches than widening to
    # float32, and within half an ulp of the format at the sum's magnitude.
    if not tv._native.capabilities() & (16 if dtype == torch.float16 else 32):
        pytest.skip("no cooperative matrices of this dtype")
    g = torch.Generator().manual_seed(3)
    x = torch.randn(n, 16, 21, 19, generator=g).to(dtype)
    w = (torch.randn(32, 16 // groups, 3, 3, generator=g) / 12).to(dtype)
    b = torch.randn(32, generator=g).to(dtype) if bias else None
    xv, wv, bv = x.to("vk"), w.to("vk"), None if b is None else b.to("vk")
    counts = []
    for f in (lambda: F.conv2d(xv, wv, bv, 1, 1, 1, groups),
              lambda: F.conv2d(xv.float(), wv.float(), None if bv is None else bv.float(), 1, 1, 1, groups).to(dtype)):
        f()
        tv.synchronize()
        before = tv._native.dispatch_count()
        f()
        tv.synchronize()
        counts.append(tv._native.dispatch_count() - before)
    assert counts[0] < counts[1], counts
    result = F.conv2d(xv, wv, bv, 1, 1, 1, groups)
    db = None if b is None else b.double()
    want = F.conv2d(x.double(), w.double(), db, 1, 1, 1, groups)
    mag = F.conv2d(x.double().abs(), w.double().abs(), None if db is None else db.abs(), 1, 1, 1, groups)
    err = ((result.cpu().double() - want).abs() / (mag * torch.finfo(dtype).eps)).max()
    assert err <= 0.5, float(err)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n, c, co, hw, k, stride, pad, dil, bias, layout", [
    (2, 16, 32, (21, 19), (3, 3), 1, 1, 1, True, "contiguous"),
    (3, 64, 64, (14, 14), (3, 3), 1, 1, 1, False, "contiguous"),
    (1, 8, 40, (9, 30), (3, 3), 1, 1, 1, True, "contiguous"),       # Co not a multiple of 16
    (4, 32, 48, (17, 15), (3, 3), 2, 1, 1, True, "contiguous"),     # stride 2, odd sizes
    (2, 24, 16, (12, 12), (2, 2), 2, 0, 1, False, "contiguous"),    # 2 x 2 taps, stride 2, no padding
    (2, 16, 24, (11, 13), (5, 3), 1, (2, 1), 1, True, "contiguous"),
    (2, 16, 16, (15, 15), (3, 3), 1, 2, 2, True, "contiguous"),     # dilation 2
    (2, 32, 64, (16, 16), (3, 3), 1, 1, 1, True, "channels_last"),  # read in place
    (2, 16, 32, (10, 9), (3, 3), 1, 1, 1, False, "offset"),         # channels last at an odd offset
    (300, 8, 16, (6, 6), (3, 3), 1, 0, 1, True, "contiguous"),      # many tiles of positions
    (4, 16, 136, (20, 20), (3, 3), 1, 1, 1, True, "contiguous"),    # tiles of 128 output channels
    (8, 32, 256, (16, 24), (3, 3), 1, 1, 1, False, "channels_last"),
    # C not a multiple of 8: each value of a piece under its own tap
    (4, 3, 64, (40, 36), (7, 7), 2, 3, 1, True, "contiguous"),      # an image's channels (ResNet's stem)
    (2, 5, 24, (13, 17), (3, 3), 1, 1, 1, False, "contiguous"),
    (2, 12, 16, (11, 18), (3, 3), 2, 1, 2, True, "channels_last"),
    # too few output tiles to fill the GPU: k split into pieces, which
    # splitk.slang adds up, with the bias, and rounds (M112)
    (2, 512, 512, (7, 7), (3, 3), 1, 1, 1, False, "contiguous"),   # ResNet's last stage
    (1, 256, 72, (7, 9), (3, 3), 1, 1, 1, True, "channels_last"),
])
def test_conv_implicit_16bit(dtype, n, c, co, hw, k, stride, pad, dil, bias, layout):
    # Where 16-bit products run on cooperative matrices, 2-D convolutions
    # with C a multiple of 8 read their windows in place (convcm.slang, M110):
    # no im2col columns, the output written as [N, Co, OH, OW]; float32 sums
    # rounded once, within half an ulp of the format at the sum's magnitude.
    if not _conv_coop(dtype):
        pytest.skip("no cooperative-matrix convolutions of this dtype")
    g = torch.Generator().manual_seed(11)
    x = torch.randn(n, c, *hw, generator=g).to(dtype)
    w = (torch.randn(co, c, *k, generator=g) / (c * k[0] * k[1]) ** 0.5).to(dtype)
    b = torch.randn(co, generator=g).to(dtype) if bias else None
    xv, wv, bv = x.to("vk"), w.to("vk"), None if b is None else b.to("vk")
    if layout == "channels_last":
        xv = xv.to(memory_format=torch.channels_last)
    elif layout == "offset":
        # (channels last at an element offset: not 16-byte aligned, so another path)
        xl = torch.cat([torch.zeros(1, dtype=dtype), x.permute(0, 2, 3, 1).flatten()]).to("vk")[1:]
        xv = xl.view(n, hw[0], hw[1], c).permute(0, 3, 1, 2)
    f = lambda: F.conv2d(xv, wv, bv, stride, pad, dil)
    f()
    tv.synchronize()
    result, count = launches(f)
    # (the product and the weight with its taps outer, its rows padded in
    # two launches where C is not a multiple of 8; the input read in place,
    # channels first or last, but copied channels last for outputs narrower
    # than 16, and copied where it is at an odd offset, or channels last with
    # C not a multiple of 8)
    ow = result.shape[-1]
    copy = (layout == "offset" or (layout == "channels_last" and c % 8 != 0)
            or (layout == "contiguous" and c % 8 == 0 and ow < 16))
    split = c >= 256  # (the pieces' sum: one more launch)
    assert count <= 1 + (2 if c % 8 else 1) + copy + split, count
    if layout != "contiguous":  # (channels last in, channels last out, as on the CPU)
        assert result.is_contiguous(memory_format=torch.channels_last)
    db = None if b is None else b.double()
    want = F.conv2d(x.double(), w.double(), db, stride, pad, dil)
    mag = F.conv2d(x.double().abs(), w.double().abs(), None if db is None else db.abs(), stride, pad, dil)
    assert result.shape == want.shape and result.dtype == dtype
    err = ((result.cpu().double() - want).abs() / (mag * torch.finfo(dtype).eps).clamp_min(1e-300)).max()
    assert err <= 0.5, float(err)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n, c, co, groups, hw, stride, bias, layout", [
    (2, 256, 256, 32, (14, 14), 1, False, "contiguous"),   # ResNeXt's groups of 8
    (2, 512, 512, 32, (7, 7), 1, True, "channels_last"),   # groups of 16
    (2, 128, 128, 32, (15, 13), 1, True, "contiguous"),    # groups of 4: conv_few_outputs
    (2, 256, 256, 8, (16, 16), 2, False, "channels_last"),  # groups of 32, stride 2
    (3, 96, 48, 3, (12, 18), 1, True, "contiguous"),       # 16 outputs from 32 inputs a group
    (2, 64, 256, 2, (20, 20), 1, False, "contiguous"),     # 128 outputs a group: the tiles' own choice
    (2, 24, 24, 4, (9, 11), 1, True, "channels_last"),     # groups of 6: conv_few_outputs
])
def test_conv_implicit_grouped_16bit(dtype, n, c, co, groups, hw, stride, bias, layout):
    # Grouped 3 x 3 convolutions on cooperative matrices (M113): each group's
    # product in its own workgroups, reading its channels of x in place.
    if not _conv_coop(dtype):
        pytest.skip("no cooperative-matrix convolutions of this dtype")
    g = torch.Generator().manual_seed(13)
    x = torch.randn(n, c, *hw, generator=g).to(dtype)
    w = (torch.randn(co, c // groups, 3, 3, generator=g) / (c // groups * 9) ** 0.5).to(dtype)
    b = torch.randn(co, generator=g).to(dtype) if bias else None
    xv, wv, bv = x.to("vk"), w.to("vk"), None if b is None else b.to("vk")
    if layout == "channels_last":
        xv = xv.to(memory_format=torch.channels_last)
    f = lambda: F.conv2d(xv, wv, bv, stride, 1, 1, groups)
    f()
    tv.synchronize()
    result, count = launches(f)
    # (as test_conv_implicit_16bit's: one product, the weight's copy and the
    # input's where it is not read in place; groups of other than a multiple
    # of 8 channels take conv_few_outputs)
    cg, ow = c // groups, result.shape[-1]
    if cg % 8 == 0:
        assert count <= 2 + (layout == "contiguous" and ow < 16), count
    if layout != "contiguous":
        assert result.is_contiguous(memory_format=torch.channels_last)
    db = None if b is None else b.double()
    want = F.conv2d(x.double(), w.double(), db, stride, 1, 1, groups)
    mag = F.conv2d(x.double().abs(), w.double().abs(), None if db is None else db.abs(), stride, 1, 1, groups)
    assert result.shape == want.shape and result.dtype == dtype
    err = ((result.cpu().double() - want).abs() / (mag * torch.finfo(dtype).eps).clamp_min(1e-300)).max()
    assert err <= 0.5, float(err)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n, c, co, hw, k, stride, pad, dil, layout", [
    (2, 16, 32, (16, 16), (3, 3), 1, 1, 1, "contiguous"),
    (3, 64, 64, (8, 8), (3, 3), 1, 1, 1, "contiguous"),
    (2, 8, 136, (8, 12), (3, 3), 1, 1, 1, "contiguous"),       # Co past one large tile, not a multiple of 16
    (4, 32, 48, (16, 15), (3, 3), 2, 1, 1, "contiguous"),      # stride 2: the rows (8 x 8 outputs)
    (2, 24, 16, (16, 17), (2, 2), 1, 0, 1, "contiguous"),      # 2 x 2 taps: 15 x 16 outputs
    (2, 16, 24, (12, 10), (5, 3), 1, (2, 1), 1, "contiguous"),
    (2, 16, 16, (12, 12), (3, 3), 1, 2, 2, "contiguous"),      # dilation 2
    (2, 32, 64, (16, 16), (3, 3), 1, 1, 1, "channels_last"),
    (64, 8, 16, (8, 8), (3, 3), 1, 1, 1, "contiguous"),        # a long sum: several pieces
    # OH OW not a multiple of 8 (64 or more): g read one value at a time,
    # pieces of 8 positions crossing from one sample's row into the next (M112)
    (2, 64, 64, (11, 9), (3, 3), 1, 1, 1, "contiguous"),
    (5, 16, 32, (13, 5), (3, 3), 1, 1, 1, "contiguous"),
    (3, 32, 136, (14, 14), (3, 3), 1, 1, 1, "channels_last"),
    (64, 8, 16, (9, 9), (3, 3), 1, 1, 1, "contiguous"),        # several pieces, each ending mid-row
    (2, 16, 20, (11, 9), (3, 3), 1, 1, 1, "contiguous"),       # Co not a multiple of 8
    # fewer than 64 positions, Co a multiple of 8: g copied channels last, 8
    # channels at a position in one load (M113)
    (2, 64, 64, (7, 7), (3, 3), 1, 1, 1, "contiguous"),
    (2, 512, 512, (7, 7), (3, 3), 1, 1, 1, "contiguous"),      # ResNet's last stage
    (40, 16, 24, (5, 7), (3, 3), 1, 1, 1, "channels_last"),    # several pieces
    # g channels last too (a channels-last model's backward): read in place
    # under TORCH_VK_CONVCMW=glast (test_conv_weight_grad_g_last)
    (2, 64, 64, (16, 16), (3, 3), 1, 1, 1, "all_last"),
    (3, 32, 136, (14, 14), (3, 3), 1, 1, 1, "all_last"),
    # C not a multiple of 8: x read channels first, each value under its own
    # tap, at any stride (M112)
    (2, 3, 64, (40, 36), (7, 7), 2, 3, 1, "contiguous"),       # an image's channels (ResNet's stem)
    (2, 5, 16, (13, 17), (3, 3), 1, 1, 1, "contiguous"),
    (3, 12, 24, (20, 20), (3, 3), 2, 1, 2, "channels_last"),
])
def test_conv_implicit_weight_grad_16bit(dtype, n, c, co, hw, k, stride, pad, dil, layout):
    # Where 16-bit products run on cooperative matrices, 2-D weight gradients
    # with stride 1 and C a multiple of 8 read g and the input's windows in
    # place (convcmw.slang, M110), summed in float32 in pieces and rounded once:
    # within half an ulp of the format at the sum's magnitude.
    if not _conv_coop(dtype):
        pytest.skip("no cooperative-matrix convolutions of this dtype")
    gen = torch.Generator().manual_seed(12)
    x = torch.randn(n, c, *hw, generator=gen).to(dtype)
    w = torch.randn(co, c, *k, generator=gen).to(dtype)
    pad2 = pad if isinstance(pad, tuple) else (pad, pad)
    y = F.conv2d(x.double(), w.double(), None, stride, pad2, dil)
    gy = torch.randn(y.shape, generator=gen).to(dtype)
    args = (None, [stride] * 2, list(pad2), [dil] * 2, False, [0, 0], 1, [False, True, False])
    want = torch.ops.aten.convolution_backward(gy.double(), x.double(), w.double(), *args)[1]
    mag = torch.ops.aten.convolution_backward(gy.double().abs(), x.double().abs(), w.double(), *args)[1]
    xv, gv = x.to("vk"), gy.to("vk")
    if layout in ("channels_last", "all_last"):
        xv = xv.to(memory_format=torch.channels_last)
    if layout == "all_last":
        gv = gv.to(memory_format=torch.channels_last)
    got = torch.ops.aten.convolution_backward(gv, xv, w.to("vk"), *args)[1]
    assert got.shape == want.shape and got.dtype == dtype
    err = ((got.cpu().double() - want).abs() / (mag * torch.finfo(dtype).eps).clamp_min(1e-300)).max()
    assert err <= 0.5, float(err)


def test_conv_weight_grad_g_last():
    # TORCH_VK_CONVCMW=glast (off by default until measured on the L40S,
    # M113): the weight gradient reads a channels-last g in place; the
    # all_last cases above with the switch on, in a subprocess
    if not (_conv_coop(torch.float16) or _conv_coop(torch.bfloat16)):
        pytest.skip("no cooperative-matrix convolutions")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv_implicit_weight_grad_16bit and all_last"],
                         env=dict(os.environ, TORCH_VK_CONVCMW="glast"), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("n, c, co, groups, hw, stride, layout", [
    (2, 512, 512, 32, (14, 14), 1, "contiguous"),     # ResNeXt's groups of 16
    (2, 1024, 1024, 32, (16, 16), 2, "channels_last"),  # groups of 32, stride 2
    (3, 256, 128, 8, (11, 9), 1, "contiguous"),       # 16 outputs from 32 inputs a group; OH OW not a multiple of 8
    (2, 96, 96, 8, (20, 20), 2, "contiguous"),        # groups of 12: each value its own tap
    (2, 64, 64, 8, (14, 14), 1, "contiguous"),        # groups of 8 (before conv_grouped_weight_grad)
    (2, 1024, 1024, 32, (14, 14), 2, "contiguous"),   # 7 x 7 outputs: g channels last
    (2, 128, 256, 2, (16, 16), 1, "channels_last"),   # 128 outputs a group: the large tile
    (16, 256, 256, 16, (8, 8), 1, "contiguous"),      # a long sum: several pieces a group
])
def test_conv_implicit_grouped_weight_grad_16bit(dtype, n, c, co, groups, hw, stride, layout):
    # Grouped 3 x 3 weight gradients on cooperative matrices (M113), for
    # groups of more than 8 channels (fewer: conv_grouped_weight_grad, M92):
    # each group's g against its channels of x, in place.
    if not _conv_coop(dtype):
        pytest.skip("no cooperative-matrix convolutions of this dtype")
    gen = torch.Generator().manual_seed(14)
    x = torch.randn(n, c, *hw, generator=gen).to(dtype)
    w = torch.randn(co, c // groups, 3, 3, generator=gen).to(dtype)
    y = F.conv2d(x.double(), w.double(), None, stride, 1, 1, groups)
    gy = torch.randn(y.shape, generator=gen).to(dtype)
    args = (None, [stride] * 2, [1, 1], [1, 1], False, [0, 0], groups, [False, True, False])
    want = torch.ops.aten.convolution_backward(gy.double(), x.double(), w.double(), *args)[1]
    mag = torch.ops.aten.convolution_backward(gy.double().abs(), x.double().abs(), w.double(), *args)[1]
    xv = x.to("vk")
    if layout == "channels_last":
        xv = xv.to(memory_format=torch.channels_last)
    f = lambda: torch.ops.aten.convolution_backward(gy.to("vk"), xv, w.to("vk"), *args)[1]
    f()
    tv.synchronize()
    got, count = launches(f)
    # (the product, the pieces' sum and the copy into the weight's layout,
    # with x's channels-last copy and g's copies to the device: no rows)
    assert count <= 8, count
    assert got.shape == want.shape and got.dtype == dtype
    err = ((got.cpu().double() - want).abs() / (mag * torch.finfo(dtype).eps).clamp_min(1e-300)).max()
    assert err <= 0.5, float(err)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("groups, n, stride, transposed, hw", [
    (1, 2, 1, False, (13, 11)), (1, 3, 2, False, (13, 11)), (4, 2, 1, False, (13, 11)), (16, 2, 1, False, (13, 11)),
    (1, 2, 2, True, (13, 11)), (2, 2, 1, True, (13, 11)),
    # output positions a multiple of 8: the weight's gradient from the rows,
    # summed over the batch in float32 (coop_bmm_sum, M97)
    (1, 3, 1, False, (16, 16)), (1, 2, 2, False, (16, 24))])
def test_conv_backward_16bit_cooperative_matrices(dtype, groups, n, stride, transposed, hw):
    # Where 16-bit products run on cooperative matrices (#161), a 16-bit
    # convolution's gradients are computed in 16-bit storage too, each
    # product accumulated in float32 and rounded once: within half an ulp of
    # the format at the sum's magnitude, against float64.
    if not tv._native.capabilities() & (16 if dtype == torch.float16 else 32):
        pytest.skip("no cooperative matrices of this dtype")
    g = torch.Generator().manual_seed(4)
    conv = F.conv_transpose2d if transposed else F.conv2d
    x = torch.randn((n, 16) + hw, generator=g).to(dtype)
    wshape = (16, 32 // groups, 3, 3) if transposed else (32, 16 // groups, 3, 3)
    w = (torch.randn(wshape, generator=g) / 12).to(dtype)
    b = torch.randn(32, generator=g).to(dtype)
    grads = []
    for dt, dev in ((dtype, "vk"), (torch.float64, "cpu"), ("abs", "cpu")):
        xs, ws, bs = (t.double().abs() if dt == "abs" else t.to(dt) for t in (x, w, b))
        xs, ws, bs = (t.to(dev).requires_grad_() for t in (xs, ws, bs))
        y = conv(xs, ws, bs, stride, 1, groups=groups) if not transposed else conv(xs, ws, bs, stride, 1, groups=groups)
        gy = torch.randn(y.shape, generator=torch.Generator().manual_seed(5)).to(dtype).to(y.dtype)
        if dt == "abs":
            gy = gy.abs()
        y.backward(gy.to(dev))
        grads.append([t.grad.cpu() for t in (xs, ws, bs)])
    for got, want, mag in zip(*grads):
        assert got.dtype == dtype
        err = ((got.double() - want).abs() / (mag * torch.finfo(dtype).eps).clamp_min(1e-300)).max()
        assert err <= 0.5, float(err)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,cin,cout,groups,stride,pad,dil", [
    (5, 32, 32, 8, 1, 1, 1), (7, 32, 32, 8, 2, 1, 1), (3, 64, 64, 8, 1, 2, 2), (6, 16, 32, 16, 1, 1, 1),
    (4, 24, 24, 24, 2, 1, 1), (1, 32, 32, 8, 1, 0, 1), (5, 64, 64, 4, 1, 1, 1), (3, 64, 64, 2, 2, 1, 1),
    (4, 48, 36, 3, 1, 2, 2), (2, 40, 80, 4, 1, 1, 1), (40, 64, 64, 4, 1, 1, 1), (9, 64, 64, 8, 1, 1, 1),
    (4, 128, 128, 16, 2, 1, 1)])
def test_conv_grouped_weight_grad(dtype, n, cin, cout, groups, stride, pad, dil):
    # grouped and depthwise 2-D weight gradients summed directly in pieces of
    # the batch (dwconv.slang MODE 2, M92): 4 and 8 channels per group, a
    # channel multiplier of 2, stride, padding and dilation, one sample and
    # batches split unevenly; and by gwgrp.slang (M194): 10 to 32 channels a
    # group, input and output counts differing, many pieces of the positions;
    # and by gwgrp8.slang (M204): 8 channels a group, with stride, padding,
    # dilation, and pieces ending in part of a chunk; against the CPU in
    # float64
    x = make((n, cin, 15, 13), torch.float32, 1)
    w = make((cout, cin // groups, 3, 3), torch.float32, 2)
    xr, wr = x.to(dtype).double(), w.to(dtype).double()
    y = F.conv2d(xr, wr, None, stride, pad, dil, groups)
    gy = make(tuple(y.shape), torch.float32, 3).to(dtype)
    want = torch.ops.aten.convolution_backward(gy.double(), xr, wr, None, [stride] * 2, [pad] * 2, [dil] * 2, False,
                                               [0, 0], groups, [False, True, False])[1]
    with on_gpu():
        got = torch.ops.aten.convolution_backward(gy.to("vk"), x.to(dtype).to("vk"), w.to(dtype).to("vk"), None,
                                                  [stride] * 2, [pad] * 2, [dil] * 2, False, [0, 0], groups,
                                                  [False, True, False])[1]
    scale = want.abs().max().item()
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(got.cpu().double() / scale, want / scale, atol=tol, rtol=0)

def test_conv_grouped_weight_grad_gwgrp_switched_on():
    # the test above with gwgrp.slang and gwgrp8.slang wherever they run
    # (TORCH_VK_GWG=1 and TORCH_VK_GWG_SMALL=1; by default AMD and Intel only,
    # M194 and M204), in a subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv_grouped_weight_grad and not switched"],
                         env=dict(os.environ, TORCH_VK_GWG="1", TORCH_VK_GWG_SMALL="1"), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.float64
def test_conv_float64():
    x, w = make((2, 3, 10, 10), torch.float64), make((4, 3, 3, 3), torch.float64, 1)
    compare_with_cpu(lambda x, w: F.conv2d(x, w, padding=1), x, w, tol=dict(rtol=1e-10, atol=1e-10))



@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16] + ([torch.float64] if HAS_FLOAT64 else []))
@pytest.mark.parametrize("case", ["same", "strided", "channels_last", "one_sample", "sliced", "taps_in_chunks", "odd"])
def test_conv_rows_kernel(dtype, case):
    # 2-D convolutions' rows by shaders/im2col.slang (M90): padding read as
    # zeros (symmetric, and asymmetric 'same' for an even kernel), stride and
    # dilation, strided inputs (channels-last; a slice with an offset), one
    # sample (the per-sample rows) and a batch (positions), each element size;
    # and (M272) a 7 x 7 kernel over 5000 positions, its 49 taps in 13 chunks
    # of 4 (the last of 1) a thread; and odd sizes throughout (3 x 7 x 9 x 7
    # positions and 37 outputs: partial workgroups and tiles)
    n = 1 if case == "one_sample" else 2 if case == "taps_in_chunks" else 3
    x = make((n, 4, 50, 50) if case == "taps_in_chunks" else (n, 7, 9, 7) if case == "odd" else (n, 5, 13, 11),
             torch.float32, 1)
    co = 37 if case == "odd" else 24
    w = make((co, 5, 4, 3) if case == "same" else (co, 4, 7, 7) if case == "taps_in_chunks" else
             (co, 7, 3, 3) if case == "odd" else (co, 5, 3, 3), torch.float32, 2)
    b = make((co,), torch.float32, 3)  # (past the few-outputs route)
    kw = dict(same=dict(padding="same", dilation=(2, 1)), strided=dict(stride=(2, 3), padding=(2, 1), dilation=2),
              channels_last=dict(padding=1), one_sample=dict(padding=(1, 2), stride=2),
              sliced=dict(padding=(0, 1)), taps_in_chunks=dict(stride=2, padding=3), odd=dict(padding=1))[case]
    xr, wr, br = (t.to(dtype).double() for t in (x, w, b))
    xv = x.to(dtype).to("vk")
    if case == "channels_last":
        xv = xv.to(memory_format=torch.channels_last)
    if case == "sliced":
        xr, xv = xr[:, :, 1:-1, 2:], xv[:, :, 1:-1, 2:]
    ref = F.conv2d(xr, wr, br, **kw)
    with on_gpu():
        got = F.conv2d(xv, w.to(dtype).to("vk"), b.to(dtype).to("vk"), **kw)
    tol = dict(atol=1e-4, rtol=1e-4) if dtype in (torch.float32, torch.float64) else dict(atol=0.1, rtol=0.02)
    torch.testing.assert_close(got.cpu().double(), ref, **tol)

def test_norm_layers():
    x = make((4, 6, 5, 3), torch.float32)
    w, b = make((6,), torch.float32, 1), make((6,), torch.float32, 2)
    compare_with_cpu(lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), x, w, b)
    compare_with_cpu(lambda x, w, b: F.group_norm(x, 3, w, b), x, w, b)
    lw, lb = make((5, 3), torch.float32, 3), make((5, 3), torch.float32, 4)
    compare_with_cpu(lambda x, w, b: F.layer_norm(x, (5, 3), w, b), x, lw, lb)
    rm, rv = torch.zeros(6), torch.ones(6)
    with on_gpu():
        vrm, vrv = rm.to("vk"), rv.to("vk")
        F.batch_norm(x.to("vk"), vrm, vrv, training=True, momentum=0.3)
    F.batch_norm(x, rm, rv, training=True, momentum=0.3)
    check(vrm, rm, **TOL)
    check(vrv, rv, **TOL)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("params", ["same", "float32", "none"])
def test_batch_norm_with_update_16bit(dtype, params):
    # (issue #95) as the CPU: a 16-bit input without float32 parameters is
    # normalised with its statistics rounded to its dtype (a mean far from 0
    # shows it: 17 float16 ulps before), and the running statistics are
    # updated in float32 and rounded once. The saved statistics stay float32
    # on vk, as PyTorch's meta kernel says for devices other than the CPU.
    # (The CPU's bfloat16 running statistics are computed in bfloat16
    # arithmetic, so they may differ by an ulp or two.)
    if params == "float32" and dtype == torch.float32:
        pytest.skip("not a mixed case")
    pdt = dtype if params == "same" else torch.float32
    for shape, loc, scale in [((4, 3, 5, 5), 0.0, 1.0), ((8, 4, 6), 5.0, 0.5), ((16, 5), 20.0, 3.0),
                              ((3, 2, 4, 4, 2), -7.0, 0.1)]:
        c = shape[1]
        x = (make(shape, torch.float32) * scale + loc).to(dtype)
        w, b = (make((c,), torch.float32, 1).to(pdt), make((c,), torch.float32, 2).to(pdt))
        if params == "none":
            w, b = None, None
        rm, rv = (make((c,), torch.float32, 3) * 3).to(pdt), (make((c,), torch.float32, 4).abs() + 0.5).to(pdt)
        vrm, vrv = rm.to("vk"), rv.to("vk")
        want = torch.ops.aten._batch_norm_with_update(x, w, b, rm, rv, 0.1, 1e-5)
        with on_gpu():
            got = torch.ops.aten._batch_norm_with_update(x.to("vk"), None if w is None else w.to("vk"),
                                                         None if b is None else b.to("vk"), vrm, vrv, 0.1, 1e-5)
        eps = torch.finfo(dtype).eps
        # (16-bit: an ulp or two, for statistics on either side of a rounding
        # boundary; float32: x - mean cancels to 1 / 70 of x at loc -7, scale 0.1)
        tol = dict(rtol=2 * eps, atol=2 * eps) if dtype != torch.float32 else dict(rtol=2e-5, atol=2e-5)
        check(got[0], want[0], **tol)
        for g, e in zip(got[1:3], want[1:3]):
            assert g.dtype == torch.float32
            torch.testing.assert_close(g.cpu().to(e.dtype), e, **tol)
        check(vrm, rm, **tol)
        check(vrv, rv, **tol)


def _strided(t):
    # t's values in a strided view (every other element of a larger tensor)
    big = torch.zeros(2 * t.numel(), dtype=t.dtype, device=t.device)
    v = big[::2]
    v.copy_(t)
    return v


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64], ids=str)
@pytest.mark.parametrize("params", ["same", "float32", "none"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_batch_norm_channel_arithmetic_in_one_launch(dtype, params, training):
    # Batch norm's per-channel arithmetic (scale, shift, saved and running
    # statistics) in one launch (bnparams.slang, #161): the bits of the
    # element-wise route it replaces, which strided parameters still take.
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64")
    if dtype in _HALF16 and not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    if params == "float32" and dtype in (torch.float32, torch.float64):
        pytest.skip("not a mixed case")
    if params == "none" and not training:
        pytest.skip("eval needs running statistics")
    pdt = dtype if params != "float32" else torch.float32
    c = 7
    x = (make((5, c, 6, 3), torch.float32) * 2 + 3).to(dtype).to("vk")
    w, b = make((c,), torch.float32, 1).to(pdt), make((c,), torch.float32, 2).to(pdt)
    rm, rv = (make((c,), torch.float32, 3) * 3).to(pdt), (make((c,), torch.float32, 4).abs() + 0.5).to(pdt)
    for keep_w, keep_b, keep_stats in [(True, True, True), (True, False, True), (False, True, False),
                                       (False, False, True)]:
        if not keep_stats and not training:
            continue
        if params == "none":
            keep_w = keep_b = False
        outs = []
        for route in (lambda t: t.to("vk"), lambda t: _strided(t.to("vk"))):
            ww, bb = (route(w) if keep_w else None), (route(b) if keep_b else None)
            vrm, vrv = (route(rm), route(rv)) if keep_stats else (None, None)
            with on_gpu():
                tv.synchronize()
                before = tv._native.dispatch_count()
                r = torch.ops.aten._native_batch_norm_legit(x, ww, bb, vrm, vrv, training, 0.1, 1e-5) \
                    if keep_stats else torch.ops.aten._native_batch_norm_legit(x, ww, bb, training, 0.1, 1e-5)
                tv.synchronize()
                n = tv._native.dispatch_count() - before
            outs.append(([t.cpu() for t in r] + ([vrm.cpu(), vrv.cpu()] if keep_stats else []), n))
        (fused, nf), (wide, nw) = outs
        for g, e in zip(fused, wide):
            assert g.dtype == e.dtype
            assert torch.equal(g.view(-1), e.view(-1)) or (g.isnan() == e.isnan()).all() and torch.equal(
                g[~g.isnan()], e[~e.isnan()])
        # (eval: the per-channel launch and the output's; training: the
        # moments' too)
        assert nf <= (3 if training else 2), (nf, nw)
        if keep_w or keep_b or keep_stats:  # (else nothing strided: both fused)
            assert nf < nw, (nf, nw)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64], ids=str)
@pytest.mark.parametrize("params", ["same", "float32", "none"])
def test_batch_norm_backward_channel_arithmetic_in_one_launch(dtype, params):
    # Batch norm's training backward: the statistics and per-channel values
    # (grad_weight, grad_bias and the input gradient's coefficients) in one
    # launch (normgrad.slang's FINISH, #161), with the bits of the separate
    # launches, which a strided weight still takes.
    if dtype == torch.float64 and not HAS_FLOAT64:
        pytest.skip("no float64")
    if dtype in _HALF16 and not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    if params == "float32" and dtype in (torch.float32, torch.float64):
        pytest.skip("not a mixed case")
    pdt = dtype if params != "float32" else torch.float32
    c = 7
    x = (make((5, c, 6, 3), torch.float32) * 2 + 3).to(dtype).to("vk")
    gy = make((5, c, 6, 3), torch.float32, 5).to(dtype).to("vk")
    w, b = make((c,), torch.float32, 1).to(pdt).to("vk"), make((c,), torch.float32, 2).to(pdt).to("vk")
    rm, rv = torch.zeros(c, dtype=pdt, device="vk"), torch.ones(c, dtype=pdt, device="vk")
    keep = params != "none"
    _, smean, sinvstd = torch.ops.aten.native_batch_norm(x, w if keep else None, b if keep else None, rm, rv, True,
                                                         0.1, 1e-5)
    outs = []
    for route in (lambda t: t, _strided):
        ww = route(w) if keep else None
        with on_gpu():
            tv.synchronize()
            before = tv._native.dispatch_count()
            r = torch.ops.aten.native_batch_norm_backward(gy, x, ww, rm, rv, smean, sinvstd, True, 1e-5,
                                                          [True, True, True])
            tv.synchronize()
            n = tv._native.dispatch_count() - before
        outs.append(([t.cpu() for t in r], n))
    (fused, nf), (wide, nw) = outs
    for g, e in zip(fused, wide):
        assert g.dtype == e.dtype
        assert torch.equal(g, e)
    assert fused[1].dtype == pdt and fused[2].dtype == pdt
    # (the per-channel launch and the input gradient's)
    assert nf <= 2, (nf, nw)
    if keep:
        assert nf < nw, (nf, nw)
    # and against the CPU, from its own forward statistics
    cw, cb = (w.cpu(), b.cpu()) if keep else (None, None)
    crm, crv = torch.zeros(c, dtype=pdt), torch.ones(c, dtype=pdt)
    _, cm, ci = torch.ops.aten.native_batch_norm(x.cpu(), cw, cb, crm, crv, True, 0.1, 1e-5)
    e = torch.ops.aten.native_batch_norm_backward(gy.cpu(), x.cpu(), cw, crm, crv, cm, ci, True, 1e-5,
                                                  [True, True, True])
    tol = dict(atol=1e-2, rtol=1e-2) if dtype in _HALF16 else {}
    for g, ee in zip(fused, e):
        if ee is not None:
            torch.testing.assert_close(g, ee, **tol)


# (dtype: the capabilities bit of its 16-bit kernels, 4 float16, 2 int16 storage)
_HALF16 = {torch.float16: 4, torch.bfloat16: 2}
_C, _N = 6, 40
_P = {k: torch.randn(n, generator=torch.Generator().manual_seed(i)) for i, (k, n) in
      enumerate([("w", _C), ("b", _C), ("rm", _C), ("wl", _N), ("bl", _N)])}
_P["rv"] = _P["rm"].abs() + 0.5


def _grad(f, x, gy):
    x = x.detach().requires_grad_()
    return torch.autograd.grad(f(x), x, gy)[0]


# f(x, gy, params): params float32 (the CPU's mixed rule), so that the
# float32 computation is what the 16-bit one rounds
_NORMS_16 = {
    "sum": lambda x, gy, p: x.sum(1),
    "mean": lambda x, gy, p: x.mean((0, 2)),
    "var": lambda x, gy, p: x.var(2),
    "amax": lambda x, gy, p: x.amax(1),
    "vector_norm": lambda x, gy, p: torch.linalg.vector_norm(x, dim=2),
    "batch_norm eval": lambda x, gy, p: F.batch_norm(x, p["rm"], p["rv"], p["w"], p["b"], False),
    "batch_norm train": lambda x, gy, p: F.batch_norm(x, None, None, p["w"], p["b"], True),
    "batch_norm backward": lambda x, gy, p: _grad(lambda x: F.batch_norm(x, None, None, p["w"], p["b"], True), x, gy),
    "group_norm": lambda x, gy, p: F.group_norm(x, 3, p["w"], p["b"]),
    "group_norm backward": lambda x, gy, p: _grad(lambda x: F.group_norm(x, 3, p["w"], p["b"]), x, gy),
    "layer_norm": lambda x, gy, p: F.layer_norm(x, (_N,), p["wl"], p["bl"]),
    "layer_norm backward": lambda x, gy, p: _grad(lambda x: F.layer_norm(x, (_N,), p["wl"], p["bl"]), x, gy),
    # (rms_norm: its weight of x's dtype, else PyTorch's composite)
    "rms_norm": lambda x, gy, p: F.rms_norm(x, (_N,), p["wl16"].to(x.dtype)),
    "rms_norm backward": lambda x, gy, p: _grad(lambda x: F.rms_norm(x, (_N,), p["wl16"].to(x.dtype)), x, gy),
}


# Whether 16-bit kernels take four values per access (TORCH_VK_VEC16, on by
# default on Intel; M243, M260, M261).
def _vec16():
    env = os.environ.get("TORCH_VK_VEC16", "")
    return env != "0" if env else tv._native.vendor_id() == 0x8086


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("name", list(_NORMS_16))
def test_16bit_norms_read_16_bits(dtype, name):
    # float16/bfloat16 reductions and normalisations read the 16-bit input
    # (and grad_output) as it is, in kernels computing in float32 (#134):
    # fewer launches than widening it to float32 first, and the bits of the
    # float32 computation rounded once.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(4, _C, _N, generator=g) * 3 + 1).to(dtype)
    gy = torch.randn(4, _C, _N, generator=g).to(dtype)
    p = {k: v.to("vk") for k, v in _P.items()}
    p["wl16"] = p["wl"].to(dtype)
    f = _NORMS_16[name]
    xv, gyv = x.to("vk"), gy.to("vk")

    def launches(fn):
        fn()
        tv.synchronize()
        before = tv._native.dispatch_count()
        r = fn()
        tv.synchronize()
        return r, tv._native.dispatch_count() - before

    got, n16 = launches(lambda: f(xv, gyv, p))
    want, nwide = launches(lambda: f(xv.float(), gyv.float(), p).to(dtype))
    assert n16 < nwide, (n16, nwide)
    if _vec16() and name.startswith(("batch_norm train", "batch_norm backward", "group_norm")):
        # (four values a step in the 16-bit statistics' sums, M261: another
        # order than the float32 kernels' before the one rounding, so
        # within one unit in the last place)
        g32, w32 = got.cpu().float(), want.cpu().float()
        ulp = torch.finfo(dtype).eps * torch.maximum(w32.abs(), torch.tensor(torch.finfo(dtype).tiny))
        assert ((g32 - w32).abs() <= ulp).all(), name
        return
    assert torch.equal(got.cpu().view(torch.int16), want.cpu().view(torch.int16)), name


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
@pytest.mark.parametrize("norm", ["layer_norm", "rms_norm"])
def test_16bit_norm_parameters_and_gradients(dtype, norm):
    # 16-bit parameters of x's dtype are read as they are (layernorm.slang's
    # f16w / bf16w), and layer norm's weight and bias gradients take x and g
    # as they are (products with float32 tensors, a float32 sum) rather than
    # float32 copies of both (M129): fewer launches than the float32 route,
    # and its bits, forward and backward, for x's, the weight's and the
    # bias's gradients.
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    g = torch.Generator().manual_seed(6)
    x = (torch.randn(64, _N, generator=g) * 3 + 1).to(dtype).to("vk")
    gy = torch.randn(64, _N, generator=g).to(dtype).to("vk")
    w = (torch.randn(_N, generator=g) + 1).to(dtype).to("vk")
    b = torch.randn(_N, generator=g).to(dtype).to("vk")
    if norm == "layer_norm":
        f = lambda x, w, b: F.layer_norm(x, (_N,), w, b)  # noqa: E731
    else:
        f = lambda x, w, b: F.rms_norm(x, (_N,), w) + 0 * b  # noqa: E731

    def run(x, w, b):
        ts = [t.detach().requires_grad_() for t in (x, w, b)]
        y = f(*ts)
        return [y.detach(), *torch.autograd.grad(y, ts, gy.to(y.dtype), allow_unused=True)]

    def launches(fn):
        fn()
        tv.synchronize()
        before = tv._native.dispatch_count()
        r = fn()
        tv.synchronize()
        return r, tv._native.dispatch_count() - before

    got, n16 = launches(lambda: run(x, w, b))
    want, nwide = launches(lambda: [t.to(dtype) if t is not None else None for t in run(x.float(), w.float(), b.float())])
    assert n16 < nwide, (n16, nwide)
    for name, a, e in zip(("y", "gx", "gw", "gb"), got, want):
        if a is None:
            continue
        assert a.dtype == dtype, name
        assert torch.equal(a.cpu().view(torch.int16), e.cpu().view(torch.int16)), name
    with on_gpu():  # (the forward alone: one launch, where the parameters' float32 copies took two more)
        fwd = (lambda: F.layer_norm(x, (_N,), w, b)) if norm == "layer_norm" else (lambda: F.rms_norm(x, (_N,), w))
        assert launches(fwd)[1] == 1


@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_16bit_reductions_to_float32(dtype):
    # (autocast's float32 norms of 16-bit tensors) a float32 dtype= reads the
    # 16-bit input as it is, not a float32 copy, with the same bits
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    x = (torch.randn(4, _C, _N, generator=torch.Generator().manual_seed(2)) * 3).to(dtype).to("vk")
    for f in (lambda x, **k: torch.linalg.vector_norm(x, dim=(1, 2), **k), lambda x, **k: x.sum(1, **k),
              lambda x, **k: x.mean(2, **k)):
        counts = []
        for fn in (lambda: f(x, dtype=torch.float32), lambda: f(x.float())):
            fn()
            tv.synchronize()
            before = tv._native.dispatch_count()
            r = fn()
            tv.synchronize()
            counts.append(tv._native.dispatch_count() - before)
        got = f(x, dtype=torch.float32)
        assert counts[0] < counts[1], counts
        assert got.dtype == torch.float32
        assert torch.equal(got.cpu(), r.cpu())


ELEMENTWISE_SCRIPT = """
import sys, torch, torch.nn.functional as F, torch_vulkan
out = []
for dtype in (torch.float32, torch.bfloat16):
    for shape in [(2, 3, 1, 1), (3, 5, 7, 1), (5, 3, 17, 19), (4, 64, 14, 14), (2, 37, 9, 9), (1, 1, 513, 1)]:
        g = torch.Generator().manual_seed(len(out))
        x = torch.randn(shape, generator=g).to(dtype).to("vk")
        gy = torch.randn(shape, generator=g).to(dtype).to("vk")
        c = shape[1]
        w, b = torch.randn(c, generator=g).to("vk"), torch.randn(c, generator=g).to("vk")
        rm, rv = torch.randn(c, generator=g).to("vk"), torch.rand(c, generator=g).to("vk") + 0.5
        y, m, i = torch.ops.aten.native_batch_norm(x, w, b, rm, rv, True, 0.1, 1e-5)
        out += [y, torch.ops.aten.native_batch_norm(x, w, b, rm, rv, False, 0.1, 1e-5)[0]]
        for train in (True, False):
            out += [t for t in torch.ops.aten.native_batch_norm_backward(gy, x, w, rm, rv, m, i, train, 1e-5,
                                                                         [True, True, True]) if t is not None]
        if x.numel() // shape[0] >= 4:
            xg = x.float().requires_grad_()
            F.group_norm(xg, 1, w, b).backward(gy.float())
            out.append(xg.grad)
torch.save([t.cpu() for t in out], sys.argv[1])
"""


@pytest.mark.parametrize("per", [3, 8, 16])
def test_norm_elementwise_per_thread(per, tmp_path):
    # batch norm's and group norm's element-wise launches (NORMGRAD_AFFINE,
    # _APPLY_BN, _APPLY_GN) with several elements a thread
    # (TORCH_VK_NORM_PER, M231) give the bits that one a thread gives: the
    # same arithmetic per element, in subprocesses
    files = []
    for n in (1, per):
        path = str(tmp_path / f"per{n}.pt")
        out = subprocess.run([sys.executable, "-c", ELEMENTWISE_SCRIPT, path],
                             env=dict(os.environ, TORCH_VK_NORM_PER=str(n)), capture_output=True, text=True,
                             timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        files.append(torch.load(path))
    assert len(files[0]) == len(files[1])
    for a, b in zip(*files):
        assert torch.equal(a, b) or (a.isnan().any() and torch.equal(a.nan_to_num(), b.nan_to_num()))


@pytest.mark.parametrize("shape", [(2, 3, 1, 1), (3, 5, 7, 1), (2, 4, 16, 16), (5, 3, 17, 19), (2, 2, 300, 3),
                                   (300, 2, 1, 1), (1, 1, 513, 1)], ids=str)
def test_norm_kernels_walk_every_element(shape):
    # normgrad.slang's loops step their indices without a division per
    # element (M82): slices shorter than, equal to and longer than the
    # 256-thread step, one sample or many, batch norm (training forward and
    # backward) and group norm against the CPU.
    x = make(shape, torch.float32, 1) * 2 + 1
    gy = make(shape, torch.float32, 2)
    c = shape[1]
    w, b = make((c,), torch.float32, 3), make((c,), torch.float32, 4)
    xv, gv = x.to("vk").requires_grad_(), gy.to("vk")
    xc = x.clone().requires_grad_()
    with on_gpu():
        out = F.batch_norm(xv, None, None, w.to("vk"), b.to("vk"), training=True)
        out.backward(gv)
    ref = F.batch_norm(xc, None, None, w, b, training=True)
    ref.backward(gy)
    torch.testing.assert_close(out.detach().cpu(), ref.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xv.grad.cpu(), xc.grad, atol=1e-4, rtol=1e-4)
    if shape[1] * shape[2] * shape[3] >= 16:  # (group norm over fewer values is ill-conditioned)
        xv.grad = xc.grad = None
        with on_gpu():
            out = F.group_norm(xv, 1, w.to("vk"), b.to("vk"))
            out.backward(gv)
        ref = F.group_norm(xc, 1, w, b)
        ref.backward(gy)
        torch.testing.assert_close(out.detach().cpu(), ref.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(xv.grad.cpu(), xc.grad, atol=1e-4, rtol=1e-4)



@pytest.mark.parametrize("shape", [(4, 37, 7, 7), (3, 9, 2, 2), (2, 5, 3, 3), (8, 20, 7, 7), (1, 300, 1, 1),
                                   (4, 64, 14, 14), (2, 33, 1, 17), (3, 70, 1, 1), (8, 4, 120, 100)], ids=str)
@pytest.mark.parametrize("offset", [5, 1000])
def test_norm_statistics_against_float64(shape, offset):
    # batch norm's training statistics (NORMGRAD_MOMENTS), outputs and
    # backward (NORMGRAD_STATS with FINISH, and the separate sums for a
    # missing weight), and group norm's, against float64 on the CPU: within
    # a few times the CPU's own float32 error (plus a small floor). Short
    # slices, fewer values than threads per slice, channel counts that leave
    # a workgroup's last slices empty, few long slices (in parts of the
    # batch), a mean far from 0 (1000, with a spread of 0.01); also run with
    # every number of threads per slice and in one pass
    # (test_norm_slices_per_workgroup, M230)
    x = (make(shape, torch.float64, 11) * (2 if offset == 5 else 0.01) + offset).float().double()
    gy = make(shape, torch.float64, 12).float().double()
    c = shape[1]
    w, b = make((c,), torch.float64, 13).float().double(), make((c,), torch.float64, 14).float().double()

    def no_worse(got, want, cpu32, floor):
        err = (got.detach().cpu().double() - want).abs().max().item()
        ref = (cpu32.detach().double() - want).abs().max().item()
        assert err <= 4 * ref + floor, (err, ref)

    def run(f, device, dtype, *args):
        xs = x.to(dtype).to(device).detach().clone().requires_grad_()
        ps = [t.to(dtype).to(device).detach().clone().requires_grad_() if t is not None else None for t in args]
        outs = f(xs, *ps)
        outs[0].backward(gy.to(dtype).to(device))
        return list(outs) + [xs.grad] + [t.grad for t in ps if t is not None]

    for weight in (True, False):
        wb = (w, b) if weight else (None, None)
        f = lambda xs, ws, bs: torch.ops.aten.native_batch_norm(xs, ws, bs, None, None, True, 0.1, 1e-5)
        want = run(f, "cpu", torch.float64, *wb)
        cpu32 = run(f, "cpu", torch.float32, *wb)
        with on_gpu():
            got = run(f, "vk", torch.float32, *wb)
        n = x.numel() // c
        for g, r, q, floor in zip(got[1:], want[1:], cpu32[1:], [1e-6, 1e-6, 1e-4, 1e-5 * n ** 0.5, 1e-5 * n ** 0.5]):
            no_worse(g, r, q, floor * max(1.0, r.abs().max().item()))
        # (and the output, x scale + shift as the CPU computes it, to within
        # the rounding of x scale, large where the spread is small)
        scale = want[2] * (w.abs() if weight else 1)
        big = (x.abs().amax((0, 2, 3)) * scale).max().item()
        assert (got[0].detach().cpu().double() - want[0]).abs().max().item() <= 8 * torch.finfo(torch.float32).eps * big
    if shape[1] % 2 == 0 and shape[1] * shape[2] * shape[3] >= 32:
        f = lambda xs, ws, bs: (F.group_norm(xs, 2, ws, bs),)
        want = run(f, "cpu", torch.float64, w, b)
        cpu32 = run(f, "cpu", torch.float32, w, b)
        with on_gpu():
            got = run(f, "vk", torch.float32, w, b)
        for g, r, q, floor in zip(got, want, cpu32, [1e-5, 1e-4, 1e-4, 1e-4]):
            no_worse(g, r, q, floor * max(1.0, r.abs().max().item()))


@pytest.mark.parametrize("lanes,onepass", [(16, 0), (32, 0), (64, 0), (128, 0), (256, 0), (16, 1), (64, 1),
                                           (256, 1)])
def test_norm_slices_per_workgroup(lanes, onepass):
    # the test above and those around it with every number of threads per
    # slice in NORMGRAD_MOMENTS and NORMGRAD_STATS (TORCH_VK_NORM_LANES; a
    # workgroup takes 256 / lanes slices), and the moments in one pass and in
    # two (TORCH_VK_NORM_ONEPASS; also in parts of the batch), M230, in a
    # subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_norm_statistics_against_float64 or test_norm_kernels_walk_every_element or "
                          "test_batch_norm_statistics_in_parts"],
                         env=dict(os.environ, TORCH_VK_NORM_LANES=str(lanes), TORCH_VK_NORM_ONEPASS=str(onepass)),
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("shape", [(32, 16, 48, 48), (7, 3, 100, 100), (10, 100, 70, 100), (2, 2, 300, 300)], ids=str)
@pytest.mark.parametrize("dtype,wdtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
                                          (torch.bfloat16, torch.float32)], ids=str)
def test_batch_norm_statistics_in_parts(shape, dtype, wdtype):
    # few long channels: the forward's batch statistics and the backward's
    # sums in parts of the batch, then combined (normgrad.slang _PART and
    # _MERGE, M88): parts of 1 and several samples, an empty last part (10
    # samples in 6 parts of 2), a mean far from 0, the backward's one-launch
    # coefficients and (float32 weight for a bfloat16 input) its separate
    # launches; against the CPU in float32
    x = make(shape, torch.float32, 6) * 3 + 20
    gy = make(shape, torch.float32, 9)
    c = shape[1]
    w, b = make((c,), torch.float32, 7), make((c,), torch.float32, 8)
    xr, gr = x.to(dtype).float(), gy.to(dtype).float()
    wr, br = w.to(wdtype).float(), b.to(wdtype).float()
    xc, wc, bc = (t.clone().requires_grad_() for t in (xr, wr, br))
    rm, rv = torch.zeros(c), torch.ones(c)
    ref = F.batch_norm(xc, rm, rv, wc, bc, training=True)
    ref.backward(gr)
    xv = xr.to(dtype).to("vk").requires_grad_()
    wv = wr.to(wdtype).to("vk").requires_grad_()
    bv = br.to(wdtype).to("vk").requires_grad_()
    rmv, rvv = torch.zeros(c, dtype=wdtype, device="vk"), torch.ones(c, dtype=wdtype, device="vk")
    with on_gpu():
        out = F.batch_norm(xv, rmv, rvv, wv, bv, training=True)
        out.backward(gr.to(dtype).to("vk"))
    if dtype == torch.float32:
        tol, gtol = dict(atol=1e-4, rtol=1e-4), dict(atol=1e-3, rtol=1e-4)
    else:
        tol, gtol = dict(atol=2e-2, rtol=2e-2), dict(atol=5e-2, rtol=2e-2)
    rtol = dict(atol=1e-4, rtol=1e-4) if wdtype == torch.float32 else dict(atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(rmv.cpu().float(), rm, **rtol)
    torch.testing.assert_close(rvv.cpu().float(), rv, **rtol)
    torch.testing.assert_close(out.detach().cpu().float(), ref.detach(), **tol)
    torch.testing.assert_close(xv.grad.cpu().float(), xc.grad, **tol)
    # (sums over up to 70000 values: relative to their size)
    for got, want in ((wv.grad, wc.grad), (bv.grad, bc.grad)):
        scale = want.abs().max().item() + 1
        torch.testing.assert_close(got.cpu().float() / scale, want / scale, **gtol)


@pytest.mark.parametrize("shape", [(4, 64, 28, 28), (3, 3, 20, 30), (2, 96, 7, 9), (1, 8, 300, 300)], ids=str)
@pytest.mark.parametrize("dtype,wdtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
                                          (torch.bfloat16, torch.float32), (torch.float16, torch.float16)], ids=str)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_batch_norm_channels_last(shape, dtype, wdtype, training):
    # Channels-last inputs take normgrad.slang's kernels as [N H W, C, 1]
    # (_COLS: neighbouring threads on neighbouring channels), no copies or
    # float32 element-wise launches (M113): the output and the input's
    # gradient channels last, in a few launches; as a contiguous input gives
    # them, but for the order of the float32 sums, and against the CPU in
    # float32
    x = make(shape, torch.float32, 16) * 3 + 20
    gy = make(shape, torch.float32, 19)
    c = shape[1]
    w, b = make((c,), torch.float32, 17), make((c,), torch.float32, 18)

    def run(cl):
        mf = torch.channels_last if cl else torch.contiguous_format
        xv = x.to(dtype).to("vk").to(memory_format=mf).requires_grad_()
        wv, bv = w.to(wdtype).to("vk").requires_grad_(), b.to(wdtype).to("vk").requires_grad_()
        rmv, rvv = (torch.zeros(c) + 19).to(wdtype).to("vk"), (torch.ones(c) * 9).to(wdtype).to("vk")
        gv = gy.to(dtype).to("vk").to(memory_format=mf)
        with on_gpu():
            out, n_fwd = launches(lambda: F.batch_norm(xv, rmv, rvv, wv, bv, training=training))
            _, n_bwd = launches(lambda: out.backward(gv))
        if cl:
            assert out.is_contiguous(memory_format=mf) and xv.grad.is_contiguous(memory_format=mf)
            # (the backward's one-launch coefficients where the weight is the
            # input's dtype, in training; else separate launches, as contiguous)
            assert n_fwd <= 4 and (n_bwd <= 4 or not training or wdtype != dtype), (n_fwd, n_bwd)
        return [t.detach().cpu().float() for t in (out, xv.grad, wv.grad, bv.grad, rmv, rvv)]

    got, want = run(True), run(False)
    # (16-bit: 2 ulps of the format; float32: sums of up to 90000 values in
    # another order)
    tol = 2 * torch.finfo(dtype).eps if dtype != torch.float32 else 1e-5
    for gt, wt in zip(got, want):
        scale = wt.abs().max().item() + 1
        torch.testing.assert_close(gt / scale, wt / scale, atol=tol, rtol=0)
    if dtype == torch.float32:
        xc, wc, bc = (t.clone().requires_grad_() for t in (x, w, b))
        rm, rv = torch.zeros(c) + 19, torch.ones(c) * 9
        ref = F.batch_norm(xc, rm, rv, wc, bc, training=training)
        ref.backward(gy)
        for gt, wt in zip(got, (ref, xc.grad, wc.grad, bc.grad, rm, rv)):
            scale = wt.abs().max().item() + 1
            torch.testing.assert_close(gt / scale, wt.detach() / scale, atol=1e-4, rtol=0)


@pytest.mark.parametrize("shape", [(4, 64, 14, 14), (4, 37, 7, 7), (8, 4, 120, 100), (2, 6, 1, 16), (3, 9, 2, 2),
                                   (8, 20, 7, 8)], ids=str)
@pytest.mark.parametrize("offset", [5, 1000])
@pytest.mark.parametrize("dtype", list(_HALF16), ids=str)
def test_norm_16bit_statistics_against_float64(shape, offset, dtype):
    # float16 and bfloat16 batch norm's training statistics, outputs and
    # gradients, and group norm's, against float64 on the CPU from the same
    # 16-bit values: the statistics and float32 parameter gradients within a
    # few times the CPU's own float32 error (plus a small floor), the 16-bit
    # outputs within one unit in the last place of their largest value.
    # Where L is a multiple of 4, the statistics' sums read four values a
    # step on Intel (M261); test_norm_16bit_statistics_in_fours runs this on
    # every GPU with them on
    if not tv._native.capabilities() & _HALF16[dtype]:
        pytest.skip("no 16-bit storage kernels for this dtype on this device")
    x = (make(shape, torch.float64, 11) * (2 if offset == 5 else 0.5) + offset).to(dtype).double()
    gy = make(shape, torch.float64, 12).to(dtype).double()
    c = shape[1]
    # (parameters that dtype holds exactly, for group norm's 16-bit ones)
    w, b = make((c,), torch.float64, 13).to(dtype).double(), make((c,), torch.float64, 14).to(dtype).double()
    eps16 = torch.finfo(dtype).eps

    def no_worse(got, want, cpu32, floor):
        err = (got.detach().cpu().double() - want).abs().max().item()
        ref = (cpu32.detach().double() - want).abs().max().item()
        assert err <= 4 * ref + floor, (err, ref)

    def close16(got, want, extra=0.0):
        big = want.abs().max().item()
        err = (got.detach().cpu().double() - want).abs().max().item()
        assert err <= eps16 * big + extra + 1e-30, (err, big, extra)

    def run(f, device, xdtype, pdtype, *args):
        xs = x.to(xdtype).to(device).detach().clone().requires_grad_()
        ps = [t.to(pdtype).to(device).detach().clone().requires_grad_() for t in args]
        outs = f(xs, *ps)
        outs[0].backward(gy.to(xdtype).to(device))
        return list(outs) + [xs.grad] + [t.grad for t in ps]

    f = lambda xs, ws, bs: torch.ops.aten.native_batch_norm(xs, ws, bs, None, None, True, 0.1, 1e-5)
    want = run(f, "cpu", torch.float64, torch.float64, w, b)
    cpu32 = run(f, "cpu", torch.float32, torch.float32, w, b)
    with on_gpu():
        got = run(f, "vk", dtype, torch.float32, w, b)
    n = x.numel() // c
    # (save_mean, save_invstd; grad_weight, grad_bias in float32)
    for g, r, q, floor in zip(got[1:3] + got[4:], want[1:3] + want[4:], cpu32[1:3] + cpu32[4:],
                              [1e-6, 1e-6, 1e-5 * n ** 0.5, 1e-5 * n ** 0.5]):
        no_worse(g, r, q, floor * max(1.0, r.abs().max().item()))
    # (the output as x scale + shift, to within the rounding of x scale in
    # float32, as in test_norm_statistics_against_float64)
    big = (x.abs().amax((0, 2, 3)) * want[2] * w.abs()).max().item()
    close16(got[0], want[0], 8 * torch.finfo(torch.float32).eps * big)
    close16(got[3], want[3])
    if c % 2 == 0 and c * shape[2] * shape[3] >= 32 and offset == 5:
        # (group norm with 16-bit parameters normalises with its mean and
        # 1 / std rounded to the input's dtype, as the CPU does: to within
        # that rounding)
        f = lambda xs, ws, bs: (F.group_norm(xs, 2, ws, bs),)
        want = run(f, "cpu", torch.float64, torch.float64, w, b)
        with on_gpu():
            got = run(f, "vk", dtype, dtype, w, b)
        xg = x.reshape(shape[0], 2, -1)
        rounding = eps16 * ((xg.mean(-1).abs() + 1) / xg.std(-1, unbiased=False)).max().item() * w.abs().max().item()
        close16(got[0], want[0], 2 * rounding)


@pytest.mark.parametrize("onepass", [0, 1])
def test_norm_16bit_statistics_in_fours(onepass):
    # the test above with the 16-bit statistics' sums four values a step
    # (TORCH_VK_VEC16=1: M261, on every GPU), the moments in one pass and in
    # two, in a subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_norm_16bit_statistics_against_float64"],
                         env=dict(os.environ, TORCH_VK_VEC16="1", TORCH_VK_NORM_ONEPASS=str(onepass)),
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("onepass", [0, 1])
def test_norm_float32_statistics_in_fours(onepass):
    # test_norm_statistics_against_float64 with the float32 statistics' sums
    # four values a step (TORCH_VK_VEC32=1: M264, on every GPU), the moments
    # in one pass and in two, in a subprocess
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: new four-value paths stay off there until M246's lost devices are understood")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_norm_statistics_against_float64"],
                         env=dict(os.environ, TORCH_VK_VEC32="1", TORCH_VK_NORM_ONEPASS=str(onepass)),
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


NORM16_VEC_SCRIPT = r"""
import hashlib, sys, torch, torch.nn.functional as F, torch_vulkan as tv
A = torch.ops.aten
g = torch.Generator().manual_seed(260)
special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 6e-8, 1e-40, 3e4])
def make(shape, scale=3.0, shift=0.0):
    n = 1
    for s in shape:
        n *= s
    return (torch.randn(n, generator=g) * scale + shift).view(shape)
def h(*ts):
    d = hashlib.sha256()
    for t in ts:
        # (every value's bits, but any NaN as one NaN: which NaN operand a
        # sum or product passes on, and so a float16 NaN's sign, is the
        # compiler's choice)
        t = t.detach().cpu().float().contiguous()
        t[t.isnan()] = float("nan")
        d.update(t.view(torch.int32).numpy().tobytes())
    return d.hexdigest()[:16]
for dtype in [getattr(torch, s) for s in sys.argv[1:]] or [torch.float16, torch.bfloat16]:
    for shape in [(2, 3, 4, 5), (3, 5, 7, 7), (2, 6, 14, 14), (4, 8, 8, 8), (1, 4, 2, 2), (5, 2, 1, 12), (2, 3, 6, 10)]:
        c = shape[1]
        for pdtype in dict.fromkeys((dtype, torch.float32)):
            x = make(shape, 3, 2)
            x.view(-1)[:4] = special[:4] if shape == (2, 6, 14, 14) else x.view(-1)[:4]
            gy = make(shape)
            xv, gv = x.to(dtype).to("vk"), gy.to(dtype).to("vk")
            w, b = make((c,)).to(pdtype).to("vk"), make((c,)).to(pdtype).to("vk")
            rm, rv = make((c,)).to(pdtype).to("vk"), (make((c,)).abs() + 0.5).to(pdtype).to("vk")
            for off in (0, 1):  # (1: x and g one value past an aligned start: the one-value kernels)
                xo = torch.empty(xv.numel() + 1, dtype=dtype, device="vk")[off:off + xv.numel()].view(shape).copy_(xv)
                go = torch.empty(gv.numel() + 1, dtype=dtype, device="vk")[off:off + gv.numel()].view(shape).copy_(gv)
                y, sm, si = A.native_batch_norm(xo, w, b, rm.clone(), rv.clone(), True, 0.1, 1e-5)
                bt = A.native_batch_norm_backward(go, xo, w, rm, rv, sm, si, True, 1e-5, [True, True, True])
                ye = A.native_batch_norm(xo, w, b, rm, rv, False, 0.1, 1e-5)[0]
                be = A.native_batch_norm_backward(go, xo, w, rm, rv, sm, si, False, 1e-5, [True, True, True])
                # (the evaluation output and input gradient: element-wise
                # launches from the same coefficients either way; the
                # training ones' coefficients come from sums four values a
                # step with VEC, in another order: M261, checked against
                # float64 in test_norm_16bit_statistics_against_float64)
                print(dtype, shape, pdtype, off, "bn", h(ye, be[0]), flush=True)
        if c % 2 == 0:
            xg = make(shape, 3, 2).to(dtype).to("vk")
            wg, bg = make((c,)).to(dtype).to("vk"), make((c,)).to(dtype).to("vk")
            yg, mg, rg = A.native_group_norm(xg, wg, bg, shape[0], c, shape[2] * shape[3], 2, 1e-5)
            gg = A.native_group_norm_backward(gv, xg, mg, rg, wg, shape[0], c, shape[2] * shape[3], 2,
                                              [True, True, True])
            assert yg.isfinite().all() and gg[0].isfinite().all()
print("ok")
"""


def test_norm_16bit_vectors_bit_identical():
    # float16 and bfloat16 batch norm's output and input gradient (train and
    # eval) and group norm's, where L is a multiple of 4 and the operands are
    # 8-byte aligned: four values a thread a step (normgrad.slang's VEC,
    # M260; TORCH_VK_VEC16=1 turns it on on every GPU). Evaluation's output
    # and input gradient have the bits of the one-value kernels
    # (TORCH_VK_VEC16=0), infinities included and NaN where they give NaN;
    # L not a multiple of 4 and unaligned x take the one-value kernels either
    # way. (Training's take coefficients from the statistics' sums, which
    # VEC adds in another order, M261.)
    if not tv._native.capabilities() & 6 == 6:
        pytest.skip("no 16-bit storage kernels on this device")
    runs = {}
    for v in ("1", "0"):
        out = subprocess.run([sys.executable, "-c", NORM16_VEC_SCRIPT], capture_output=True, text=True,
                             env=dict(os.environ, TORCH_VK_VEC16=v, TORCH_VK_TRACE="1"), timeout=900)
        assert out.returncode == 0 and last_line(out.stdout) == "ok", out.stdout[-2000:] + out.stderr[-3000:]
        lines = out.stdout.splitlines()
        trace = [s for s in lines + out.stderr.splitlines() if s.startswith("[torch_vulkan] normgrad_")]
        runs[v] = ([s for s in lines if not s.startswith(("BLAS : ", "[torch_vulkan]"))],
                   {op: sum(1 for s in trace if f"[{op}, " in s and ", 256, 0, 1]" in s) for op in (1, 2, 4)})
    assert runs["1"][0] == runs["0"][0]
    # (four-value launches of NORMGRAD_APPLY_BN 1, _APPLY_GN 2 and _AFFINE 4)
    assert sum(runs["0"][1].values()) == 0 and min(runs["1"][1].values()) >= 8, runs


def test_norm_float32_vectors_bit_identical():
    # float32 batch norm's output and input gradient, as
    # test_norm_16bit_vectors_bit_identical: four values a thread a step where
    # L is a multiple of 4 and the operands 16-byte aligned (M264; on by
    # default on Intel, TORCH_VK_VEC32=1 turns it on on every GPU), and
    # evaluation's with the bits of the one-value kernels (TORCH_VK_VEC32=0)
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: new four-value paths stay off there until M246's lost devices are understood")
    runs = {}
    for v in ("1", "0"):
        out = subprocess.run([sys.executable, "-c", NORM16_VEC_SCRIPT, "float32"], capture_output=True, text=True,
                             env=dict(os.environ, TORCH_VK_VEC32=v, TORCH_VK_TRACE="1"), timeout=900)
        assert out.returncode == 0 and last_line(out.stdout) == "ok", out.stdout[-2000:] + out.stderr[-3000:]
        lines = out.stdout.splitlines()
        trace = [s for s in lines + out.stderr.splitlines() if s.startswith("[torch_vulkan] normgrad_f32")]
        runs[v] = ([s for s in lines if not s.startswith(("BLAS : ", "[torch_vulkan]"))],
                   {op: sum(1 for s in trace if f"[{op}, " in s and ", 256, 0, 1]" in s) for op in (1, 2, 4)})
    assert runs["1"][0] == runs["0"][0]
    # (four-value launches of NORMGRAD_APPLY_BN 1, _APPLY_GN 2 and _AFFINE 4; one dtype)
    assert sum(runs["0"][1].values()) == 0 and min(runs["1"][1].values()) >= 4, runs


def test_batch_norm_integer_inputs_raise():
    # (as the CPU: no batch norm for integer or bool inputs)
    for dtype in (torch.int64, torch.uint8, torch.bool):
        x, rm, rv = torch.ones(4, 3, 2, dtype=dtype), torch.zeros(3, dtype=dtype), torch.ones(3, dtype=dtype)
        with pytest.raises(NotImplementedError, match="\"batch_norm\" not implemented for"):
            torch.ops.aten._batch_norm_with_update(x.to("vk"), None, None, rm.to("vk"), rv.to("vk"), 0.1, 1e-5)


def test_softmax_and_losses():
    x = make((6, 7), torch.float32)
    target = torch.randint(0, 7, (6,))
    y = make((6, 7), torch.float32, 1)
    compare_with_cpu(lambda x: F.softmax(x, 1), x)
    compare_with_cpu(lambda x: F.log_softmax(x, 0), x)
    compare_with_cpu(lambda x: F.cross_entropy(x, target.to(x.device)), x)
    compare_with_cpu(lambda x: F.nll_loss(F.log_softmax(x, 1), target.to(x.device), reduction="sum"), x)
    compare_with_cpu(lambda x, y: F.mse_loss(x, y), x, y)
    compare_with_cpu(lambda x, y: F.smooth_l1_loss(x, y, beta=0.5), x, y)
    compare_with_cpu(lambda x, y: F.huber_loss(x, y), x, y)
    p = torch.sigmoid(x)
    compare_with_cpu(lambda p, y: F.binary_cross_entropy(p, torch.sigmoid(y)), p, y)
    compare_with_cpu(lambda x, y: F.binary_cross_entropy_with_logits(x, torch.sigmoid(y)), x, y)
    compare_with_cpu(lambda x, y: F.kl_div(F.log_softmax(x, 1), F.softmax(y, 1), reduction="batchmean"), x, y)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_softmax_and_nll_loss_16bit(dtype):
    # (shaders/softmax.slang and loss.slang on 16-bit tensors, read as
    # float32 and rounded once: one launch for each softmax, forward or
    # backward, no CPU fallback, and within the CPU's own error of float64)
    def err(a, ref):
        return (a.cpu().double() - ref).abs().max().item()

    for shape, dim in (((32, 1000), 1), ((4, 7, 300), 1), ((3, 5, 9), 0), ((2, 3, 4, 5), -1)):
        x = (make(shape, torch.float32) * 4).to(dtype)
        g = make(shape, torch.float32, 1).to(dtype)
        for log in (False, True):
            fwd = torch._log_softmax if log else torch._softmax
            bwd = torch._log_softmax_backward_data if log else torch._softmax_backward_data
            y = fwd(x, dim, False)
            yd = y.double()
            ref = fwd(x.double(), dim, False)
            gref = (g.double() - yd.exp() * g.double().sum(dim, keepdim=True) if log
                    else yd * (g.double() - (g.double() * yd).sum(dim, keepdim=True)))
            gc = bwd(g, y, dim, dtype)
            with on_gpu():
                yv, n = launches(lambda: fwd(x.to("vk"), dim, False))
                assert n == 1
                vg, vy = g.to("vk"), y.to("vk")
                gv, n = launches(lambda: bwd(vg, vy, dim, dtype))
                assert n == 1
            assert yv.dtype == gv.dtype == dtype
            ulp = 2 ** -8 if dtype == torch.bfloat16 else 2 ** -11
            assert err(yv, ref) <= err(y, ref) + ulp, (shape, log)
            assert err(gv, gref) <= err(gc, gref) + ulp, (shape, log)

    x = make((64, 1000), torch.float32).to(dtype)
    target = torch.randint(0, 1000, (64,), generator=torch.Generator().manual_seed(2))
    target[3] = -100
    w = make((1000,), torch.float32, 3, positive=True).to(dtype)
    for reduction in ("none", "sum", "mean"):
        for weight in (None, w):
            want = F.nll_loss(x, target, weight=weight, reduction=reduction)
            ref = F.nll_loss(x.double(), target, weight=None if weight is None else weight.double(),
                             reduction=reduction)
            with on_gpu():
                got = F.nll_loss(x.to("vk"), target.to("vk"), weight=None if weight is None else weight.to("vk"),
                                 reduction=reduction)
            assert got.dtype == dtype
            # (the CPU sums in the 16-bit dtype, vk in float32 rounded once)
            ulp = 2 ** -8 if dtype == torch.bfloat16 else 2 ** -11
            assert err(got, ref) <= max(err(want, ref), ulp * ref.abs().max().item()), reduction


def test_activation_backward():
    x = make((5, 9), torch.float32) * 3
    for fn in [F.relu, F.gelu, lambda t: F.gelu(t, approximate="tanh"), F.silu, torch.sigmoid, torch.tanh, F.elu,
               F.softplus, F.hardtanh, F.hardswish, F.hardsigmoid, F.leaky_relu, F.mish, F.logsigmoid, F.selu]:
        compare_with_cpu(fn, x)


def test_pooling():
    x = make((2, 3, 11, 10), torch.float32)
    compare_with_cpu(lambda x: F.max_pool2d(x, 3, 2, 1), x)
    compare_with_cpu(lambda x: F.avg_pool2d(x, 3, 2, 1), x)
    compare_with_cpu(lambda x: F.avg_pool2d(x, (2, 3), (2, 2), count_include_pad=False, ceil_mode=True), x)
    compare_with_cpu(lambda x: F.adaptive_avg_pool2d(x, (4, 3)), x)
    compare_with_cpu(lambda x: F.adaptive_max_pool2d(x, (5, 4)), x)
    x1 = make((2, 3, 13), torch.float32)
    compare_with_cpu(lambda x: F.max_pool1d(x, 4, 3), x1)
    compare_with_cpu(lambda x: F.avg_pool1d(x, 3), x1)


_POOLS = {
    "max2d": (2, lambda x: F.max_pool2d(x, 3, 2, 1, return_indices=True)),
    "max2d_dilated_ceil": (2, lambda x: F.max_pool2d(x, (3, 2), (2, 3), (1, 0), dilation=(2, 1), ceil_mode=True,
                                                     return_indices=True)),
    "avg2d": (2, lambda x: F.avg_pool2d(x, 3, 2, 1)),
    "avg2d_exclude_pad_ceil": (2, lambda x: F.avg_pool2d(x, 3, 2, 1, ceil_mode=True, count_include_pad=False)),
    "avg2d_divisor": (2, lambda x: F.avg_pool2d(x, 2, divisor_override=3)),
    "max3d": (3, lambda x: F.max_pool3d(x, 2, return_indices=True)),
    "avg3d": (3, lambda x: F.avg_pool3d(x, (2, 3, 2), (1, 2, 2), (1, 1, 0))),
}


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("name", list(_POOLS))
def test_pooling_16bit_and_channels_last(name, dtype, last):
    # (shaders/pool.slang reads 16-bit floats and channels-last tensors as
    # they are, M116: one launch each way, values as the CPU's float32
    # kernel's rounded once, and the CPU's layouts)
    k, pool = _POOLS[name]
    if name == "avg3d" and dtype != torch.float32:
        pytest.skip("the CPU has no 16-bit avg_pool3d")
    x = make((2, 5) + (9, 10, 7)[-k:], torch.float32, 3)
    if dtype != torch.float32:
        x[0, 1, 1, 1] = float("nan") if name.startswith("max") else 0.0
    x = x.to(dtype)
    if last:
        x = x.contiguous(memory_format=torch.channels_last if k == 2 else torch.channels_last_3d)
    results = {}
    for dev in ("cpu", "vk"):
        xd = (x.float() if dev == "cpu" else x.to(dev)).requires_grad_()
        out = pool(xd)
        y = out[0] if isinstance(out, tuple) else out
        g = make(y.shape, torch.float32, 4).to(dtype).to(y.device)
        g = g.contiguous(memory_format=torch.channels_last if k == 2 else torch.channels_last_3d) if last else g
        if dev == "vk":
            n_fwd = launches(lambda: pool(xd.detach()))[1]
            gx, n_bwd = launches(lambda: torch.autograd.grad(y, xd, g)[0])
        else:
            gx = torch.autograd.grad(y, xd, g.float())[0]
        results[dev] = (out, y, gx)
    (out_c, y_c, gx_c), (out_v, y_v, gx_v) = results["cpu"], results["vk"]
    # (the CPU's float32 kernel rounded once: the 16-bit inputs are exact in float32)
    torch.testing.assert_close(y_v.cpu(), y_c.to(dtype), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(gx_v.cpu(), gx_c.to(dtype), rtol=0, atol=0, equal_nan=True)
    if isinstance(out_c, tuple):
        assert torch.equal(out_v[1].cpu(), out_c[1])
    # (the CPU's layouts: channels last in and out, but avg_pool3d's contiguous)
    assert y_v.stride() == y_c.stride() and gx_v.stride() == gx_c.stride()
    if dtype == torch.float32 or tv._native.capabilities() & {torch.float16: 4, torch.bfloat16: 2}[dtype]:
        # (avg_pool3d's contiguous results from channels-last inputs: one copy more)
        extra = 1 if name == "avg3d" and last else 0
        assert n_fwd == 1 + extra, n_fwd
        assert n_bwd == 1 + extra, n_bwd


def test_upsample_and_grid_sample():
    x = make((2, 3, 5, 6), torch.float32)
    for mode, ac in [("nearest", None), ("bilinear", False), ("bilinear", True), ("bicubic", False)]:
        compare_with_cpu(lambda x: F.interpolate(x, size=(9, 7), mode=mode, align_corners=ac), x)
    grid = (torch.rand(2, 4, 5, 2, generator=torch.Generator().manual_seed(3)) * 2.2 - 1.1)
    for mode, pad in itertools.product(["bilinear", "nearest"], ["zeros", "border", "reflection"]):
        compare_with_cpu(lambda x: F.grid_sample(x, grid.to(x.device), mode=mode, padding_mode=pad,
                                                 align_corners=False), x)
    # bicubic: grad_input and grad_grid
    for pad, ac in itertools.product(["zeros", "border", "reflection"], [False, True]):
        compare_with_cpu(lambda x, g: F.grid_sample(x, g, mode="bicubic", padding_mode=pad, align_corners=ac),
                         x, grid.clone(), tol=dict(rtol=1e-4, atol=1e-4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grid_sample_3d_bicubic(dtype):
    # (PyTorch 2.15 on: bicubic 5-D grid_sample, 64 taps; grad_input and grad_grid)
    x = make((2, 3, 4, 5, 6), dtype)
    grid = (torch.rand(2, 3, 4, 2, 3, generator=torch.Generator().manual_seed(4)) * 2.4 - 1.2).to(dtype)
    tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=1e-10, atol=1e-10)
    for pad, ac in itertools.product(["zeros", "border", "reflection"], [False, True]):
        compare_with_cpu(lambda x, g: F.grid_sample(x, g, mode="bicubic", padding_mode=pad, align_corners=ac),
                         x, grid.clone(), tol=tol)


@pytest.mark.float64
@pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
def test_grid_sample_bicubic_non_finite(padding_mode):
    # (a tap that zeros padding drops reads nothing: an infinite voxel beside
    # it does not reach the result, at either rank, as on the CPU)
    image = make((1, 1, 5, 5), torch.float64)
    image[0, 0, 0, 0] = float("inf")
    volume = image.unsqueeze(2).expand(1, 1, 5, 5, 5).contiguous()
    for coordinate in (float("nan"), float("inf"), -float("inf"), 50.0, -1.3):
        grid_2d = torch.full((1, 1, 2, 2), coordinate, dtype=torch.float64)
        grid_2d[0, 0, 1] = 0.1
        grid_3d = torch.cat([grid_2d, torch.full_like(grid_2d[..., :1], 0.1)], dim=-1).unsqueeze(1)
        for x, g in ((image, grid_2d), (volume, grid_3d)):
            want = F.grid_sample(x, g, mode="bicubic", padding_mode=padding_mode, align_corners=False)
            with on_gpu():
                got = F.grid_sample(x.to("vk"), g.to("vk"), mode="bicubic", padding_mode=padding_mode,
                                    align_corners=False)
            torch.testing.assert_close(got.cpu(), want, equal_nan=True)


def test_grid_unnormalise_rounds_once():
    # (bicubic grid sampling unnormalises as the CPU, whose compiler fuses
    # (g + 1) * size / 2 - 0.5 into one rounding: from float32 operations,
    # the exactly rounded value; checked against float64 arithmetic)
    from torch_vulkan._kernels import _fused_multiply_add

    g = torch.rand(100000, generator=torch.Generator().manual_seed(5)) * 2 - 1
    a = g + 1
    for size in (5, 345, 456, 4097, 2 ** 23 - 3):
        with on_gpu():
            got = _fused_multiply_add(a.to("vk"), size / 2, -0.5).cpu()
        want = (a.double() * (size / 2) - 0.5).float()
        assert (got != want).sum() <= 2, size  # (a double rounding next to a tie, at most)
    # 2-D bicubic of 0-255 samples, where the 16 taps cancel: within the
    # tolerance of PyTorch's test_compare_cpu
    x = torch.randint(0, 256, (1, 2, 120, 160), generator=torch.Generator().manual_seed(6)).float()
    grid = torch.rand(1, 120, 160, 2, generator=torch.Generator().manual_seed(7)) * 2 - 1
    want = F.grid_sample(x, grid, mode="bicubic", padding_mode="zeros", align_corners=False)
    with on_gpu():
        got = F.grid_sample(x.to("vk"), grid.to("vk"), mode="bicubic", padding_mode="zeros", align_corners=False)
    torch.testing.assert_close(got.cpu(), want, atol=1e-3, rtol=1e-3)


def launches(fn):
    before = tv._native.dispatch_count()
    out = fn()
    return out, tv._native.dispatch_count() - before


@pytest.mark.parametrize("k", [2, 3])
def test_grid_sample_bicubic_one_launch(k):
    # (shaders/gridsample.slang's bicubic mode: the forward in one launch, the
    # backward's grad_grid with the taps for grad_input's scatter in one; an
    # input with strides read in place)
    x = make((2, 3) + (6, 7, 5)[:k], torch.float32)
    g = make((2,) + (4, 3, 2)[:k] + (k,), torch.float32, 1)
    layouts = (lambda t: t, lambda t: t.transpose(-1, -2).contiguous().transpose(-1, -2),
               lambda t: t[:1].expand(2, *t.shape[1:]))
    for layout in layouts:
        want = F.grid_sample(layout(x), g, mode="bicubic", padding_mode="reflection", align_corners=False)
        with on_gpu():
            vx, vg = layout(x.to("vk")), g.to("vk")
            got, n = launches(lambda: F.grid_sample(vx, vg, mode="bicubic", padding_mode="reflection",
                                                    align_corners=False))
        check(got, want, **TOL)
        assert n == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_upsample_bicubic_kernel(dtype):
    # (upsample_bicubic2d by gridsample.slang's upsample mode: the CPU's source
    # coordinates, clamped taps; forward in one launch; the backward by the
    # taps' weights and one scatter-add)
    x = make((2, 3, 7, 9), dtype)
    for kw in (dict(scale_factor=2), dict(size=(5, 4)), dict(size=(13, 20), align_corners=True),
               dict(scale_factor=(1.7, 0.6)), dict(size=(1, 1)), dict(size=(7, 9), align_corners=True)):
        kw.setdefault("align_corners", False)
        compare_with_cpu(lambda x: F.interpolate(x, mode="bicubic", **kw), x)
        with on_gpu():
            vx = x.to("vk")
            _, n = launches(lambda: F.interpolate(vx, mode="bicubic", **kw))
        assert n <= 4, n  # (the coordinates' stack and copy, and the kernel)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_grid_sample_reflection_whole_spans(mode):
    # (a coordinate a whole number of spans from the low edge: the reflection
    # counts its spans with a correctly rounded division, where the GPU's may
    # round 455 / 455 just below 1, the reference input's width minus 1)
    for width in (6, 100, 455, 456, 457, 1000):
        x = torch.arange(2 * width, dtype=torch.float32).reshape(1, 1, 2, width)
        g = torch.tensor([1.0, 1.0006271600723267, -1.0, 3.0, 0.5]).reshape(1, 1, 5, 1)
        grid = torch.cat([g, torch.full_like(g, 0.3)], -1)
        want = F.grid_sample(x, grid, mode=mode, padding_mode="reflection", align_corners=True)
        with on_gpu():
            got = F.grid_sample(x.to("vk"), grid.to("vk"), mode=mode, padding_mode="reflection", align_corners=True)
        check(got, want, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kernel,dilation,padding,stride,size", [
    (3, 1, 1, 1, (9, 8)), ((2, 3), (2, 1), (0, 2), (2, 3), (11, 10)), (4, 1, 0, 4, (8, 12)), (1, 1, 0, 1, (3, 5))])
def test_fold_unfold(dtype, kernel, dilation, padding, stride, size):
    # fold (col2im) by shaders/col2im.slang: each output gathers its blocks'
    # values in the CPU's order, so the sums are the CPU's bit for bit;
    # unfold's backward is fold
    x = make((2, 3) + size, dtype)
    blocks = dict(kernel_size=kernel, dilation=dilation, padding=padding, stride=stride)
    cols = F.unfold(x, **blocks)
    c = make(tuple(cols.shape), dtype, 1)
    want = F.fold(c, size, **blocks)
    with on_gpu():
        got, n = launches(lambda: F.fold(c.to("vk"), size, **blocks))
        unbatched = F.fold(c[0].to("vk"), size, **blocks)
    assert torch.equal(got.cpu(), want) and n == 1
    assert torch.equal(unbatched.cpu(), want[0])
    compare_with_cpu(lambda x: F.unfold(x, **blocks), x)
    compare_with_cpu(lambda c: F.fold(c, size, **blocks), c)


@pytest.mark.parametrize("align_corners", [False, True])
def test_grid_sample_nearest_half_way(align_corners):
    # (2-D and 3-D unnormalise the grid with the CPU's arithmetic, so samples at
    # half-way coordinates round the same way at both ranks)
    n = 10
    i = torch.arange(0, n - 1 + 0.1, 0.1, dtype=torch.float32)
    q = 2 * i / (n - 1) - 1 if align_corners else (i * 2 + 1) / n - 1
    fixed = torch.full_like(q, 0.5)
    data = make((n,), torch.float32)
    x2, g2 = data.reshape(1, n).repeat(1, 1, 9, 1), torch.stack([q, fixed], 1).reshape(1, 1, -1, 2)
    x3, g3 = data.reshape(1, n).repeat(1, 1, 9, 9, 1), torch.stack([q, fixed, fixed], 1).reshape(1, 1, 1, -1, 3)
    for pad in ("zeros", "border", "reflection"):
        for x, g in ((x2, g2), (x3, g3)):
            want = F.grid_sample(x, g, mode="nearest", padding_mode=pad, align_corners=align_corners)
            with on_gpu():
                got = F.grid_sample(x.to("vk"), g.to("vk"), mode="nearest", padding_mode=pad,
                                    align_corners=align_corners)
            assert torch.equal(got.cpu(), want), (pad, x.dim())


@pytest.mark.parametrize("size", [2 ** 24 + 1, 2 ** 31 + 1, 2 ** 53 + 1])
def test_grid_sample_3d_bicubic_wide_expanded_axis(size):
    # (an expanded axis wider than the indexing kernels address: every tap
    # reads its one element)
    if size > MAX_NUMEL:
        pytest.skip("more elements than this build of PyTorch allows (32-bit)")
    volume = torch.ones(1, 1, 1, 1, 1, device="vk").expand(1, 1, 1, 1, size)
    grid = torch.tensor([[[[[1.0, 0.0, 0.0]]]]], device="vk")
    for pad in ("zeros", "border", "reflection"):
        with on_gpu():
            out = F.grid_sample(volume, grid, mode="bicubic", padding_mode=pad, align_corners=True)
        assert out.item() == 1.0


def test_index_wide_expanded_dim():
    # (indices into an expanded dim beyond int32's range, below it)
    if 2 ** 33 > MAX_NUMEL:
        pytest.skip("more elements than this build of PyTorch allows (32-bit)")
    x = torch.arange(3.0, device="vk")[1:2].expand(2 ** 33)
    with on_gpu():
        assert x[torch.tensor([5, 2 ** 31 - 2, -1], device="vk")].tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_autocast(dtype):
    # (CUDA's policy: products in the autocast dtype, exp and sums in float32,
    # mixed inputs promoted; under checkpointing too, as PyTorch's test)
    from torch.utils.checkpoint import checkpoint

    a, b = make((3, 3), torch.float32).to("vk"), make((3, 3), torch.float32, seed=1).to("vk")
    with torch.autocast("vk", dtype=dtype):
        assert torch.mm(a, b).dtype == dtype
        assert F.linear(a, b).dtype == dtype
        assert torch.exp(a.to(dtype)).dtype == torch.float32
        assert torch.addcmul(a, a.to(dtype), b).dtype == torch.float32
        assert torch.add(a, b).dtype == torch.float32
    assert torch.mm(a, b).dtype == torch.float32
    with torch.autocast("vk", dtype=dtype):
        torch.testing.assert_close(torch.mm(a, b).cpu().float(), torch.mm(a.cpu().to(dtype), b.cpu().to(dtype)).float(),
                                   rtol=2e-2, atol=2e-2)

    for enabled in (True, False):
        x, y, z = (make((3, 3), torch.float32, seed=s).to("vk").requires_grad_() for s in range(3))

        def foo(x, y, z):
            z = torch.mm(torch.mm(torch.mm(x, y), z), z)
            assert z.dtype == (dtype if enabled else torch.float32)
            return z

        with torch.autocast("vk", enabled=enabled, dtype=dtype):
            loss = checkpoint(foo, x, y, z, use_reentrant=False).sum()
        loss.backward()
        assert x.grad.dtype == torch.float32


def test_embedding_and_small_model_training():
    import copy

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                                torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(8 * 4 * 4, 10))
    x = make((4, 3, 8, 8), torch.float32)
    y = torch.randint(0, 10, (4,))

    def train(m, xs, ys):
        opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
        for _ in range(3):
            opt.zero_grad()
            F.cross_entropy(m(xs), ys).backward()
            opt.step()
        return [p.detach() for p in m.parameters()]

    vk_model = copy.deepcopy(model).to("vk")
    got = train(vk_model, x.to("vk"), y.to("vk"))
    want = train(copy.deepcopy(model), x, y)
    for a, b in zip(got, want):
        check(a, b, rtol=1e-3, atol=1e-3)
    emb = make((10, 4), torch.float32)
    idx = torch.tensor([[1, 3, 3], [9, 0, 1]])
    compare_with_cpu(lambda w: F.embedding(idx.to(w.device), w), emb)


def test_distances():
    x1, x2 = make((2, 5, 4), torch.float32), make((2, 6, 4), torch.float32, 1)
    for p in [1.0, 2.0, 3.0, float("inf")]:
        compare_with_cpu(lambda a, b: torch.cdist(a, b, p, compute_mode="donot_use_mm_for_euclid_dist"), x1, x2)
    compare_with_cpu(lambda a: F.pdist(a, 2.0), x1[0])
    compare_with_cpu(lambda a: F.pdist(a, 1.5), x1[0])


def test_fractional_max_pool_rrelu_embedding_bag():
    x = make((2, 3, 9, 10), torch.float32)
    samples = torch.rand(2, 3, 2, generator=torch.Generator().manual_seed(5))
    compare_with_cpu(lambda t: F.fractional_max_pool2d(t, 3, output_size=(4, 5), _random_samples=samples.to(t.device)), x)
    x3 = make((1, 2, 6, 7, 8), torch.float32)
    s3 = torch.rand(1, 2, 3, generator=torch.Generator().manual_seed(6))
    compare_with_cpu(lambda t: F.fractional_max_pool3d(t, 2, output_size=(3, 4, 5), _random_samples=s3.to(t.device)), x3)
    compare_with_cpu(lambda t: F.rrelu(t, training=False), x)
    with on_gpu():
        y = F.rrelu(x.to("vk"), 0.1, 0.3, training=True).cpu()
    ratio = (y / x)[x < 0]
    assert ratio.min() >= 0.1 - 1e-6 and ratio.max() <= 0.3 + 1e-6 and torch.equal(y[x >= 0], x[x >= 0])
    w = make((10, 4), torch.float32)
    idx = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9])
    off = torch.tensor([0, 4, 4, 6])
    for mode in ["sum", "mean", "max"]:
        compare_with_cpu(lambda w: F.embedding_bag(idx.to(w.device), w, off.to(w.device), mode=mode), w)
    psw = torch.rand(8)
    compare_with_cpu(lambda w: F.embedding_bag(idx.to(w.device), w, off.to(w.device), mode="sum",
                                               per_sample_weights=psw.to(w.device)), w)


def test_antialiased_upsample():
    x = make((2, 3, 12, 9), torch.float32)
    for mode in ["bilinear", "bicubic"]:
        compare_with_cpu(lambda t: F.interpolate(t, size=(5, 4), mode=mode, antialias=True), x)


def test_uint8_resize_matches_cpu_exactly():
    # the CPU's fixed-point separable kernel: width pass, height pass, int16 weights
    torch.manual_seed(0)
    x = torch.randint(0, 256, (2, 3, 13, 17), dtype=torch.uint8)
    for mode, aa, ac, size in itertools.product(("bilinear", "bicubic"), (False, True), (False, True),
                                                [(7, 9), (26, 40), (13, 5), (3, 34)]):
        want = F.interpolate(x, size=size, mode=mode, antialias=aa, align_corners=ac)
        with on_gpu():
            got = F.interpolate(x.to("vk"), size=size, mode=mode, antialias=aa, align_corners=ac)
        assert torch.equal(got.cpu(), want), (mode, aa, ac, size)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_rms_norm_and_robust_loss_backward_kernels(dtype):
    # rms_norm forward/backward and smooth_l1/huber backward as single kernels
    torch.manual_seed(0)
    tol = dict(rtol=2e-2, atol=2e-2) if dtype == torch.float16 else dict(rtol=1e-4, atol=1e-5)
    x, w, g = torch.randn(6, 33, dtype=dtype), torch.randn(33, dtype=dtype), torch.randn(6, 33, dtype=dtype)
    outs = []
    for dev in ("cpu", "vk"):
        xx, ww = x.clone().to(dev).requires_grad_(True), w.clone().to(dev).requires_grad_(True)
        ctx = on_gpu() if dev == "vk" else contextlib.nullcontext()
        with ctx:
            y = F.rms_norm(xx, (33,), ww, 1e-5)
            y.backward(g.to(dev))
        outs.append([t.detach().cpu().float() for t in (y, xx.grad, ww.grad)])
    for a, b in zip(*outs):
        torch.testing.assert_close(b, a, **tol)
    t = torch.randn(6, 33)
    for red, param in (("mean", 1.0), ("sum", 0.5), ("none", 0.0)):
        for fn in (lambda a: F.smooth_l1_loss(a, t.to(a.device), reduction=red, beta=param),
                   lambda a: F.huber_loss(a, t.to(a.device), reduction=red, delta=param or 1.0)):
            grads = []
            for dev in ("cpu", "vk"):
                xx = x.float().clone().to(dev).requires_grad_(True)
                ctx = on_gpu() if dev == "vk" else contextlib.nullcontext()
                with ctx:
                    out = fn(xx)
                    out.backward(torch.ones_like(out))
                grads.append(xx.grad.cpu())
            torch.testing.assert_close(grads[1], grads[0])


_ELEMENTWISE_LOSSES = {
    "mse": lambda a, t, r: F.mse_loss(a, t, reduction=r),
    "smooth_l1": lambda a, t, r: F.smooth_l1_loss(a, t, reduction=r, beta=0.7),
    "smooth_l1_beta0": lambda a, t, r: F.smooth_l1_loss(a, t, reduction=r, beta=0.0),
    "huber": lambda a, t, r: F.huber_loss(a, t, reduction=r, delta=1.3),
    "bce_with_logits": lambda a, t, r: F.binary_cross_entropy_with_logits(a, t.sigmoid(), reduction=r),
    "bce_with_logits_weights": lambda a, t, r: F.binary_cross_entropy_with_logits(
        a, t.sigmoid(), weight=t.abs()[:1], pos_weight=t.abs()[0] + 0.5, reduction=r),
}


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("name", list(_ELEMENTWISE_LOSSES))
def test_elementwise_losses_in_one_kernel(name, dtype, reduction):
    # (the loss of each element by one binary kernel, the CPU's formula, then
    # the mean or sum (M119): values and gradients as the CPU's, a broadcast
    # target, and 2 launches for a mean or sum where the decompositions took
    # 10 or more)
    fn = _ELEMENTWISE_LOSSES[name]
    x = make((37, 50), torch.float32, 1).to(dtype)
    t = make((37, 50), torch.float32, 2).to(dtype)
    if name.startswith("bce"):
        x[0, :4] = torch.tensor([-200.0, 200.0, 0.0, -0.0]).to(dtype)  # (log_sigmoid's tails)
    res = []
    for dev in ("cpu", "vk"):
        xd = x.to(dev).detach().requires_grad_()  # (a leaf on each device)
        with on_gpu() if dev == "vk" else contextlib.nullcontext():
            y = fn(xd, t.to(dev), reduction)
            y.backward(torch.ones_like(y))
        res.append((y.detach().cpu(), xd.grad.cpu()))
    (y_c, g_c), (y_v, g_v) = res
    assert y_v.dtype == y_c.dtype and y_v.shape == y_c.shape
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y_v, y_c, **tol)
    torch.testing.assert_close(g_v, g_c, **tol)
    # (beta = 0 is l1_loss in torch.nn.functional, not smooth_l1_loss)
    if not name.endswith(("weights", "beta0")) and reduction != "none":
        xv, tv_ = x.to("vk"), t.to("vk")
        if name.startswith("bce"):
            tv_ = tv_.sigmoid()
            fn2 = lambda: F.binary_cross_entropy_with_logits(xv, tv_, reduction=reduction)
        else:
            fn2 = lambda: fn(xv, tv_, reduction)
        _, n = launches(fn2)
        assert n == 2, n
    # a broadcast target (not for BCE: torch.nn.functional requires equal sizes)
    if name.startswith("bce"):
        return
    tb = t[:1]
    with on_gpu():
        got = fn(x.to("vk"), tb.to("vk"), reduction)
    torch.testing.assert_close(got.cpu(), fn(x, tb, reduction), **tol)


_CONV16_CASES = [
    # (input shape, weight shape, stride, padding, dilation, groups, transposed, bias)
    ((2, 64, 14, 14), (64, 64, 3, 3), 1, 1, 1, 1, False, False),     # ResNet's 3 x 3 blocks
    ((2, 64, 14, 14), (128, 64, 3, 3), 2, 1, 1, 1, False, True),     # stride 2, with a bias
    ((2, 128, 4, 4), (128, 128, 3, 3), 1, 1, 1, 1, False, False),    # few positions, long k
    ((2, 3, 32, 32), (16, 3, 7, 7), 2, 3, 1, 1, False, False),       # the stem
    ((2, 32, 9, 9), (64, 32, 1, 1), 1, 0, 1, 1, False, True),        # 1 x 1
    ((2, 32, 9, 9), (12, 32, 1, 1), 1, 0, 1, 1, False, False),       # 1 x 1, 12 outputs (pointwise in float32)
    ((2, 32, 10, 10), (64, 8, 3, 3), 1, 1, 1, 4, False, False),      # grouped
    ((3, 64, 9, 11), (64, 16, 3, 3), 2, 1, 1, 4, False, True),      # grouped, 16 a group (gwgrp, M194)
    ((3, 64, 9, 11), (64, 8, 3, 3), 1, 1, 1, 8, False, False),      # grouped, 8 a group (gwgrp8, M204)
    ((2, 16, 10, 10), (16, 1, 3, 3), 1, 1, 1, 16, False, True),      # depthwise
    ((2, 24, 11, 9), (48, 24, 3, 3), 2, 1, 2, 1, False, False),      # dilated
    ((2, 32, 7, 7), (32, 16, 4, 4), 2, 1, 1, 1, True, True),         # transposed
    ((2, 16, 50), (24, 16, 5), 1, 2, 1, 1, False, True),             # 1-D
    ((1, 8, 6, 7, 5), (16, 8, 3, 3, 3), 1, 1, 1, 1, False, False),   # 3-D
    ((1, 64, 16, 16), (64, 64, 3, 3), 1, 1, 1, 1, False, False),     # one sample
    # 1 x 1 on the pointwise routes (M192): 8 and 16 outputs forward, and
    # weight gradients summed over the batch (whole, split along k, and with
    # 8 inputs, which the float32 product runs as vectors)
    ((2, 32, 9, 9), (8, 32, 1, 1), 1, 0, 1, 1, False, True),
    ((2, 48, 9, 9), (16, 48, 1, 1), 1, 0, 1, 1, False, True),
    ((4, 16, 28, 28), (96, 16, 1, 1), 1, 0, 1, 1, False, False),
    ((4, 128, 14, 14), (256, 128, 1, 1), 1, 0, 1, 1, False, True),
    ((2, 32, 64, 64), (64, 32, 1, 1), 1, 0, 1, 1, False, False),
    ((4, 8, 28, 28), (64, 8, 1, 1), 1, 0, 1, 1, False, False),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize("case", range(len(_CONV16_CASES)))
def test_conv16_bits_of_the_float32_route(dtype, case):
    # (M190: where 16-bit products run on gemmsg's 16-bit instances, a 16-bit
    # convolution and its gradients keep their columns and products 16-bit,
    # with the bits of the float32 route of widened copies they replace,
    # rounded once; that is the route everywhere else too, but for
    # cooperative matrices and Arm's gemm4s, whose 16-bit products sum
    # differently)
    if tv._native.capabilities() & (16 | 32) or "Mali" in tv._native.device_name():
        pytest.skip("16-bit products on cooperative matrices or gemm4s")
    xs, ws, stride, pad, dil, groups, transposed, use_bias = _CONV16_CASES[case]
    gen = torch.Generator().manual_seed(case)
    x = torch.randn(xs, generator=gen).to(dtype).to("vk")
    w = (torch.randn(ws, generator=gen) / 4).to(dtype).to("vk")
    co = ws[1] * groups if transposed else ws[0]
    b = torch.randn(co, generator=gen).to(dtype).to("vk") if use_bias else None
    k = len(xs) - 2
    conv = torch.ops.aten.convolution
    args = ([stride] * k, [pad] * k, [dil] * k, transposed, [0] * k, groups)
    y = conv(x, w, b, *args)
    y32 = conv(x.float(), w.float(), None if b is None else b.float(), *args).to(dtype)
    assert torch.equal(y.cpu(), y32.cpu())
    g = torch.randn(y.shape, generator=gen).to(dtype).to("vk")
    mask = [True, True, use_bias]
    got = torch.ops.aten.convolution_backward(g, x, w, [co] if use_bias else None, *args, mask)
    want = torch.ops.aten.convolution_backward(g.float(), x.float(), w.float(), [co] if use_bias else None, *args,
                                               mask)
    for a, e, m in zip(got, want, mask):
        if m:
            assert a.dtype == dtype and torch.equal(a.cpu(), e.to(dtype).cpu())


@pytest.mark.parametrize("route", ["gemmsg", "gemmsg1x1"])
def test_conv16_gemmsg_switched_on(route):
    # TORCH_VK_CONV16=gemmsg (every convolution) and gemmsg1x1 (1 x 1 ones
    # only): the route above where it is not the default (gemmsg on AMD,
    # M190; gemmsg1x1 on Intel, M239), the same bits, in a subprocess
    if tv._native.capabilities() & (16 | 32) or "Mali" in tv._native.device_name():
        pytest.skip("16-bit products on cooperative matrices or gemm4s")
    name = tv._native.device_name()
    if route == "gemmsg" and any(s in name for s in ("AMD", "Radeon")):
        pytest.skip("the default on AMD")
    if route == "gemmsg1x1" and "Intel" in name:
        pytest.skip("the default on Intel")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__, "-k",
                          "test_conv16_bits_of_the_float32_route"],
                         env=dict(os.environ, TORCH_VK_CONV16=route), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


DIRECT_CONV_SCRIPT = r"""
import os, torch, torch.nn.functional as F, torch_vulkan as tv
if os.environ["TORCH_VK_CONV"] == "direct" and tv._native.kernel_subgroup_size("conv4s_f32_d1_r8n1") != 16:
    print("skip")
    raise SystemExit
torch.manual_seed(0)
worst = 0.0
convs = [F.conv1d, F.conv2d, F.conv3d]
def check(got, want, mag, dtype):
    # float32 sums of the same products in another order (and fused), plus
    # one rounding to dtype
    global worst
    eps = 0.0 if dtype == torch.float32 else torch.finfo(dtype).eps
    err = (got.cpu().double() - want).abs()
    tol = eps * want.abs() + 2**-20 * mag + 2**-30
    worst = max(worst, float((err / tol).max()))
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    cases = [
        # n, cin, cout, kernel, padding, dilation, groups, spatial
        (1, 16, 24, 11, 5, 1, 1, (301,)),
        (1, 8, 20, 7, 9, 3, 1, (150,)),
        (2, 6, 9, 3, 1, 5, 3, (67,)),
        (1, 5, 3, 16, 0, 1, 1, (200,)),
        (1, 4, 17, 1, 0, 1, 1, (33,)),
        (2, 4, 6, 2, (0,), 2, 2, (129,)),
        (1, 3, 8, 3, 1, 1, 1, (20, 23)),
        (2, 4, 6, (3, 5), (2, 1), (1, 2), 2, (11, 19)),
        (1, 2, 4, 3, 1, 1, 1, (5, 6, 13)),
    ]
    for n, cin, cout, k, pad, dil, groups, spatial in cases:
        dims = len(spatial)
        ks = k if isinstance(k, tuple) else (k,) * dims
        x = torch.randn((n, cin) + spatial).to(dtype)
        w = torch.randn((cout, cin // groups) + ks).to(dtype)
        b = torch.randn(cout).to(dtype)
        conv = convs[dims - 1]
        for bias in (b, None):
            want = conv(x.double(), w.double(), None if bias is None else bias.double(), 1, pad, dil, groups)
            mag = conv(x.double().abs(), w.double().abs(), None if bias is None else bias.double().abs(), 1, pad, dil, groups)
            got = conv(x.to("vk"), w.to("vk"), None if bias is None else bias.to("vk"), 1, pad, dil, groups)
            check(got, want, mag, dtype)
    # transposed convolutions by phases: stride-1 convolutions with cropped inputs
    x, w = torch.randn(1, 8, 40).to(dtype), torch.randn(8, 4, 20).to(dtype)
    want = F.conv_transpose1d(x.double(), w.double(), None, 10, 5)
    mag = F.conv_transpose1d(x.double().abs(), w.double().abs(), None, 10, 5)
    check(F.conv_transpose1d(x.to("vk"), w.to("vk"), None, 10, 5), want, mag, dtype)
assert not tv.fallback_counts(), tv.fallback_counts()
print(worst)
"""


@pytest.mark.parametrize("route", ["direct", "im2col"])
def test_direct_conv(route):
    # shaders/conv4s.slang (TORCH_VK_CONV=direct: wherever the GPU runs
    # 16-lane subgroups, by default on Intel and for some 16-bit cases on
    # Mali): stride-1 convolutions reading the padded input in place, float32
    # sums rounded once; and the same through im2col columns, which the
    # direct kernel otherwise takes on those GPUs
    out = subprocess.run([sys.executable, "-c", DIRECT_CONV_SCRIPT], env=dict(os.environ, TORCH_VK_CONV=route),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    last = last_line(out.stdout)
    if last == "skip":
        pytest.skip("no 16-lane subgroups with shuffles")
    assert float(last) <= 1.0


WIDE_CONV_SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
if tv._native.kernel_subgroup_size("conv4s_f32_d1_r8n1") != 16:
    print("skip")
    raise SystemExit
torch.manual_seed(0)
h = hashlib.sha1()
for dtype in (torch.float32, torch.bfloat16):
    for n, cin, cout, spatial, dil in [(2, 64, 64, (40, 48), 1), (2, 96, 64, (33, 41), 2), (1, 64, 80, (4099,), 1)]:
        dims = len(spatial)
        conv = F.conv2d if dims == 2 else F.conv1d
        x = torch.randn((n, cin) + spatial).to(dtype).to("vk")
        w = (torch.randn((cout, cin) + (3,) * dims) / 16).to(dtype).to("vk")
        y = conv(x, w, None, 1, dil, dil)
        g = torch.randn(y.shape).to(dtype).to("vk")
        dx = torch.ops.aten.convolution_backward(g, x, w, None, [1] * dims, [dil] * dims, [dil] * dims, False,
                                                 [0] * dims, 1, [True, False, False])[0]
        for t in (y, dx):
            h.update(t.cpu().float().numpy().tobytes())
assert not tv.fallback_counts(), tv.fallback_counts()
print(h.hexdigest())
"""


def test_direct_conv_wide():
    # 3 inner taps and 64 or more input channels, which take im2col columns
    # on Intel by default (M270): the same bits as the direct kernel
    # (TORCH_VK_CONV=direct), forward and input gradient, both of whose
    # float32 sums run in the same order
    outs = []
    for route in ("direct", "im2col"):
        out = subprocess.run([sys.executable, "-c", WIDE_CONV_SCRIPT], env=dict(os.environ, TORCH_VK_CONV=route),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        outs.append(last_line(out.stdout))
    if outs[0] == "skip":
        pytest.skip("no 16-lane subgroups with shuffles")
    assert outs[0] == outs[1]


SEG_CONV_SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
torch.manual_seed(0)
h, launched = hashlib.sha1(), 0
for dtype in (torch.float32, torch.bfloat16):
    for n, cin, cout, hw, stride, dil, bias in [(3, 24, 40, (13, 11), 1, 1, True), (8, 64, 64, (7, 7), 1, 1, False),
                                               (5, 32, 48, (9, 17), 2, 2, True), (2, 16, 24, (30, 40), 2, 1, False),
                                               (3, 19, 37, (11, 9), 1, 1, True), (2, 21, 33, (5, 3), 1, 1, False)]:
        x = torch.randn((n, cin) + hw).to(dtype).to("vk")
        w = (torch.randn(cout, cin, 3, 3) / 16).to(dtype).to("vk")
        b = torch.randn(cout).to(dtype).to("vk") if bias else None
        before = tv._native.dispatch_count()
        y = F.conv2d(x, w, b, stride, dil, dil)
        launched += tv._native.dispatch_count() - before
        g = torch.randn(y.shape).to(dtype).to("vk")
        dx = torch.ops.aten.convolution_backward(g, x, w, None, [stride] * 2, [dil] * 2, [dil] * 2, False, [0, 0], 1,
                                                 [True, False, False])[0]
        for t in (y, dx):
            h.update(t.cpu().float().numpy().tobytes())
assert not tv.fallback_counts(), tv.fallback_counts()
print(launched, h.hexdigest())
"""


def test_conv_segmented_store():
    # im2col convolutions' products written as [N, Co, L] in place
    # (TORCH_VK_CONV_SEG=1, gemmsg.slang's SEG; by default on Intel, M273):
    # the same bits as the product and its transposing copy (=0), forward
    # with and without bias and input gradient, odd and 7 x 7 outputs,
    # stride and dilation, odd channel and position counts (partial tiles:
    # 37 rows, 297 columns); no more launches
    outs = []
    for mode in ("0", "1"):
        out = subprocess.run([sys.executable, "-c", SEG_CONV_SCRIPT], env=dict(os.environ, TORCH_VK_CONV_SEG=mode),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        outs.append(last_line(out.stdout).split())
    assert outs[0][1] == outs[1][1]
    assert int(outs[1][0]) <= int(outs[0][0])


NORM_ROWS_SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
torch.manual_seed(0)
h, digests = hashlib.sha1(), []
dtypes = [torch.float32, torch.float16, torch.bfloat16] + ([torch.float64] if tv._native.capabilities() & 1 else [])
for dtype in dtypes:
    # (and rows enough that a workgroup takes several: 256 workgroups where
    # the weight and bias are kept, M277)
    for m, n in [(5 if n < 2048 else 3, n) for n in [1, 3, 255, 256, 257, 511, 512, 513, 777, 1023, 1024, 1025, 2047,
                                                     2048, 2049, 3001, 4095, 4096, 4097, 5000]] + [(777, 100),
                                                                                                    (600, 1000),
                                                                                                    (300, 2048)]:
        x = (torch.randn(m, n) * 3 + 1).to(dtype)
        x[0, :: max(1, n // 7)] = 0.0
        g = torch.randn(m, n).to(dtype)
        for params in ("none", "own", "float32"):
            pt = dtype if params == "own" else torch.float32
            w = (torch.randn(n) + 1).to(pt).to("vk") if params != "none" else None
            b = torch.randn(n).to(pt).to("vk") if params != "none" else None
            if params == "float32" and dtype in (torch.float32, torch.float64):
                continue
            xv = x.to("vk").requires_grad_()
            y, mean, rstd = torch.ops.aten.native_layer_norm(xv, [n], w, b, 1e-5)
            gx, gw, gb = torch.ops.aten.native_layer_norm_backward(g.to("vk"), xv, [n], mean, rstd, w, b,
                                                                  [True, w is not None, b is not None])
            r = F.rms_norm(xv, (n,), w, 1e-6)
            (rx,) = torch.autograd.grad(r, xv, g.to("vk"))
            for t in (y, mean, rstd, gx, gw, gb, r, rx):
                if t is not None:
                    h.update(t.detach().cpu().double().numpy().tobytes())
            digests.append(h.hexdigest()[:8])
assert not tv.fallback_counts(), tv.fallback_counts()
print(" ".join(digests))
"""


def test_norm_rows_in_registers_and_subgroup_sums_same_bits():
    # Layer norm and RMS norm with each thread's values of a row kept in
    # registers, read once (TORCH_VK_NORM_ROWS=1, layernorm.slang's ROWS;
    # M275; up to 8 values a thread with the weight and bias read once for
    # all of a workgroup's rows, M277), and with the row sums' steps below the subgroup size taken by
    # subgroup shuffles (TORCH_VK_NORM_SG=1, layernormsg.slang, for rows of
    # up to 3072 values; M276), both on by default on Intel, give the same bits as the passes over memory
    # and the sums in shared memory (both =0), alone and together: forward
    # (output, mean, rstd) and backward (input, weight and bias gradients),
    # row lengths around each ROWS step (256, 512, 1024, 2048, 4096 values)
    # and past the last, odd lengths, float32, float16, bfloat16 (and
    # float64), without parameters, with parameters of x's type and with
    # float32 parameters for 16-bit x. Not forced on AMD, where both stay
    # off until timed there.
    if tv._native.vendor_id() == 0x1002:
        pytest.skip("not forced on AMD: M275's and M276's paths are off there until timed")
    sg = tv._native.kernel_subgroup_size("layernormsg_f32") != 0
    outs = []
    for rows, sums in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")):
        env = dict(os.environ, TORCH_VK_NORM_ROWS=rows, TORCH_VK_NORM_SG=sums)
        if sums == "1":
            env["TORCH_VK_TRACE"] = "1"
        out = subprocess.run([sys.executable, "-c", NORM_ROWS_SCRIPT], env=env, capture_output=True, text=True,
                             timeout=900)
        assert out.returncode == 0, out.stderr[-2000:]
        if sums == "1":
            # (where the device cannot run it with a fixed subgroup size, the
            # shared-memory kernels)
            assert ("layernormsg_" in out.stderr) == sg
        outs.append(last_line(out.stdout).split())
    for i in range(1, len(outs)):
        first = next((j for j, (a, b) in enumerate(zip(outs[0], outs[i])) if a != b), None)
        assert outs[0] == outs[i], f"run {i}: first differing case: {first}"

STRIDE2_SCRIPT = r"""
import torch, torch.nn.functional as F, torch_vulkan as tv
if tv._native.kernel_subgroup_size("conv4s_f32_s2_r8n1") != 16 or "Mali" in tv._native.device_name():
    print("skip")  # (Mali's tile, 8 columns a lane, has no s2 variant)
    raise SystemExit
torch.manual_seed(0)
worst, differ = 0.0, []
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    # n, cin, cout, kernel, padding, groups, spatial (each over 2048 output
    # positions at stride 1 and 8 or more columns at stride 2: both direct)
    for n, cin, cout, k, pad, groups, spatial in [(2, 32, 32, 3, 1, 4, (41, 40)), (3, 16, 24, 3, 0, 8, (36, 37)),
                                                  (2, 6, 10, 5, 2, 2, (33, 35)), (2, 3, 8, 7, 3, 1, (48, 50)),
                                                  (1, 8, 12, (3, 5), (1, 2), 1, (45, 47))]:
        x = torch.randn((n, cin) + spatial).to(dtype)
        w = (torch.randn((cout, cin // groups) + ((k, k) if isinstance(k, int) else k)) / 4).to(dtype)
        b = torch.randn(cout).to(dtype)
        for bias in (b, None):
            bd = None if bias is None else bias.double()
            want = F.conv2d(x.double(), w.double(), bd, 2, pad, 1, groups)
            mag = F.conv2d(x.double().abs(), w.double().abs(), None if bias is None else bd.abs(), 2, pad, 1, groups)
            bv = None if bias is None else bias.to("vk")
            got = F.conv2d(x.to("vk"), w.to("vk"), bv, 2, pad, 1, groups).cpu()
            # (the stride-1 kernel's sums at the even positions: the same order)
            if not torch.equal(got, F.conv2d(x.to("vk"), w.to("vk"), bv, 1, pad, 1, groups).cpu()[:, :, ::2, ::2]):
                differ.append((dtype, n, cin, cout, k))
            eps = 0.0 if dtype == torch.float32 else torch.finfo(dtype).eps
            tol = eps * want.abs() + 2**-20 * mag + 2**-30
            worst = max(worst, float(((got.double() - want).abs() / tol).max()))
assert not differ, differ
assert not tv.fallback_counts(), tv.fallback_counts()
print(worst)
"""


def test_direct_conv_stride2():
    # conv4s.slang's s2 variant (TORCH_VK_CONV4S_S2=1; by default on Intel,
    # grouped and with few input channels, M205): stride 2 reading the padded input in
    # place, with the bits of the stride-1 kernel's outputs at the even
    # positions; grouped and not, 3 x 3 to 7 x 7 and 3 x 5, odd sizes, with
    # and without padding and a bias
    out = subprocess.run([sys.executable, "-c", STRIDE2_SCRIPT],
                         env=dict(os.environ, TORCH_VK_CONV="direct", TORCH_VK_CONV4S_S2="1"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    last = last_line(out.stdout)
    if last == "skip":
        pytest.skip("no 16-lane subgroups with shuffles")
    assert float(last) <= 1.0


TILE_BITS_SCRIPT = r"""
import hashlib, torch, torch.nn.functional as F, torch_vulkan as tv
if tv._native.kernel_subgroup_size("conv4s_f32_d1_r8n1") != 16:
    print("skip")
    raise SystemExit
torch.manual_seed(0)
h = hashlib.sha256()
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    # (each over 2048 output positions, the direct kernel's minimum)
    for n, cin, cout, k, pad, dil, spatial in [(2, 7, 13, 3, 1, 1, (40, 64)), (1, 5, 9, 5, 2, 2, (40, 64)),
                                               (2, 3, 21, 7, 3, 1, (1500,)), (1, 2, 5, 3, 1, 1, (6, 10, 40))]:
        conv = [F.conv1d, F.conv2d, F.conv3d][len(spatial) - 1]
        x = torch.randn((n, cin) + spatial).to(dtype).to("vk")
        w = torch.randn((cout, cin) + (k,) * len(spatial)).to(dtype).to("vk")
        b = torch.randn(cout).to(dtype).to("vk")
        h.update(conv(x, w, b, 1, pad, dil).cpu().view(torch.uint8).numpy().tobytes())
assert not tv.fallback_counts(), tv.fallback_counts()
print(h.hexdigest())
"""


def test_direct_conv_tiles_same_bits():
    # conv4s.slang's tiles (TORCH_VK_CONV4S_TILE; r4n1 for 16-bit storage on
    # Intel, M193) sum each output in the same order: the same bits from each
    digests = set()
    for tile in ("r8n1", "r4n1", "r4n2"):
        out = subprocess.run([sys.executable, "-c", TILE_BITS_SCRIPT],
                             env=dict(os.environ, TORCH_VK_CONV="direct", TORCH_VK_CONV4S_TILE=tile),
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        last = last_line(out.stdout)
        if last == "skip":
            pytest.skip("no 16-lane subgroups with shuffles")
        digests.add(last)
    assert len(digests) == 1, digests


GW_ROWS_T_SCRIPT = r"""
import sys, hashlib, torch
sys.path.insert(0, %r)
import torch_vulkan as tv
from _util import make
# 3 x 3 weight gradients (stride 1, padding 1, and one with dilation 2 and no
# padding); each printed as its error against float64, relative to the same
# gradient of |x| and |g|, and its digest
for dt in (torch.float32, torch.bfloat16):
    for (N, C, Co, H, W, pad, dil) in ((8, 16, 24, 14, 14, 1, 1), (3, 7, 5, 9, 11, 1, 1), (2, 12, 8, 10, 10, 0, 2), (4, 32, 32, 7, 7, 1, 1)):
        x, g = make((N, C, H, W), dt), make((N, Co, (H + 2 * pad - 2 * dil), (W + 2 * pad - 2 * dil)), dt, 1)
        w = make((Co, C, 3, 3), dt, 2)
        args = ([1, 1], [pad, pad], [dil, dil], False, [0, 0], 1, [False, True, False])
        gw = torch.ops.aten.convolution_backward(g.to("vk"), x.to("vk"), w.to("vk"), None, *args)[1].cpu()
        ref = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), None, *args)[1]
        scale = torch.ops.aten.convolution_backward(g.double().abs(), x.double().abs(), w.double(), None, *args)[1]
        err = ((gw.double() - ref).abs() / scale.clamp_min(1e-30)).max().item()
        bits = gw.view(torch.int16) if dt == torch.bfloat16 else gw.view(torch.int32)
        print(dt, N, C, Co, H, W, pad, dil, "%%.3e" %% err, hashlib.sha1(bits.numpy().tobytes()).hexdigest()[:12])
print("ok")
"""


def test_conv_weight_grad_rows_transposed():
    # TORCH_VK_GW_ROWS_T=1: a 3 x 3 weight gradient that would take the
    # columns route builds im2col rows and reads them transposed in the
    # columns' product (M267, AMD's default); =0: the columns gathered by a
    # strided copy. The same k in the same order: errors against float64 no
    # worse (in practice the same), and with 1 the trace shows im2col rather
    # than the gather.
    script = GW_ROWS_T_SCRIPT % os.path.dirname(__file__)
    res = {}
    for mode in ("0", "1"):
        out = subprocess.run([sys.executable, "-c", script],
                             env=dict(os.environ, TORCH_VK_GW_ROWS_T=mode, TORCH_VK_GW_ROWS_S1="0"),
                             capture_output=True, text=True, timeout=900)
        assert out.returncode == 0, out.stderr[-2000:]
        assert last_line(out.stdout) == "ok"
        res[mode] = [s.split() for s in out.stdout.splitlines()[:-1]]
    for a, b in zip(res["0"], res["1"]):
        assert a[:8] == b[:8]
        limit = 1e-5 if a[0] == "torch.float32" else 1e-2
        assert float(b[8]) <= max(float(a[8]) * 1.5, limit * 1e-2) and float(b[8]) < limit, (a, b)
    script = ("import torch, torch_vulkan as tv, sys\n"
              "x = torch.randn(4, 16, 12, 12).to('vk'); g = torch.randn(4, 24, 12, 12).to('vk')\n"
              "w = torch.randn(24, 16, 3, 3).to('vk')\n"
              "tv.synchronize(); print('--', file=sys.stderr, flush=True)\n"
              "torch.ops.aten.convolution_backward(g, x, w, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1,"
              " [False, True, False]); tv.synchronize()\n")
    out = subprocess.run([sys.executable, "-c", script],
                         env=dict(os.environ, TORCH_VK_GW_ROWS_T="1", TORCH_VK_GW_ROWS_S1="0", TORCH_VK_TRACE="1"),
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    launches = [s for s in out.stderr.split("--\n", 1)[-1].splitlines() if s.startswith("[torch_vulkan] ")]
    assert any("im2col" in s for s in launches) and not any(" copy8_" in s for s in launches), launches

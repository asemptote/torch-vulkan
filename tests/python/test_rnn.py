"""Fused LSTM and GRU cells (shaders/rnn.slang): aten::_thnn_fused_lstm_cell,
_thnn_fused_gru_cell and their backward, which nn.LSTM, nn.GRU, LSTMCell and
GRUCell call once per step on every device but the CPU. Checked against the
same formulas in float64 on the CPU (CUDA's kernels' formulas; the CPU's
own LSTM never calls these ops), then end to end against the CPU's modules."""

import pytest
import torch

import torch_vulkan as tv
from _util import HAS_FLOAT64, on_gpu

HAS16 = (tv._native.capabilities() & 12) == 12
NO16 = pytest.mark.skipif(not HAS16, reason="no 16-bit storage")
NO64 = pytest.mark.skipif(not HAS_FLOAT64, reason="this GPU has no float64 arithmetic")
DTYPES = [torch.float32, torch.float64, pytest.param(torch.float16, marks=NO16), pytest.param(torch.bfloat16, marks=NO16)]


def gen(seed):
    return torch.Generator().manual_seed(seed)


def randn(shape, seed, dtype):
    return torch.randn(shape, generator=gen(seed), dtype=torch.float64).to(dtype)


def tol(dtype):
    # 16-bit: computed in float32 and rounded once, so within an ulp or so
    # of the float64 value; float32: a few ulps of the activations
    return {torch.float32: 1e-5, torch.float64: 1e-12, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]


def same(got, want, dtype):
    assert got.dtype == dtype
    t = tol(dtype)
    torch.testing.assert_close(got.cpu().double(), want, atol=t, rtol=t)


def lstm_ref(ig, hg, cx, ib=None, hb=None):
    gates = ig + hg
    if ib is not None:
        gates = gates + ib + hb
    i, f, g, o = gates.chunk(4, 1)
    i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
    cy = f * cx + i * g
    return o * cy.tanh(), cy, torch.cat([i, f, g, o], 1)


def gru_ref(ig, hg, hx, ib=None, hb=None):
    if ib is not None:
        ig, hg = ig + ib, hg + hb
    ir, iz, in_ = ig.chunk(3, 1)
    hr, hz, hn = hg.chunk(3, 1)
    r, z = (ir + hr).sigmoid(), (iz + hz).sigmoid()
    n = (in_ + r * hn).tanh()
    return n + z * (hx - n), torch.cat([r, z, n, hx, hn], 1)


def vk(*xs):
    return [None if x is None else x.to("vk") for x in xs]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("b,h", [(1, 1), (3, 7), (5, 64), (2, 300)])
def test_lstm_cell(dtype, bias, b, h):
    ig, hg, cx = randn((b, 4 * h), 0, dtype), randn((b, 4 * h), 1, dtype), randn((b, h), 2, dtype)
    ib, hb = (randn((4 * h,), 3, dtype), randn((4 * h,), 4, dtype)) if bias else (None, None)
    want = lstm_ref(*[None if x is None else x.double() for x in (ig, hg, cx, ib, hb)])
    with on_gpu():
        got = torch.ops.aten._thnn_fused_lstm_cell(*vk(ig, hg, cx, ib, hb))
    for g, w in zip(got, want):
        same(g, w, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("grads", ["hy", "cy", "both"])
@pytest.mark.parametrize("bias", [False, True])
def test_lstm_cell_backward(dtype, grads, bias):
    b, h = 4, 33
    cx, cy = randn((b, h), 5, dtype), randn((b, h), 6, dtype)
    ws = torch.rand((b, 4 * h), generator=gen(7), dtype=torch.float64).to(dtype)
    ghy = randn((b, h), 8, dtype) if grads != "cy" else None
    gcy = randn((b, h), 9, dtype) if grads != "hy" else None
    i, f, g, o = ws.double().chunk(4, 1)
    tcy = cy.double().tanh()
    d = gcy.double() if gcy is not None else torch.zeros(b, h, dtype=torch.float64)
    go = torch.zeros(b, h, dtype=torch.float64)
    if ghy is not None:
        d = d + ghy.double() * o * (1 - tcy * tcy)
        go = ghy.double() * tcy * o * (1 - o)
    gg = torch.cat([d * g * i * (1 - i), d * cx.double() * f * (1 - f), d * i * (1 - g * g), go], 1)
    with on_gpu():
        got = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(*vk(ghy, gcy, cx, cy, ws), bias)
    same(got[0], gg, dtype)
    same(got[1], d * f, dtype)
    if bias:
        t = tol(dtype) * b * 4
        torch.testing.assert_close(got[2].cpu().double(), gg.sum(0), atol=t, rtol=t)
    else:
        assert got[2].numel() == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("b,h", [(1, 1), (3, 7), (2, 300)])
def test_gru_cell(dtype, bias, b, h):
    ig, hg, hx = randn((b, 3 * h), 10, dtype), randn((b, 3 * h), 11, dtype), randn((b, h), 12, dtype)
    ib, hb = (randn((3 * h,), 13, dtype), randn((3 * h,), 14, dtype)) if bias else (None, None)
    want = gru_ref(*[None if x is None else x.double() for x in (ig, hg, hx, ib, hb)])
    with on_gpu():
        got = torch.ops.aten._thnn_fused_gru_cell(*vk(ig, hg, hx, ib, hb))
    for g, w in zip(got, want):
        same(g, w, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bias", [False, True])
def test_gru_cell_backward(dtype, bias):
    b, h = 3, 40
    ghy = randn((b, h), 15, dtype)
    ws = torch.rand((b, 5 * h), generator=gen(16), dtype=torch.float64).to(dtype)
    r, z, n, hx, hn = ws.double().chunk(5, 1)
    g = ghy.double()
    gn = g * (1 - z) * (1 - n * n)
    gz = g * (hx - n) * z * (1 - z)
    gr = gn * hn * r * (1 - r)
    gi, gh = torch.cat([gr, gz, gn], 1), torch.cat([gr, gz, gn * r], 1)
    with on_gpu():
        got = torch.ops.aten._thnn_fused_gru_cell_backward(*vk(ghy, ws), bias)
    same(got[0], gi, dtype)
    same(got[1], gh, dtype)
    same(got[2], g * z, dtype)
    if bias:
        t = tol(dtype) * b * 4
        torch.testing.assert_close(got[3].cpu().double(), gi.sum(0), atol=t, rtol=t)
        torch.testing.assert_close(got[4].cpu().double(), gh.sum(0), atol=t, rtol=t)


def test_cells_take_views():
    # non-contiguous gates and states (transposed copies' views)
    b, h = 3, 5
    ig = randn((4 * h, b), 20, torch.float32).t()
    hg = randn((4 * h, b), 21, torch.float32).t()
    cx = randn((h, b), 22, torch.float32).t()
    want = lstm_ref(ig.double(), hg.double(), cx.double())
    with on_gpu():
        got = torch.ops.aten._thnn_fused_lstm_cell(*vk(ig, hg, cx))
    for g, w in zip(got, want):
        same(g, w, torch.float32)


def test_lstm_cell_one_launch():
    b, h = 2, 16
    ig, hg, cx = vk(randn((b, 4 * h), 0, torch.float32), randn((b, 4 * h), 1, torch.float32),
                    randn((b, h), 2, torch.float32))
    ib, hb = vk(randn((4 * h,), 3, torch.float32), randn((4 * h,), 4, torch.float32))
    torch.ops.aten._thnn_fused_lstm_cell(ig, hg, cx, ib, hb)
    n = tv._native.dispatch_count()
    torch.ops.aten._thnn_fused_lstm_cell(ig, hg, cx, ib, hb)
    assert tv._native.dispatch_count() - n == 1


@NO64
def test_mixed_dtypes_composed():
    # float32 gates with a float64 cx: not the kernel's case, composed instead
    b, h = 2, 3
    ig, hg = randn((b, 4 * h), 0, torch.float32), randn((b, 4 * h), 1, torch.float32)
    cx = randn((b, h), 2, torch.float64)
    want = lstm_ref(ig.double(), hg.double(), cx)
    got = torch.ops.aten._thnn_fused_lstm_cell(*vk(ig, hg, cx))
    torch.testing.assert_close(got[1].cpu().double(), want[1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["LSTM", "GRU"])
@pytest.mark.parametrize("bias", [False, True])
def test_modules_against_cpu(kind, bias):
    # nn.LSTM / nn.GRU, two layers, bidirectional, forward and backward
    torch.manual_seed(0)
    m = getattr(torch.nn, kind)(12, 9, num_layers=2, bias=bias, batch_first=True, bidirectional=True)
    x = torch.randn(3, 7, 12)
    want, _ = m(x)
    want.sum().backward()
    want_grads = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    mv = m.to("vk")
    xv = x.to("vk")
    with on_gpu():
        got, _ = mv(xv)
        got.sum().backward()
    torch.testing.assert_close(got.cpu(), want, atol=1e-5, rtol=1e-4)
    for p, w in zip(mv.parameters(), want_grads):
        torch.testing.assert_close(p.grad.cpu(), w, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kind", ["LSTMCell", "GRUCell"])
def test_cell_modules(kind):
    torch.manual_seed(1)
    m = getattr(torch.nn, kind)(6, 10)
    x = torch.randn(4, 6, requires_grad=True)
    want = m(x)
    want = want[0] if isinstance(want, tuple) else want
    want.square().sum().backward()
    gx = x.grad.clone()
    xv = x.detach().to("vk").requires_grad_()
    with on_gpu():
        got = m.to("vk")(xv)
        got = got[0] if isinstance(got, tuple) else got
        got.square().sum().backward()
    torch.testing.assert_close(got.cpu(), want, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(xv.grad.cpu(), gx, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# From #213 (an independent version of these cells): bit-equality with the
# composite the cells replace in float32 and float64 (the shaders compile
# with -fp-mode precise, and the kernel keeps its order of operations),
# 16-bit cells against the float32 cell, whole layers in float64 in several
# configurations, and launches per LSTM time step.


def lstm_composite(ig, hg, cx, bi, bh):
    gates = ig + hg
    if bi is not None:
        gates = gates + bi + bh
    i, f, g, o = gates.chunk(4, 1)
    i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
    cy = f * cx + i * g
    return o * cy.tanh(), cy, torch.cat([i, f, g, o], 1)


def lstm_backward_composite(ghy, gcy, cx, cy, ws):
    i, f, g, o = ws.chunk(4, 1)
    tcy = cy.tanh()
    gcy = gcy if gcy is not None else torch.zeros_like(cy)
    go = torch.zeros_like(o)
    if ghy is not None:
        gcy = gcy + ghy * o * (1 - tcy * tcy)
        go = ghy * tcy * o * (1 - o)
    return torch.cat([gcy * g * i * (1 - i), gcy * cx * f * (1 - f), gcy * i * (1 - g * g), go], 1), gcy * f


def gru_composite(ig, hg, hx, bi, bh):
    if bi is not None:
        ig, hg = ig + bi, hg + bh
    ir, iz, in_ = ig.chunk(3, 1)
    hr, hz, hn = hg.chunk(3, 1)
    r = (ir + hr).sigmoid()
    z = (iz + hz).sigmoid()
    n = (in_ + r * hn).tanh()
    return n + z * (hx - n), torch.cat([r, z, n, hx, hn], 1)


def gru_backward_composite(ghy, ws):
    r, z, n, hx, hn = ws.chunk(5, 1)
    gn = ghy * (1 - z) * (1 - n * n)
    gz = ghy * (hx - n) * z * (1 - z)
    gr = gn * hn * r * (1 - r)
    return torch.cat([gr, gz, gn], 1), torch.cat([gr, gz, gn * r], 1), ghy * z


def rand(shape, dtype, seed):
    return torch.randn(shape, generator=gen(seed), dtype=torch.float64).to(dtype).to("vk")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("B,H", [(1, 1), (5, 7), (64, 768), (3, 300)])
def test_lstm_cell_composite_bits(dtype, bias, B, H):
    # the composite's bits, in one launch forward and one backward (plus the
    # bias gradient's sum)
    ig, hg = rand((B, 4 * H), dtype, 1) * 2, rand((B, 4 * H), dtype, 2) * 2
    cx = rand((B, H), dtype, 3)
    bi, bh = (rand((4 * H,), dtype, 4), rand((4 * H,), dtype, 5)) if bias else (None, None)
    with on_gpu():
        before = tv._native.dispatch_count()
        hy, cy, ws = torch.ops.aten._thnn_fused_lstm_cell(ig, hg, cx, bi, bh)
        assert tv._native.dispatch_count() - before == 1
        want = lstm_composite(ig, hg, cx, bi, bh)
        for got, w in zip((hy, cy, ws), want):
            assert torch.equal(got.cpu(), w.cpu())
        ghy, gcy = rand((B, H), dtype, 6), rand((B, H), dtype, 7)
        for gh, gc in ((ghy, gcy), (ghy, None), (None, gcy)):
            before = tv._native.dispatch_count()
            gg, gcx, gb = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(gh, gc, cx, cy, ws, bias)
            assert tv._native.dispatch_count() - before == (2 if bias else 1)
            wg, wcx = lstm_backward_composite(gh, gc, cx, cy, ws)
            assert torch.equal(gg.cpu(), wg.cpu()) and torch.equal(gcx.cpu(), wcx.cpu())
            if bias:
                torch.testing.assert_close(gb.cpu(), wg.sum(0).cpu())
            else:
                assert gb.numel() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("B,H", [(1, 1), (5, 7), (64, 512)])
def test_gru_cell_composite_bits(dtype, bias, B, H):
    ig, hg = rand((B, 3 * H), dtype, 1) * 2, rand((B, 3 * H), dtype, 2) * 2
    hx = rand((B, H), dtype, 3)
    bi, bh = (rand((3 * H,), dtype, 4), rand((3 * H,), dtype, 5)) if bias else (None, None)
    with on_gpu():
        before = tv._native.dispatch_count()
        hy, ws = torch.ops.aten._thnn_fused_gru_cell(ig, hg, hx, bi, bh)
        assert tv._native.dispatch_count() - before == 1
        whx, wws = gru_composite(ig, hg, hx, bi, bh)
        assert torch.equal(hy.cpu(), whx.cpu()) and torch.equal(ws.cpu(), wws.cpu())
        ghy = rand((B, H), dtype, 6)
        gi, gh, ghx, gbi, gbh = torch.ops.aten._thnn_fused_gru_cell_backward(ghy, ws, bias)
        wi, wh, whx = gru_backward_composite(ghy, ws)
        for got, w in zip((gi, gh, ghx), (wi, wh, whx)):
            assert torch.equal(got.cpu(), w.cpu())
        if bias:
            torch.testing.assert_close(gbi.cpu(), wi.sum(0).cpu())
            torch.testing.assert_close(gbh.cpu(), wh.sum(0).cpu())


@pytest.mark.skipif(not HAS16, reason="no 16-bit storage")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cells_16bit(dtype):
    # float32 arithmetic rounded once per output: within an ulp or two of the
    # float32 cell's rounded result
    B, H = 33, 50
    ig, hg = rand((B, 4 * H), dtype, 1), rand((B, 4 * H), dtype, 2)
    cx, bi, bh = rand((B, H), dtype, 3), rand((4 * H,), dtype, 4), rand((4 * H,), dtype, 5)
    with on_gpu():
        got = torch.ops.aten._thnn_fused_lstm_cell(ig, hg, cx, bi, bh)
        want = torch.ops.aten._thnn_fused_lstm_cell(ig.float(), hg.float(), cx.float(), bi.float(), bh.float())
        for g, w in zip(got, want):
            assert g.dtype == dtype
            torch.testing.assert_close(g.float().cpu(), w.cpu(), rtol=2 * torch.finfo(dtype).eps, atol=1e-6)
        ghy, gcy = rand((B, H), dtype, 6), rand((B, H), dtype, 7)
        gg, gcx, _ = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(ghy, gcy, cx, got[1], got[2], True)
        wg, wcx, _ = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(
            ghy.float(), gcy.float(), cx.float(), got[1].float(), got[2].float(), True)
        torch.testing.assert_close(gg.float().cpu(), wg.cpu(), rtol=2 * torch.finfo(dtype).eps, atol=1e-5)
        torch.testing.assert_close(gcx.float().cpu(), wcx.cpu(), rtol=2 * torch.finfo(dtype).eps, atol=1e-5)
        ig3, hg3, hx3 = ig[:, : 3 * H], hg[:, : 3 * H], cx
        g3 = torch.ops.aten._thnn_fused_gru_cell(ig3, hg3, hx3, bi[: 3 * H], bh[: 3 * H])
        w3 = torch.ops.aten._thnn_fused_gru_cell(ig3.float(), hg3.float(), hx3.float(), bi[: 3 * H].float(), bh[: 3 * H].float())
        torch.testing.assert_close(g3[0].float().cpu(), w3[0].cpu(), rtol=2 * torch.finfo(dtype).eps, atol=1e-6)


@NO64
@pytest.mark.parametrize("kind", ["LSTM", "GRU"])
@pytest.mark.parametrize("config", [
    dict(),
    dict(num_layers=2, batch_first=True),
    dict(bidirectional=True, bias=False),
    dict(num_layers=2, proj_size=5),
])
def test_layers_against_cpu(kind, config):
    # whole layers, forward and backward (float64: the CPU's results to
    # rounding)
    if kind == "GRU" and "proj_size" in config:
        pytest.skip("GRU has no projections")
    torch.manual_seed(0)
    m = getattr(torch.nn, kind)(6, 9, **config).double()
    mv = getattr(torch.nn, kind)(6, 9, **config).double()
    mv.load_state_dict(m.state_dict())
    mv = mv.to("vk")
    shape = (4, 7, 6) if config.get("batch_first") else (7, 4, 6)
    x = torch.randn(shape, generator=gen(1), dtype=torch.float64, requires_grad=True)
    xv = x.detach().to("vk").requires_grad_()
    with on_gpu():
        out, _ = mv(xv)
        out.square().sum().backward()
    want, _ = m(x)
    want.square().sum().backward()
    torch.testing.assert_close(out.cpu(), want, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(xv.grad.cpu(), x.grad, rtol=1e-9, atol=1e-11)
    for (name, p), pv in zip(m.named_parameters(), mv.parameters()):
        torch.testing.assert_close(pv.grad.cpu(), p.grad, rtol=1e-9, atol=1e-11, msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lstm_step_launches(dtype):
    # an LSTM layer's time steps: the input and hidden products, the cell (one
    # launch, where the composite took a dozen) and the step's output copy
    if dtype == torch.bfloat16 and not HAS16:
        pytest.skip("no 16-bit storage")
    m = torch.nn.LSTM(16, 32, batch_first=True).to("vk", dtype).eval()

    def launches(steps):
        x = torch.randn(8, steps, 16).to("vk", dtype)
        with torch.no_grad(), on_gpu():
            m(x)
            tv.synchronize()
            before = tv._native.dispatch_count()
            m(x)
            return tv._native.dispatch_count() - before

    per_step = (launches(20) - launches(10)) / 10
    assert per_step <= 4, per_step

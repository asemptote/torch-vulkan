"""Graph capture and replay (torch_vulkan.VkGraph; docs/log/M80)."""

import pytest
import torch

import torch_vulkan as tv
from _util import check, on_gpu


def lstm_step(cell, x, h, c):
    return cell(x, (h, c))


def test_replay_matches_eager_with_new_inputs():
    torch.manual_seed(0)
    cell = torch.nn.LSTMCell(32, 48)
    cell_vk = torch.nn.LSTMCell(32, 48).to("vk")
    cell_vk.load_state_dict(cell.state_dict())
    xs = [torch.randn(4, 32) for _ in range(5)]
    h0, c0 = torch.randn(4, 48), torch.randn(4, 48)
    with on_gpu(), torch.no_grad():
        sx, sh, sc = xs[0].to("vk"), h0.to("vk"), c0.to("vk")
        lstm_step(cell_vk, sx, sh, sc)  # (warm-up)
        g = tv.VkGraph()
        before = tv._native.dispatch_count()
        with tv.graph(g):
            h1, c1 = lstm_step(cell_vk, sx, sh, sc)
            out = torch.tanh(h1) * 2 + c1
        captured = tv._native.dispatch_count() - before
        assert captured > 0
        for x in xs:
            sx.copy_(x.to("vk"))
            before = tv._native.dispatch_count()
            g.replay()
            # (a replay records nothing: the kernels were recorded once)
            assert tv._native.dispatch_count() == before
            with torch.no_grad():
                h, c = cell(x, (h0, c0))
                want = torch.tanh(h) * 2 + c
            check(out, want, rtol=1e-5, atol=1e-5)
            check(h1, h, rtol=1e-5, atol=1e-5)


def test_recurrence_through_replays():
    # The state is updated in place by the graph: replays chain.
    torch.manual_seed(1)
    w = torch.randn(16, 16) * 0.3
    s0 = torch.randn(3, 16)
    with on_gpu():
        wv, sv = w.to("vk"), s0.to("vk").clone()
        g = tv.VkGraph()
        with tv.graph(g):
            sv.copy_(torch.tanh(sv @ wv))
        s = s0
        for _ in range(7):
            g.replay()
            s = torch.tanh(s @ w)
        check(sv, s, rtol=1e-5, atol=1e-5)


def test_replays_and_eager_work_interleave():
    # Replays join the batch being recorded: eager kernels that write a
    # graph's inputs before a replay, or read its outputs after one, are
    # ordered against it by the stream's barriers.
    torch.manual_seed(4)
    a0 = torch.randn(64, 64) * 0.1
    with on_gpu():
        a = a0.to("vk")
        g = tv.VkGraph()
        with tv.graph(g):
            b = torch.tanh(a @ a) + 1
        got = []
        for _ in range(20):
            a.add_(0.01)            # eager write of the input
            g.replay()
            got.append(b * 2)       # eager read of the output
        want, a = [], a0
        for _ in range(20):
            a = a + 0.01
            want.append((torch.tanh(a @ a) + 1) * 2)
        for x, y in zip(got, want):
            check(x, y, rtol=1e-4, atol=1e-5)


def test_input_read_after_the_graphs_first_barrier():
    # A replay is ordered against earlier commands only where its first
    # commands (before its first barrier) need it; inputs its later commands
    # read are ordered by the graph's own barriers, transfers included.
    torch.manual_seed(5)
    a = torch.randn(32, 32, device="vk")
    c = torch.zeros(32, 32, device="vk")
    g = tv.VkGraph()
    with tv.graph(g):
        t = a @ a                  # first segment: does not touch c
        out = (t + 1) * c          # after a barrier (reads t): reads c
    want_t = (a @ a).cpu() + 1
    for i in range(5):
        src = torch.full((32, 32), float(i + 1), device="vk")
        c.copy_(src)               # a copy (transfer) into the input
        g.replay()
        check(out, want_t * (i + 1), rtol=1e-4, atol=1e-4)


def test_graph_memory_is_not_reused():
    # Temporaries freed during the capture, and outputs freed afterwards,
    # stay the graph's: eager work between replays cannot take that memory.
    torch.manual_seed(2)
    a = torch.randn(256, 256)
    with on_gpu():
        av = a.to("vk")
        g = tv.VkGraph()
        with tv.graph(g):
            t = av * 3 + 1          # a temporary, freed below
            u = torch.sin(t) @ av
            del t
            out = u.sum(0)
        held, pins = tv._native.graph_info(g._id)[1:]
        assert pins > 0
        want = (torch.sin(a * 3 + 1) @ a).sum(0)
        for _ in range(3):
            # eager work that would reuse freed memory
            junk = [torch.full((256, 256), 7.0, device="vk") for _ in range(8)]
            g.replay()
            del junk
            check(out, want, rtol=1e-3, atol=1e-2)
        out_ptr = out.data_ptr()
        del out, u
        g.replay()  # writes the freed output's memory, still the graph's
        x = torch.zeros(256, device="vk")
        assert x.data_ptr() != out_ptr
        g.reset()
        tv.synchronize()


def test_backward_captured():
    torch.manual_seed(3)
    lin = torch.nn.Linear(8, 4)
    lin_vk = torch.nn.Linear(8, 4).to("vk")
    lin_vk.load_state_dict(lin.state_dict())
    xs = [torch.randn(5, 8) for _ in range(3)]
    with on_gpu():
        sx = xs[0].to("vk")
        loss = lin_vk(sx).square().sum()  # (warm-up: autograd's buffers)
        loss.backward()
        lin_vk.zero_grad(set_to_none=False)
        g = tv.VkGraph()
        with tv.graph(g):
            lin_vk.weight.grad.zero_()
            lin_vk.bias.grad.zero_()
            loss = lin_vk(sx).square().sum()
            loss.backward()
        for x in xs:
            sx.copy_(x.to("vk"))
            g.replay()
            lin.zero_grad()
            want = lin(x).square().sum()
            want.backward()
            check(loss, want.detach(), rtol=1e-5, atol=1e-5)
            check(lin_vk.weight.grad, lin.weight.grad, rtol=1e-5, atol=1e-5)
            check(lin_vk.bias.grad, lin.bias.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("op", ["item", "cpu", "synchronize", "upload"])
def test_waiting_for_the_gpu_while_capturing_raises(op):
    x = torch.randn(10, device="vk")
    g = tv.VkGraph()
    with pytest.raises(RuntimeError, match="captur"):
        with tv.graph(g):
            y = x * 2
            if op == "item":
                y.sum().item()
            elif op == "cpu":
                y.cpu()
            elif op == "synchronize":
                tv.synchronize()
            else:
                torch.ones(3).to("vk")
    # the capture was abandoned; the stream works as before
    assert not tv.is_current_stream_capturing()
    check(x * 2, x.cpu() * 2)
    with pytest.raises(RuntimeError):
        g.replay()


def test_random_ops_warn():
    x = torch.ones(1000, device="vk")
    g = tv.VkGraph()
    with pytest.warns(UserWarning, match="same ones"):
        with tv.graph(g):
            torch.nn.functional.dropout(x, 0.5)
    g.reset()


def test_empty_graph_and_reset():
    g = tv.VkGraph()
    with tv.graph(g):
        pass
    g.replay()
    g.reset()
    with pytest.raises(RuntimeError):
        g.replay()
    x = torch.arange(4.0, device="vk")
    with tv.graph(g):  # (captured again after reset)
        x.add_(1)
    g.replay()
    g.replay()
    check(x, torch.arange(4.0) + 2)


def test_torch_vk_module():
    assert torch.vk.VkGraph is tv.VkGraph
    assert not torch.vk.is_current_stream_capturing()

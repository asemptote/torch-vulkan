"""torch.compile(backend="vk_graphs"): Dynamo's graphs replayed as vk graphs
(python/torch_vulkan/_compile.py; docs/log/M80)."""

import pytest
import torch

import torch_vulkan as tv
from _util import check

torch._dynamo.config.cache_size_limit = 64


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def mlp(depth=8, width=32):
    layers = []
    for _ in range(depth):
        layers += [torch.nn.Linear(width, width), torch.nn.Tanh()]
    return torch.nn.Sequential(*layers)


def test_replays_match_eager():
    torch.manual_seed(0)
    cpu = mlp()
    model = mlp().to("vk")
    model.load_state_dict(cpu.state_dict())
    compiled = torch.compile(model, backend="vk_graphs")
    xs = [torch.randn(4, 32) for _ in range(5)]
    with torch.no_grad():
        eager_kernels = tv._native.dispatch_count()
        model(xs[0].to("vk"))
        eager_kernels = tv._native.dispatch_count() - eager_kernels
        outs = []
        for i, x in enumerate(xs):
            xv = x.to("vk")
            n = tv._native.dispatch_count()
            outs.append(compiled(xv))
            if i >= 2:
                # (replayed: only the input's copy and the output's are new
                # kernels)
                assert tv._native.dispatch_count() - n < eager_kernels // 2
        for x, y in zip(xs, outs):
            check(y, cpu(x), rtol=1e-5, atol=1e-5)
        # outputs are fresh tensors, not the capture's (overwritten later)
        assert outs[-1].data_ptr() != outs[-2].data_ptr()


def test_in_place_updates_reach_the_inputs():
    # Batch norm in training mode updates its running statistics in place.
    torch.manual_seed(1)
    cpu = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8))
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8)).to("vk")
    model.load_state_dict(cpu.state_dict())
    compiled = torch.compile(model, backend="vk_graphs")
    with torch.no_grad():
        for _ in range(4):
            x = torch.randn(16, 8)
            check(compiled(x.to("vk")), cpu(x), rtol=1e-4, atol=1e-5)
    check(model[1].running_mean, cpu[1].running_mean, rtol=1e-4, atol=1e-6)
    check(model[1].running_var, cpu[1].running_var, rtol=1e-4, atol=1e-6)


def test_mutated_plain_input():
    def f(x, y):
        x.add_(y)
        return x * 2

    compiled = torch.compile(f, backend="vk_graphs")
    for i in range(4):
        x = torch.full((5,), float(i), device="vk")
        y = torch.ones(5, device="vk")
        out = compiled(x, y)
        check(x, torch.full((5,), i + 1.0))
        check(out, torch.full((5,), 2 * (i + 1.0)))


def test_training_runs_eagerly():
    torch.manual_seed(2)
    cpu = mlp(depth=2, width=8)
    model = mlp(depth=2, width=8).to("vk")
    model.load_state_dict(cpu.state_dict())
    compiled = torch.compile(model, backend="vk_graphs")
    for _ in range(3):
        x = torch.randn(4, 8)
        model.zero_grad()
        cpu.zero_grad()
        compiled(x.to("vk")).square().sum().backward()
        cpu(x).square().sum().backward()
        check(model[0].weight.grad, cpu[0].weight.grad, rtol=1e-4, atol=1e-5)


def test_random_ops_are_not_replayed():
    def f(x):
        return torch.nn.functional.dropout(x, 0.5, training=True)

    compiled = torch.compile(f, backend="vk_graphs")
    x = torch.ones(1000, device="vk")
    with torch.no_grad():
        outs = [compiled(x).cpu() for _ in range(4)]
    assert not torch.equal(outs[2], outs[3])


def test_host_reads_fall_back():
    def f(x):
        return x * x.sum().item()

    compiled = torch.compile(f, backend="vk_graphs")
    for i in range(3):
        x = torch.full((4,), float(i + 1), device="vk")
        check(compiled(x), torch.full((4,), float(i + 1)) * 4 * (i + 1))
    assert not tv.is_current_stream_capturing()

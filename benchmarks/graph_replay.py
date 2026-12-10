"""Time per step of a small fixed-shape step, eager against a replayed
graph (torch_vulkan.VkGraph, docs/log/M80).

    python benchmarks/graph_replay.py [--steps 200] [--hidden 256] [--layers 2]

The step is a stacked LSTM cell's time step plus a linear head: hundreds of
small kernels, where eager mode's per-kernel host cost dominates.
"""

import argparse
import time

import torch

import torch_vulkan as tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(0)
    h = args.hidden
    cells = [torch.nn.LSTMCell(h, h).to("vk") for _ in range(args.layers)]
    head = torch.nn.Linear(h, h).to("vk")
    x = torch.randn(args.batch, h, device="vk")
    state = [(torch.zeros(args.batch, h, device="vk"), torch.zeros(args.batch, h, device="vk")) for _ in cells]

    def step():
        inp = x
        for cell, (hs, cs) in zip(cells, state):
            hn, cn = cell(inp, (hs, cs))
            hs.copy_(hn)
            cs.copy_(cn)
            inp = hn
        x.copy_(torch.tanh(head(inp)))

    with torch.no_grad():
        for _ in range(3):
            step()
        tv.synchronize()
        n0 = tv._native.dispatch_count()
        step()
        kernels = tv._native.dispatch_count() - n0
        tv.synchronize()

        t = time.perf_counter()
        for _ in range(args.steps):
            step()
        tv.synchronize()
        eager = (time.perf_counter() - t) / args.steps

        g = tv.VkGraph()
        with tv.graph(g):
            step()
        g.replay()
        tv.synchronize()
        t = time.perf_counter()
        for _ in range(args.steps):
            g.replay()
        tv.synchronize()
        replay = (time.perf_counter() - t) / args.steps

    print(f"{tv.device_name()}: {kernels} kernels per step")
    print(f"eager  {eager * 1e3:8.3f} ms/step")
    print(f"replay {replay * 1e3:8.3f} ms/step  ({eager / replay:.1f}x)")


if __name__ == "__main__":
    main()

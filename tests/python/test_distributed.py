"""The "vk" torch.distributed backend (docs/log/M254): two or three processes
on one device, each collective against values computed in rank order on one device,
compared bit for bit; then DistributedDataParallel against one process
averaging the same gradients."""

import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not built")

WORLD = 2


def _data(rank, n, dtype, seed=0):
    """Rank ``rank``'s input: the same on every process that asks."""
    g = torch.Generator().manual_seed(1000 * seed + rank)
    if dtype == torch.bool:
        return torch.rand(n, generator=g) > 0.5
    if dtype.is_complex:
        return torch.randn(n, generator=g, dtype=dtype)
    if dtype.is_floating_point:
        return torch.randn(n, generator=g).to(dtype)
    return torch.randint(-50 if dtype.is_signed else 0, 50, (n,), generator=g).to(dtype)


def _ref(parts, op):
    """The left-to-right reduction of ``parts`` (vk tensors), written out
    independently of the backend: 16-bit floats in float32, rounded once.
    Complex tensors reach backends as their real views (torch.distributed),
    so their average divides each component."""
    if parts[0].is_complex():
        return torch.view_as_complex(_ref([torch.view_as_real(p) for p in parts], op))
    dtype = parts[0].dtype
    wide = dtype in (torch.float16, torch.bfloat16)
    acc = parts[0].float() if wide else parts[0]
    for p in parts[1:]:
        q = p.float() if wide else p
        if op == "sum" or op == "avg":
            acc = torch.logical_or(acc, q) if dtype == torch.bool else acc + q
        elif op == "product":
            acc = torch.logical_and(acc, q) if dtype == torch.bool else acc * q
        elif op == "min":
            acc = torch.logical_and(acc, q) if dtype == torch.bool else torch.minimum(acc, q)
        elif op == "max":
            acc = torch.logical_or(acc, q) if dtype == torch.bool else torch.maximum(acc, q)
        elif op == "band":
            acc = acc & q
        elif op == "bor":
            acc = acc | q
        elif op == "bxor":
            acc = acc ^ q
    if op == "avg":
        acc = acc / len(parts)
    return acc.to(dtype) if wide else acc


_OPS = {
    "sum": dist.ReduceOp.SUM, "avg": dist.ReduceOp.AVG, "product": dist.ReduceOp.PRODUCT,
    "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX,
    "band": dist.ReduceOp.BAND, "bor": dist.ReduceOp.BOR, "bxor": dist.ReduceOp.BXOR,
}


def _same(a, b):
    a, b = a.cpu(), b.cpu()
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.view(torch.uint8) if a.dtype == torch.bool else a,
        b.view(torch.uint8) if b.dtype == torch.bool else b)


def _dtypes():
    import torch_vulkan._kernels as k

    out = [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64,
           torch.uint8, torch.bool, torch.complex64]
    if k._native_has_float64():
        out.append(torch.float64)
    return out


def _check_allreduce(rank, fail):
    for dtype in _dtypes():
        ops = ["sum", "product", "min", "max"]
        if dtype.is_floating_point or dtype.is_complex:
            ops.append("avg")
        if not (dtype.is_floating_point or dtype.is_complex):
            ops += ["band", "bor", "bxor"]
        if dtype.is_complex:
            ops = ["sum", "avg"]  # (torch itself refuses the others)
        for op in ops:
            for n in (1, 1025):
                parts = [_data(r, n, dtype).to("vk") for r in range(WORLD)]
                if op == "product" and dtype.is_floating_point:
                    parts = [(p.float() * 0.5 + 1).to(dtype) for p in parts]
                t = parts[rank].clone()
                dist.all_reduce(t, op=_OPS[op])
                if not _same(t, _ref(parts, op)):
                    fail.append(f"all_reduce {op} {dtype} n={n}")
    # a non-contiguous tensor and a zero-dimensional one
    parts = [_data(r, 35, torch.float32).reshape(5, 7).to("vk") for r in range(WORLD)]
    t = parts[rank].clone().t()
    dist.all_reduce(t)
    if not _same(t, _ref([p.t() for p in parts], "sum")):
        fail.append("all_reduce non-contiguous")
    s = torch.tensor(float(rank + 1), device="vk")
    dist.all_reduce(s)
    if s.item() != sum(range(1, WORLD + 1)):
        fail.append("all_reduce 0-dim")
    e = torch.empty(0, device="vk")
    dist.all_reduce(e)
    # several tensors in one call
    ts = [_data(rank, 9, torch.float32, seed=s).to("vk") for s in (1, 2)]
    dist.all_reduce_coalesced(ts)
    for s, t in zip((1, 2), ts):
        if not _same(t, _ref([_data(r, 9, torch.float32, seed=s).to("vk")
                              for r in range(WORLD)], "sum")):
            fail.append("all_reduce_coalesced")


def _check_moves(rank, fail):
    for dtype in (torch.float32, torch.bfloat16, torch.int64, torch.bool):
        parts = [_data(r, 257, dtype).to("vk") for r in range(WORLD)]
        # broadcast from the last rank
        t = parts[rank].clone()
        dist.broadcast(t, src=WORLD - 1)
        if not _same(t, parts[-1]):
            fail.append(f"broadcast {dtype}")
        # all_gather, list and tensor forms
        outs = [torch.empty_like(parts[0]) for _ in range(WORLD)]
        dist.all_gather(outs, parts[rank])
        if not all(_same(o, p) for o, p in zip(outs, parts)):
            fail.append(f"all_gather {dtype}")
        flat = torch.empty(WORLD * 257, dtype=dtype, device="vk")
        dist.all_gather_into_tensor(flat, parts[rank])
        if not _same(flat, torch.cat(parts)):
            fail.append(f"all_gather_into_tensor {dtype}")
        # gather and scatter through rank 0
        outs = [torch.empty_like(parts[0]) for _ in range(WORLD)] if rank == 0 else None
        dist.gather(parts[rank], outs, dst=0)
        if rank == 0 and not all(_same(o, p) for o, p in zip(outs, parts)):
            fail.append(f"gather {dtype}")
        got = torch.empty_like(parts[0])
        dist.scatter(got, list(parts) if rank == 0 else None, src=0)
        if not _same(got, parts[rank]):
            fail.append(f"scatter {dtype}")
    # reduce to rank 1
    parts = [_data(r, 100, torch.float16).to("vk") for r in range(WORLD)]
    t = parts[rank].clone()
    dist.reduce(t, dst=1)
    if rank == 1 and not _same(t, _ref(parts, "sum")):
        fail.append("reduce")
    # reduce-scatter: rank r gets chunk r of the rank-ordered sum
    for dtype in (torch.float32, torch.bfloat16):
        full = [_data(r, WORLD * 33, dtype, seed=3).to("vk") for r in range(WORLD)]
        want = _ref([f.chunk(WORLD)[rank] for f in full], "sum")
        out = torch.empty(33, dtype=dtype, device="vk")
        dist.reduce_scatter_tensor(out, full[rank])
        if not _same(out, want):
            fail.append(f"reduce_scatter_tensor {dtype}")
        out = torch.empty(33, dtype=dtype, device="vk")
        dist.reduce_scatter(out, list(full[rank].chunk(WORLD)))
        if not _same(out, want):
            fail.append(f"reduce_scatter {dtype}")
    dist.barrier()
    # CPU tensors go to Gloo
    c = torch.ones(3) * (rank + 1)
    dist.all_reduce(c)
    if c.tolist() != [float(sum(range(1, WORLD + 1)))] * 3:
        fail.append("cpu all_reduce")
    objs = [None] * WORLD
    dist.all_gather_object(objs, {"rank": rank})
    if objs != [{"rank": r} for r in range(WORLD)]:
        fail.append("all_gather_object")


def _model(bn=False):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(6, 24)]
    if bn:
        layers.append(torch.nn.BatchNorm1d(24))
    layers += [torch.nn.Tanh(), torch.nn.Linear(24, 3)]
    return torch.nn.Sequential(*layers).to("vk")


def _batch(rank, step):
    g = torch.Generator().manual_seed(7919 * step + rank)
    return torch.randn(5, 6, generator=g).to("vk")


def _check_ddp(rank, fail):
    from torch.nn.parallel import DistributedDataParallel as DDP

    steps = 3
    # DDP: each rank's gradients divided by the world size, then summed in
    # rank order, then the same SGD step on every rank.
    model = _model()
    ddp = DDP(model, bucket_cap_mb=0.0005)  # several buckets
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    for step in range(steps):
        opt.zero_grad()
        ddp(_batch(rank, step)).square().mean().backward()
        opt.step()
    # one process: the same, with the ranks' gradients combined in that order
    ref = _model()
    ropt = torch.optim.SGD(ref.parameters(), lr=0.05)
    for step in range(steps):
        grads = []
        for r in range(WORLD):
            ref.zero_grad()
            ref(_batch(r, step)).square().mean().backward()
            grads.append([p.grad.clone() for p in ref.parameters()])
        for i, p in enumerate(ref.parameters()):
            g = grads[0][i] / WORLD
            for r in range(1, WORLD):
                g = g + grads[r][i] / WORLD
            p.grad = g
        ropt.step()
    if not all(_same(a, b) for a, b in zip(model.parameters(), ref.parameters())):
        fail.append("ddp parameters differ from one process's")

    # batch norm with broadcast buffers, and uneven inputs under join()
    model = _model(bn=True)
    ddp = DDP(model)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    with ddp.join():
        for step in range(steps + rank):
            opt.zero_grad()
            ddp(_batch(rank, step)).square().mean().backward()
            opt.step()
    # (the ranks' running statistics differ after join: rank 1's last
    # forward ran alone; the parameters must not)
    params = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    pouts = [torch.empty_like(params) for _ in range(WORLD)]
    dist.all_gather(pouts, params)
    if not all(_same(pouts[0], o) for o in pouts):
        fail.append("ddp with batch norm and join: parameters differ between ranks")


def _worker(rank, world, store_path, transport, result_dir):
    global WORLD
    WORLD = world  # (read by the checks)
    os.environ["TORCH_VK_DIST_TRANSPORT"] = transport
    fail = []
    try:
        import torch_vulkan  # noqa: F401

        dist.init_process_group("vk", init_method=f"file://{store_path}",
                                rank=rank, world_size=world)
        pg = dist.distributed_c10d._get_default_group()
        if pg.transport != transport:
            fail.append(f"transport {pg.transport}, wanted {transport}")
        for check in (_check_allreduce, _check_moves, _check_ddp):
            check(rank, fail)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        fail.append(traceback.format_exc())
    with open(os.path.join(result_dir, f"rank{rank}.txt"), "w") as f:
        f.write("\n".join(fail))


@pytest.mark.parametrize("transport,world", [("shm", 2), ("gloo", 2), ("shm", 3)])
def test_processes(transport, world, tmp_path):
    if transport == "gloo" and not dist.is_gloo_available():
        pytest.skip("PyTorch built without Gloo")
    store = tmp_path / "store"
    mp.spawn(_worker, args=(world, str(store).replace("\\", "/"), transport, str(tmp_path)),
             nprocs=world)
    fails = [(tmp_path / f"rank{r}.txt").read_text() for r in range(world)]
    assert fails == [""] * world, "\n".join(f"rank {r}: {f}" for r, f in enumerate(fails) if f)


def test_backend_registered():
    import torch_vulkan  # noqa: F401

    assert "vk" in dist.Backend.backend_list

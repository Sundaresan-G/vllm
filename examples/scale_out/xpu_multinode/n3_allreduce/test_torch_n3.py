# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from datetime import timedelta
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from n3_torch import AllReduce


def benchmark_graph(op, stream, rank, *, custom_only=False):
    ops = 1000
    repeats = 5
    sizes = (8192, 16384) if custom_only else (8192, 14336, 16384)
    paths = [("custom", op.all_reduce)]
    if not custom_only:
        paths.append(("native_xccl", dist.all_reduce))
    cases = ((size, path, reduce) for size in sizes for path, reduce in paths)
    for nbytes, path, reduce in cases:
        tensor = torch.zeros(nbytes // 2, dtype=torch.bfloat16, device="xpu")
        assert op.uses_custom(tensor), f"expected custom dispatch at {nbytes} bytes"
        # Check nonzero data in capture separately from the timing graph.
        check_graph = torch.xpu.XPUGraph()
        tensor.fill_(rank + 1)
        stream.synchronize()
        with torch.xpu.graph(check_graph, stream=stream):
            reduce(tensor)
        check_graph.replay()
        world = dist.get_world_size()
        expected = world * (world + 1) // 2
        if not (tensor == expected).all().item():
            raise AssertionError(
                f"rank {rank}: incorrect {nbytes} B {path} graph result"
            )
        del check_graph
        # Zero is a fixed point: 1,000 in-place sums cannot overflow BF16.
        tensor.zero_()
        reduce(tensor)
        stream.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"Capturing {ops} allreduces: {nbytes} B {path}", flush=True)
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=stream):
            for _ in range(ops):
                reduce(tensor)
        samples = []
        for rep in range(repeats + 1):
            dist.barrier()
            stream.synchronize()
            start = perf_counter()
            graph.replay()
            stream.synchronize()
            elapsed = (perf_counter() - start) * 1e6 / ops
            sample = torch.tensor(elapsed, device=tensor.device)
            dist.all_reduce(sample, op=dist.ReduceOp.MAX)
            if rep:
                samples.append(sample.item())
        if torch.count_nonzero(tensor).item():
            raise AssertionError(
                f"rank {rank}: nonzero result from {nbytes} B {path} timing graph"
            )
        if rank == 0:
            print(
                f"GRAPH_PERF bytes={nbytes} path={path} ops={ops} reps={repeats} "
                f"median_us_per_op={median(samples):.2f} samples={samples}",
                flush=True,
            )
        del graph


def check_native_eager(rank, world, stream):
    # Start with the exact native fallback size from the failed mixed run.
    for nbytes in (16896, 8192, 16384):
        tensor = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="xpu")
        index = torch.arange(tensor.numel(), device=tensor.device, dtype=torch.int32)
        passed = True
        for step in range(3):
            offset = (index + step) % 5
            tensor.copy_(rank + offset)
            dist.all_reduce(tensor)
            stream.synchronize()
            expected = (world * (world - 1) // 2 + world * offset).to(tensor.dtype)
            passed = torch.equal(tensor, expected) and passed
        failures = torch.tensor(int(not passed), device=tensor.device)
        dist.all_reduce(failures)
        if failures.item():
            raise AssertionError(
                f"native XCCL {nbytes} B: {failures.item()} ranks failed"
            )
        if rank == 0:
            print(
                f"Native eager PASS: {nbytes} B, all {world} ranks, "
                "three changing inputs",
                flush=True,
            )
    dist.barrier()
    stream.synchronize()


def main():
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    torch.xpu.set_device(local)
    world = int(os.environ["WORLD_SIZE"])
    rank_sum = world * (world - 1) // 2
    print(f"rank {rank}: initializing XCCL on XPU {local}", flush=True)
    dist.init_process_group(
        "xccl", rank=rank, world_size=world, timeout=timedelta(seconds=45)
    )
    stream = torch.xpu.Stream()
    mode = os.environ.get("N3_TEST_MODE", "mixed")
    if mode not in ("mixed", "native", "custom"):
        raise ValueError(f"unknown N3_TEST_MODE: {mode}")
    if mode != "mixed":
        with torch.xpu.stream(stream), torch.no_grad():
            check_native_eager(rank, world, stream)
        if mode == "native":
            dist.destroy_process_group()
            return
    with torch.xpu.stream(stream), torch.no_grad():
        op = AllReduce(enabled=True)
        if rank == 0:
            print(f"Custom session ready: {world} GPUs", flush=True)
        inputs = [
            torch.empty(n // 2, dtype=torch.bfloat16, device="xpu")
            for n in (8192, 14336, 16384, 16896)
        ]
        assert [op.uses_custom(t) for t in inputs] == [True, True, True, False]
        patterns = [
            torch.arange(t.numel(), device=t.device, dtype=torch.int32) for t in inputs
        ]

        def values(i, step):
            return (patterns[i] + step) % 5

        def check(t, expected, label):
            if not torch.equal(t, expected):
                err = (t - expected).abs().max().item()
                raise AssertionError(f"rank {rank}: {label} failed, max error={err}")

        custom_inputs = inputs[:-1]
        eager_inputs = custom_inputs if mode == "custom" else inputs
        for step in range(3):
            for i, t in enumerate(eager_inputs):
                t.copy_(rank + values(i, step))
                op.all_reduce(t)
                check(
                    t,
                    (rank_sum + world * values(i, step)).to(t.dtype),
                    f"exact oracle {t.nbytes} B step {step}",
                )
                if rank == 0 and step == 0:
                    print(f"First eager result passed: {t.nbytes} B", flush=True)
        if rank == 0:
            fallback = (
                "; 16896 B XCCL fallback"
                if mode == "mixed"
                else "; no interleaved XCCL fallback"
            )
            print(
                f"Eager PASS: 8192 B, 14336 B and 16384 B custom{fallback}", flush=True
            )

        static_inputs = [torch.zeros_like(t) for t in custom_inputs]
        stream.synchronize()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=stream):
            for _ in range(16):
                for src, t in zip(static_inputs, custom_inputs):
                    t.copy_(src)
                    op.all_reduce(t)
        for step in range(5):
            for i, src in enumerate(static_inputs):
                src.copy_(rank + values(i, step + 3))
            graph.replay()
            for i, t in enumerate(custom_inputs):
                check(
                    t,
                    (rank_sum + world * values(i, step + 3)).to(t.dtype),
                    f"graph {t.nbytes} B replay {step}",
                )
        if rank == 0:
            print(
                "XPUGraph PASS: five changing-input replays, "
                "48 mixed-size custom collectives per replay",
                flush=True,
            )
        stream.synchronize()
        del graph
        perf_mode = os.environ.get("N3_GRAPH_PERF")
        if perf_mode in ("1", "custom"):
            benchmark_graph(op, stream, rank, custom_only=perf_mode == "custom")
        op.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

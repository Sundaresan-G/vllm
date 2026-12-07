# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, stream-ordered replacement for default-world SUM all_reduce."""

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist


class AllReduce:
    """Use from the same XPU stream on every rank, including during capture."""

    def __init__(self, *, local_rank=None, enabled=None):
        self._native = self._session = None
        self._bootstrap = None
        if enabled is None:
            enabled = os.environ.get("TORCH_N3_ALLREDUCE") == "1"
        if enabled and dist.is_initialized() and dist.get_world_size() in (8, 16):
            import _n3_torch

            if local_rank is None:
                local_rank = int(os.environ["LOCAL_RANK"])
            world = dist.get_world_size()
            self._bootstrap = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=60)
            )
            self._native = _n3_torch
            try:
                topology = self._gather((socket.gethostname(), local_rank))
                hosts = [host for host, _ in topology]
                if len(set(hosts)) != world // 8 or any(
                    topology[i] != (hosts[i // 8 * 8], i % 8) for i in range(world)
                ):
                    raise ValueError(
                        "N3 requires contiguous blocks of eight local ranks "
                        "per physical node"
                    )
                self._session = _n3_torch.Session(
                    dist.get_rank(),
                    world,
                    local_rank,
                    torch.xpu.current_device(),
                    self._gather,
                )
                dist.barrier(group=self._bootstrap)
            except Exception:
                if self._session is None:
                    dist.destroy_process_group(self._bootstrap)
                    self._bootstrap = None
                raise

    def _gather(self, value):
        records = [None] * dist.get_world_size(self._bootstrap)
        dist.all_gather_object(records, value, group=self._bootstrap)
        return records

    def uses_custom(self, tensor):
        return self._session is not None and self._native.eligible(tensor)

    def all_reduce(self, tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if (
            (group is None or group is dist.group.WORLD)
            and op == dist.ReduceOp.SUM
            and not async_op
            and self.uses_custom(tensor)
        ):
            self._native.enqueue(self._session, tensor)
            return None
        return dist.all_reduce(tensor, op=op, group=group, async_op=async_op)

    def close(self):
        """Collective teardown; synchronize and destroy captured graphs first."""
        if self._session is not None:
            self._session.close(lambda: dist.barrier(group=self._bootstrap))
            self._session = None
            dist.destroy_process_group(self._bootstrap)
            self._bootstrap = None

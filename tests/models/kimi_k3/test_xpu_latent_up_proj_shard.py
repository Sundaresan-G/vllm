# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharding the latent MoE up/down projections over TP must not change KimiMoE
output; the up-proj adds no collectives, the down-proj adds one latent
all_reduce."""

import os
from multiprocessing.queues import SimpleQueue

import pytest
import torch
import torch.multiprocessing as mp

import vllm.model_executor.layers.fused_moe.runner.moe_runner as moe_runner
import vllm.model_executor.layers.linear as linear_layers
from tests.utils import get_open_port
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.kimi_k3.xpu.linear import KimiMoE
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.v1.worker.workspace import init_workspace_manager

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(),
    reason="requires XPU devices",
)

HIDDEN = 64
LATENT = 32
INTERMEDIATE = 32
NUM_EXPERTS = 32
TOP_K = 16
NUM_TOKENS = 4


def _make_config(shard_up_proj: bool, shard_down_proj: bool) -> KimiLinearConfig:
    return KimiLinearConfig(
        hidden_size=HIDDEN,
        num_attention_heads=1,
        hidden_act="situ",
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_token=TOP_K,
        num_shared_experts=1,
        routed_expert_hidden_size=LATENT,
        latent_moe_use_norm=True,
        activation_situ_beta=1.25,
        activation_situ_linear_beta=0.5,
        routed_scaling_factor=2.0,
        shard_latent_moe_up_proj=shard_up_proj,
        shard_latent_moe_down_proj=shard_down_proj,
    )


def _full_weights() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(1234)

    def rand(*shape: int, scale: float = 0.1) -> torch.Tensor:
        return ((torch.rand(*shape, generator=gen) * 2 - 1) * scale).to(torch.bfloat16)

    return {
        "gate": rand(NUM_EXPERTS, HIDDEN),
        "bias": rand(NUM_EXPERTS, scale=0.01).float(),
        "down": rand(LATENT, HIDDEN),
        "norm": 1 + rand(LATENT),
        "up": rand(HIDDEN, LATENT),
        "shared_gate": rand(INTERMEDIATE, HIDDEN),
        "shared_up": rand(INTERMEDIATE, HIDDEN),
        "shared_down": rand(HIDDEN, INTERMEDIATE),
        "w1": rand(NUM_EXPERTS, INTERMEDIATE, LATENT),
        "w3": rand(NUM_EXPERTS, INTERMEDIATE, LATENT),
        "w2": rand(NUM_EXPERTS, LATENT, INTERMEDIATE),
    }


def _load_weights(moe: KimiMoE, weights: dict[str, torch.Tensor]) -> None:
    # Zero first so padded expert rows/cols contribute nothing.
    for param in moe.parameters():
        param.data.zero_()

    loaded: set[int] = set()

    def load(param: torch.nn.Parameter, *args, **kwargs) -> None:
        param.weight_loader(param, *args, **kwargs)
        loaded.add(id(param))

    load(moe.gate.weight, weights["gate"])
    moe.gate.e_score_correction_bias.data.copy_(weights["bias"])
    loaded.add(id(moe.gate.e_score_correction_bias))
    load(moe.routed_expert_down_proj.weight, weights["down"])
    moe.routed_expert_norm.weight.data.copy_(weights["norm"])
    loaded.add(id(moe.routed_expert_norm.weight))
    load(moe.routed_expert_up_proj.weight, weights["up"])

    shared = moe.shared_experts
    load(shared.gate_up_proj.weight, weights["shared_gate"], 0)
    load(shared.gate_up_proj.weight, weights["shared_up"], 1)
    load(shared.down_proj.weight, weights["shared_down"])

    experts = moe.experts.routed_experts
    for expert_id in range(NUM_EXPERTS):
        for shard_id, param in (
            ("w1", experts.w13_weight),
            ("w3", experts.w13_weight),
            ("w2", experts.w2_weight),
        ):
            load(
                param,
                weights[shard_id][expert_id],
                f"experts.{shard_id}.weight",
                shard_id=shard_id,
                expert_id=expert_id,
            )
    missing = [n for n, p in moe.named_parameters() if id(p) not in loaded]
    assert not missing, f"unloaded params: {missing}"

    experts.quant_method.process_weights_after_loading(experts)


def _worker(
    rank: int,
    tp_size: int,
    shard_up_proj: bool,
    shard_down_proj: bool,
    port: int,
    result_queue: SimpleQueue,
) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE=str(tp_size),
        WORLD_SIZE=str(tp_size),
    )
    torch.xpu.set_device(rank)
    device = torch.device("xpu", rank)
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=tp_size)
    )

    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=tp_size,
                rank=rank,
                distributed_init_method="env://",
                local_rank=rank,
                backend="xccl",
            )
            initialize_model_parallel(tp_size)
            init_workspace_manager(device)

            previous_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device(device):
                    moe = KimiMoE(_make_config(shard_up_proj, shard_down_proj))
            finally:
                torch.set_default_dtype(previous_dtype)

            up_proj = moe.routed_expert_up_proj
            assert isinstance(up_proj, RowParallelLinear) == shard_up_proj
            expected_in = LATENT // tp_size if shard_up_proj else LATENT
            assert tuple(up_proj.weight.shape) == (HIDDEN, expected_in)
            down_proj = moe.routed_expert_down_proj
            assert isinstance(down_proj, RowParallelLinear) == shard_down_proj
            expected_in = HIDDEN // tp_size if shard_down_proj else HIDDEN
            assert tuple(down_proj.weight.shape) == (LATENT, expected_in)

            _load_weights(moe, _full_weights())

            reduced_numels: list[int] = []
            all_reduce = moe_runner.tensor_model_parallel_all_reduce

            def counting_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
                reduced_numels.append(tensor.numel())
                return all_reduce(tensor)

            moe_runner.tensor_model_parallel_all_reduce = counting_all_reduce
            linear_layers.tensor_model_parallel_all_reduce = counting_all_reduce

            hidden_states = torch.randn(
                NUM_TOKENS, HIDDEN, generator=torch.Generator().manual_seed(7)
            ).to(device=device, dtype=torch.bfloat16)
            with (
                torch.inference_mode(),
                set_forward_context({}, vllm_config, num_tokens=NUM_TOKENS),
            ):
                output = moe(hidden_states)
            torch.xpu.synchronize()
            moe_runner.tensor_model_parallel_all_reduce = all_reduce
            linear_layers.tensor_model_parallel_all_reduce = all_reduce
            assert bool(torch.isfinite(output).all())

            if tp_size > 1:
                gathered = [torch.empty_like(output) for _ in range(tp_size)]
                torch.distributed.all_gather(gathered, output)
                for rank_output in gathered[1:]:
                    torch.testing.assert_close(gathered[0], rank_output, rtol=0, atol=0)
            if rank == 0:
                result_queue.put((output.float().cpu().tolist(), reduced_numels))
    finally:
        cleanup_dist_env_and_memory()
    # oneCCL segfaults in static teardown at interpreter exit; skip it once
    # the worker has succeeded.
    os._exit(0)


def _run(
    tp_size: int, shard_up_proj: bool, shard_down_proj: bool = False
) -> tuple[torch.Tensor, list[int]]:
    result_queue = mp.get_context("spawn").SimpleQueue()
    mp.spawn(
        _worker,
        args=(tp_size, shard_up_proj, shard_down_proj, get_open_port(), result_queue),
        nprocs=tp_size,
        join=True,
    )
    output, reduced_numels = result_queue.get()
    return torch.tensor(output), reduced_numels


@pytest.mark.parametrize("shard_down_proj", [False, True])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_sharded_latent_up_proj_matches_replicated(
    tp_size: int, shard_down_proj: bool
) -> None:
    if torch.xpu.device_count() < tp_size:
        pytest.skip(f"requires {tp_size} XPU devices")

    reference, _ = _run(1, shard_up_proj=False)
    replicated, replicated_numels = _run(tp_size, shard_up_proj=False)
    sharded, sharded_numels = _run(
        tp_size, shard_up_proj=True, shard_down_proj=shard_down_proj
    )

    # Latent all_reduce before the norm, then one hidden-size all_reduce
    # (shared-only when replicated, shared + routed when sharded). A sharded
    # down-proj adds a latent all_reduce of its output first.
    expected_numels = [NUM_TOKENS * LATENT, NUM_TOKENS * HIDDEN]
    assert replicated_numels == expected_numels
    if shard_down_proj:
        expected_numels = [NUM_TOKENS * LATENT, *expected_numels]
    assert sharded_numels == expected_numels

    # bf16 outputs; TP changes reduction order, so allow ~1% of output scale.
    # A dropped/doubled reduction or wrong weight slice is O(100%) off.
    scale = reference.abs().max().item()
    assert scale > 1e-2
    atol = 1e-2 * scale
    for name, actual, expected in (
        ("replicated vs tp1", replicated, reference),
        ("sharded vs tp1", sharded, reference),
        ("sharded vs replicated", sharded, replicated),
    ):
        print(
            f"tp{tp_size} {name}: max_abs={(actual - expected).abs().max():.3e} "
            f"scale={scale:.3e}"
        )
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=atol)

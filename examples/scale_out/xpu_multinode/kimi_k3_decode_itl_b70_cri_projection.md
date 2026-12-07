# Kimi K3 decode ITL on Intel Arc Pro B70

Common settings for all runs:

- Dummy weights (`--load-format dummy`), MoE expert CPU offload with
  `VLLM_XPU_MOE_GATHER_OFFLOAD=1`.
- XPU graph enabled (`VLLM_XPU_ENABLE_XPU_GRAPH=1`), profiling disabled.
- `vllm bench serve` with random dataset: input length 4, output length 21,
  3 prompts, max concurrency 1.

## 2 nodes, 16 GPUs (TP16), full model

Env: `vllm_0.28.1rc0+kimi_xpu_src_2026.2`, launched with
`serve/tp_multinode_serve.sh`.

| Variant | Job | Median ITL (ms) | Mean ITL (ms) | P99 ITL (ms) |
| --- | --- | --- | --- | --- |
| TP all_reduce commented out | 404949 | 121.55 | 121.55 | 121.96 |
| `CCL_SYCL_P2P_LEVEL=numa` | 406412 | 165.76 | 166.07 | 173.85 |
| `CCL_SYCL_P2P_LEVEL=node` | 406437 | 147.81 | 148.02 | 153.31 |

Runs with latent MoE sharding and N3 all_reduce are in
[Latent MoE sharding and N3 all_reduce](#latent-moe-sharding-and-n3-all_reduce).

## 1 node, 8 GPUs (TP8), 47 layers

Env: `vllm_0.28.1rc0+kimi_xpu_src_2026.2`, `CCL_SYCL_P2P_LEVEL=node`, launched
with `NNODES=1 NUM_LAYERS=47 serve/tp_multinode_serve.sh` on pcl-kini03. The
run without all_reduce sets `VLLM_SKIP_TP_ALLREDUCE=1`.

| Variant | Job | Median ITL (ms) | Mean ITL (ms) | P99 ITL (ms) |
| --- | --- | --- | --- | --- |
| With TP all_reduce | 406894 | 102.32 | 102.30 | 102.45 |
| TP all_reduce skipped | 406895 | 96.88 | 96.85 | 97.29 |

Runs with latent MoE sharding and N3 all_reduce are in
[Latent MoE sharding and N3 all_reduce](#latent-moe-sharding-and-n3-all_reduce).

## All_reduce time per decode step

TP all_reduce calls per decode step for N layers is (N - 1) * 3 + 3 = 3N:
N - 1 calls of 7 KiB and 2N + 1 calls of 14 KiB.

- 93 layers: 279 calls (92 x 7 KiB, 187 x 14 KiB).
- 47 layers: 141 calls (46 x 7 KiB, 95 x 14 KiB).

Estimated from the median ITL delta between the runs with and without
all_reduce:

| Config | Calls | With (ms) | Without (ms) | All_reduce (ms) | Per call (us) |
| --- | --- | --- | --- | --- | --- |
| TP16, P2P node | 279 | 147.81 | 121.55 | 26.26 | 94.1 |
| TP16, P2P numa | 279 | 165.76 | 121.55 | 44.21 | 158.5 |
| TP8, 47 layers, P2P node | 141 | 102.32 | 96.88 | 5.44 | 38.6 |

## Correlation with isolated all_reduce tests

Isolated `torch.distributed` xccl bf16 all_reduce from `~/opt/tests`
(`run_torch_coll_2026.0.sh` with `torch_coll_bench.py`, 50 warmup / 200 timed
iterations), same 2026.2 env and `CCL_SYCL_P2P_LEVEL=node` unless noted.
Predicted time is `(N - 1) * t(7 KiB) + (2N + 1) * t(14 KiB)`, compared
against the all_reduce time from the vLLM runs (median ITL delta, previous
section).

TP8 isolated runs on pcl-kini04 (2026-11-23), latency in us:

| Test job | Sizes swept | 7 KiB eager | 7 KiB graph | 14 KiB eager | 14 KiB graph |
| --- | --- | --- | --- | --- | --- |
| 406896 | 7, 14 KiB | 36.86 | 49.74 | 33.48 | 34.46 |
| 406899 | 7, 14 KiB | 29.68 | 43.81 | 29.32 | 34.59 |
| 406902 | 1.75 to 56 KiB | 37.66 | 44.67 | 29.82 | 34.32 |
| Mean | | 34.73 | 46.07 | 30.87 | 34.46 |

Job 406900 (8 and 16 KiB) gave 44.94 and 34.91 us in graph mode. Graph-mode
latency is about 34.4 us from 14 KiB up to 56 KiB and higher below that
(42.6 to 57.9 us at 1.75 to 7 KiB).

| Config | Test job | Mode | 7 KiB (us) | 14 KiB (us) | Predicted from isolated (ms) | From vLLM runs, graph (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| TP16, P2P node | 405005 | graph | 95.10 | 92.85 | 26.11 | 26.26 |
| TP16, P2P node | 405005 | eager | 76.24 | 68.49 | 19.82 | |
| TP16, P2P numa | 405006 | graph | 153.28 | 159.15 | 43.86 | 44.21 |
| TP16, P2P numa | 405006 | eager | 140.94 | 138.82 | 38.93 | |
| TP8, P2P node | mean of 3 | graph | 46.07 | 34.46 | 5.39 | 5.44 |
| TP8, P2P node | mean of 3 | eager | 34.73 | 30.87 | 4.53 | |

TP16 tests ran at 8 and 16 KiB in place of 7 and 14 KiB.

- The isolated graph-mode latency times the call count matches the
  all_reduce time from the vLLM runs within 1% for TP16 (both P2P levels)
  and TP8. The decode ITL gap is fully explained by all_reduce latency.
- P2P numa costs about 64 us more per call than node at TP16.
- Per call, TP16 (about 94 us) costs about 2.4x TP8 (about 39 us).
- The isolated runs segfault at process exit after `destroy_process_group`
  (rc 139); the timings are printed before that.
- The TP16 run without all_reduce (404949) is from 2026-11-18, before the
  with-all_reduce runs (2026-11-22).

## Expert fetch time per decode step

Routed experts are offloaded to CPU memory and the active ones are gathered
over PCIe each decode step at 26 GiB/s per GPU. Each GPU fetches its TP shard
of every active expert, so the aggregate rate is 26 GiB/s x number of GPUs.

Expert size from the Hugging Face config (expert latent 3584,
`moe_intermediate_size` 3072, 896 routed experts, 16 active per token, layer 0
dense):

- Per expert: gate + up (3584 x 3072 each) + down (3072 x 3584) =
  33,030,144 params.
- MXFP4 (4-bit weights + one E8M0 scale per 32) = 0.53125 bytes/param, so
  17,547,264 bytes (16.73 MiB) per expert.
- N layers have N - 1 MoE layers, so 16 x (N - 1) active experts per decode
  token at concurrency 1.

| Config | MoE layers | Active experts | Bytes (GiB) | Aggregate BW (GiB/s) | Fetch (ms) |
| --- | --- | --- | --- | --- | --- |
| TP8, 1 node, 47 layers | 46 | 736 | 12.03 | 26 x 8 = 208 | 57.83 |
| TP16, 2 nodes, 93 layers | 92 | 1,472 | 24.06 | 26 x 16 = 416 | 57.83 |

Both configs move 1.50 GiB per GPU per decode step, so the fetch time is the
same.

Decode ITL breakdown (median, P2P node), assuming the fetch is not overlapped
with compute:

| Config | ITL (ms) | All_reduce (ms) | Expert fetch (ms) | Remainder (ms) |
| --- | --- | --- | --- | --- |
| TP8, 1 node, 47 layers | 102.32 | 5.44 | 57.83 | 39.05 |
| TP16, 2 nodes, 93 layers | 147.81 | 26.26 | 57.83 | 63.72 |

Expert fetch is about 57% of the TP8 ITL and 39% of the TP16 ITL. The
remainder (attention, shared experts, dense layers, expert GEMMs and launch
overhead) is about 0.83 ms per layer at TP8 and 0.69 ms per layer at TP16.

## Weight streaming bandwidth in the remainder

The remainder is mostly spent streaming weights from GPU memory: the
resident dense (BF16) weights and the routed experts already gathered from
CPU memory (1.50 GiB per GPU, previous section).

Dense weights read per GPU are the resident weights from vLLM's "Model
loading took" log line (11.74 GiB at TP8, 16.68 GiB at TP16) minus the
embedding shard (0.27 and 0.14 GiB), since only one embedding row is read
per token. Bandwidth is (dense + experts) / remainder.

| Config | Dense weights read (GiB) | Active experts (GiB) | Total read (GiB) | Remainder (ms) | BW per GPU (GiB/s) |
| --- | --- | --- | --- | --- | --- |
| TP8, 1 node, 47 layers | 11.47 | 1.50 | 12.97 | 39.05 | 332 |
| TP16, 2 nodes, 93 layers | 16.54 | 1.50 | 18.04 | 63.72 | 283 |

All values are per GPU per decode step.

A large part of the resident size is weights replicated on every TP rank
(next section).

These bandwidths are lower bounds on the achieved streaming rate: the
remainder also includes attention compute, KV cache reads, small kernels and
launch overhead.

## Weight breakdown and TP replication

Sizes come from the HF config and the XPU model code
(`vllm/models/kimi_k3/xpu/`). Routed experts are MXFP4 (0.53125 bytes per
parameter, including the group-32 scales). Everything else stays BF16: the
checkpoint's quantization ignore list covers attention, shared experts, the
layer-0 FFN and the LM head. The model has 93 layers: 24 MLA, 69 KDA,
layer 0 with a dense FFN and 92 MoE layers.

### Dense weights (everything except routed experts)

| Component | Layers | Params (B) | Size (GiB) | Across TP ranks |
| --- | --- | --- | --- | --- |
| KDA q/k/v/g, beta, f_b, o_proj, conv | 69 | 30.56 | 56.93 | Sharded |
| KDA f_a (gate down projection) | 69 | 0.06 | 0.12 | Replicated |
| MLA q_b, kv_b, o_proj, g_proj | 24 | 5.21 | 9.70 | Sharded |
| MLA fused_qkv_a_proj (q_a + kv_a) | 24 | 0.36 | 0.68 | Replicated |
| Shared experts (2 x 3072 intermediate) | 92 | 12.16 | 22.64 | Sharded |
| Latent MoE down + up (7168 <-> 3584) | 92 | 4.73 | 8.80 | Replicated |
| Router gate (7168 -> 896) | 92 | 0.59 | 1.10 | Replicated |
| Layer-0 dense FFN (33792 intermediate) | 1 | 0.73 | 1.35 | Sharded |
| Embedding | - | 1.17 | 2.19 | Sharded |
| LM head | - | 1.17 | 2.19 | Sharded |
| Norms, attention residual projections | 93 | 0.004 | 0.01 | Replicated |
| Total | | 56.74 | 105.71 | |

### Routed experts

Each expert is gate/up (3584 -> 2 x 3072) plus down (3072 -> 3584).

| Scope | Experts | Params | Size (MXFP4) |
| --- | --- | --- | --- |
| One expert | 1 | 33.0M | 16.73 MiB |
| Active per token, one layer | 16 | 0.53B | 267.75 MiB |
| Active per token, 92 layers | 1,472 | 48.6B | 24.06 GiB |
| All experts, one layer | 896 | 29.6B | 14.64 GiB |
| All experts, 92 layers | 82,432 | 2.72T | 1,347.12 GiB |

### Weights per GPU at TP8 and TP16 (93 layers)

| Component | TP8 per GPU (GiB) | TP16 per GPU (GiB) | TPx per GPU (GiB) |
| --- | --- | --- | --- |
| Latent MoE down + up (replicated) | 8.80 | 8.80 | 8.80 |
| Router gate (replicated) | 1.10 | 1.10 | 1.10 |
| MLA fused_qkv_a_proj (replicated) | 0.68 | 0.68 | 0.68 |
| KDA f_a, norms (replicated) | 0.13 | 0.13 | 0.13 |
| ***Replicated subtotal*** | ***10.71*** | ***10.71*** | ***10.71*** |
| KDA (sharded) | 7.12 | 3.56 | 56.93 / x |
| Shared experts (sharded) | 2.83 | 1.42 | 22.64 / x |
| MLA (sharded) | 1.21 | 0.61 | 9.70 / x |
| Embedding + LM head + layer-0 FFN (sharded) | 0.72 | 0.36 | 5.73 / x |
| ***Sharded subtotal*** | ***11.88*** | ***5.94*** | ***95.00 / x*** |
| **Dense total per GPU** | **22.58** | **16.65** | **10.71 + 95.00 / x** |
| **Replicated share of dense** | **47%** | **64%** | **10.71 / (10.71 + 95.00 / x)** |
| Active routed experts per token (sharded) | 3.01 | 1.50 | 24.06 / x |
| **Dense + active experts per GPU** | **25.59** | **18.15** | **10.71 + 119.06 / x** |
| All routed experts (sharded) | 168.39 | 84.19 | 1347.12 / x |
| **Dense + all experts per GPU** | **190.97** | **100.84** | **10.71 + 1442.12 / x** |

Dense + active experts is the weight bytes read per GPU per decode step
when the experts are fetched from CPU. Dense + all experts is the memory
per GPU with every routed expert resident.

Note on padding (not included above): the KDA fused input projection pads
its per-rank output to a multiple of 16 rows. That is 4 rows per rank at
TP8 and 10 at TP16, 3.8 MiB and 9.4 MiB per GPU over 69 layers, so it is
negligible.

The model matches the measured resident sizes: 11.73 GiB predicted vs
11.74 GiB measured (TP8, 47 layers) and 16.65 GiB vs 16.68 GiB (TP16).
Later sections use 23.37 GiB for TP8 with 93 layers (linear scaling of the
47-layer measurement); the component estimate is 22.58 GiB.

- The replicated weights are 10.71 GiB per GPU at any TP size, so going
  from TP8 to TP16 only cuts dense weights per GPU from 22.58 to 16.65 GiB.
  Summed over all ranks they take 85.7 GiB at TP8 and 171.3 GiB at TP16,
  against 10.7 GiB if stored once.
- The latent MoE projections are 82% of the replicated bytes. They are
  `ReplicatedLinear` layers with no quantization, so every rank stores and
  streams the full 98 MiB per MoE layer each decode step.
- Routed experts are not padded at TP8 or TP16. The model pads the expert
  intermediate per rank up to `min_moe_intermediate_per_partition`
  (default 256), but `serve/tp_multinode_serve.sh` overrides it to 192
  (`MIN_MOE_INTER`), so TP16 keeps 3072 / 16 = 192 per rank. With the
  default, TP16 would be padded to 256, adding 33% to the expert size per
  GPU.

## Latent MoE sharding and N3 all_reduce

Two changes cut the TP16 decode ITL (both uncommitted):

- Latent MoE projection sharding, `SHARD_UP_PROJ=1` and `SHARD_DOWN_PROJ=1`
  in `serve/tp_multinode_serve.sh` (HF overrides `shard_latent_moe_up_proj`
  and `shard_latent_moe_down_proj`).
    - The up projection (3584 -> 7168) becomes a `RowParallelLinear` without
    its own reduction. Its partial sum is reduced with the shared experts in
    the existing 14 KiB all_reduce, so it adds no collective.
    - The down projection (7168 -> 3584) becomes a `RowParallelLinear` over the
    hidden dimension and adds one 7 KiB all_reduce per MoE layer.
- N3 all_reduce, `N3_ALLREDUCE=1` (`VLLM_XPU_N3_ALLREDUCE=1`). TP all_reduces
  of at most 16 KiB go through the N3 kernel from `~/opt/tests/n3_allreduce`
  instead of XCCL, in eager mode and in XPU graph capture. At concurrency 1
  every decode all_reduce (7 and 14 KiB) uses N3; prefill and larger
  messages stay on XCCL.

With both projections sharded, the all_reduce calls per decode step are
4N - 1: 371 at 93 layers (184 x 7 KiB, 187 x 14 KiB).

### Weights per GPU, earlier vs latent sharded (93 layers)

Each latent projection is 7168 x 3584 BF16 = 49 MiB per MoE layer, 4.40 GiB
over 92 layers. Sharding one saves 4.40 x 7/8 = 3.85 GiB per GPU at TP8 and
4.40 x 15/16 = 4.13 GiB at TP16.

| Component | TP8 earlier (GiB) | TP8 up + down sharded (GiB) | TP16 earlier (GiB) | TP16 up + down sharded (GiB) | TPx up + down sharded (GiB) |
| --- | --- | --- | --- | --- | --- |
| Latent MoE down + up | 8.80 | 1.10 | 8.80 | 0.55 | 8.80 / x |
| Router gate, MLA fused_qkv_a_proj, KDA f_a, norms (replicated) | 1.91 | 1.91 | 1.91 | 1.91 | 1.91 |
| Other sharded weights | 11.88 | 11.88 | 5.94 | 5.94 | 95.00 / x |
| **Dense total per GPU** | **22.58** | **14.88** | **16.65** | **8.40** | **1.91 + 103.80 / x** |
| **Replicated share of dense** | **47%** | **13%** | **64%** | **23%** | **1.91 / (1.91 + 103.80 / x)** |
| Active routed experts per token | 3.01 | 3.01 | 1.50 | 1.50 | 24.06 / x |
| **Dense + active experts per GPU** | **25.59** | **17.89** | **18.15** | **9.90** | **1.91 + 127.86 / x** |

Predicted vs measured resident weights (vLLM "Model loading took"):

| Config | Latent up proj | Latent down proj | Predicted (GiB) | Measured (GiB) | Job |
| --- | --- | --- | --- | --- | --- |
| TP16, 93 layers | Replicated | Replicated | 16.65 | 16.68 | 406437 |
| TP16, 93 layers | Sharded | Replicated | 12.52 | 12.55 | 414602 |
| TP16, 93 layers | Sharded | Sharded | 8.40 | 8.41 | 414612 |
| TP8, 47 layers | Replicated | Replicated | 11.73 | 11.74 | 409693 |
| TP8, 47 layers | Sharded | Replicated | 9.80 | 9.81 | 409694 |
| TP8, 47 layers | Sharded | Sharded | 7.88 | 7.88 | 414639 |

The predictions are within 0.03 GiB of the measured sizes. At 47 layers
the latent projections cover 46 MoE layers (2.20 GiB each), so sharding one
saves 1.93 GiB per GPU at TP8.

### Results, 2 nodes, TP16, full model

P2P node. The runs with all_reduce skipped set `VLLM_SKIP_TP_ALLREDUCE=1`.

| Latent up proj | Latent down proj | TP all_reduce | Job | Resident weights (GiB) | Median ITL (ms) | Mean ITL (ms) | P99 ITL (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Replicated | Replicated | XCCL | 406437 | 16.68 | 147.81 | 148.02 | 153.31 |
| Replicated | Replicated | Skipped | 404949 | 16.68 | 121.55 | 121.55 | 121.96 |
| Sharded | Replicated | XCCL | 414602 | 12.55 | 140.11 | 140.34 | 145.89 |
| Sharded | Replicated | N3 | 414601 | 12.55 | 119.53 | 119.54 | 119.89 |
| Sharded | Sharded | N3 | 414612 | 8.41 | 113.36 | 113.40 | 113.89 |
| Sharded | Sharded | Skipped | 414616 | 8.41 | 105.75 | 105.74 | 106.01 |

Median ITL saving per step:

| Step | From (ms) | To (ms) | Saving (ms) |
| --- | --- | --- | --- |
| Shard latent up proj | 147.81 | 140.11 | 7.70 |
| XCCL -> N3 | 140.11 | 119.53 | 20.58 |
| Shard latent down proj | 119.53 | 113.36 | 6.17 |
| **Total** | **147.81** | **113.36** | **34.45** |

The ITL drops by 23%, from 6.77 to 8.82 tokens/s.

All_reduce time per decode step, from the median ITL delta with and without
all_reduce:

| Config | Calls | With (ms) | Without (ms) | All_reduce (ms) | Per call (us) |
| --- | --- | --- | --- | --- | --- |
| XCCL, latent replicated | 279 | 147.81 | 121.55 | 26.26 | 94.1 |
| N3, latent up + down sharded | 371 | 113.36 | 105.75 | 7.61 | 20.5 |

- N3 costs about 20 us per call against 94 us for XCCL at TP16. The
  up-proj-only runs agree: XCCL -> N3 saves 20.58 ms over 279 calls, so
  73.8 us per call and about 20.3 us left with N3.
- Each sharded latent projection removes 4.13 GiB per GPU at TP16.
  Measured: 16.68 -> 12.55 -> 8.41 GiB. The replicated weights drop from
  10.71 to 1.91 GiB per GPU.
- The skipped bytes were streamed fast. Without all_reduce, sharding both
  saves 15.80 ms for 8.27 GiB (523 GiB/s); the up proj alone with XCCL saves
  7.70 ms for 4.13 GiB (536 GiB/s). That is well above the 283 GiB/s average
  of the remainder, so the gain is less than the bytes at the average rate.
- The extra 92 down-proj all_reduces cost about 1.9 ms with N3 (92 x
  20.5 us), well below the 8.1 ms saved by not streaming the replicated
  down proj.
- The run without all_reduce and replicated latent (404949) is from
  2026-11-18, earlier than the other runs.

Decode ITL breakdown with both projections sharded and N3 (median):

| Config | ITL (ms) | All_reduce (ms) | Expert fetch (ms) | Remainder (ms) |
| --- | --- | --- | --- | --- |
| TP16, latent replicated, XCCL | 147.81 | 26.26 | 57.83 | 63.72 |
| TP16, latent sharded, N3 | 113.36 | 7.61 | 57.83 | 47.92 |

The remainder reads 8.27 GiB of dense weights plus 1.50 GiB of active
experts per GPU, 204 GiB/s. Expert fetch is now 51% of the ITL.

### Results, 1 node, TP8, 47 layers

P2P node, pcl-kini04. The runs with all_reduce skipped set
`VLLM_SKIP_TP_ALLREDUCE=1`.

| Latent up proj | Latent down proj | TP all_reduce | Job | Resident weights (GiB) | Median ITL (ms) | Mean ITL (ms) | P99 ITL (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Replicated | Replicated | XCCL | 409693 | 11.74 | 102.23 | 102.22 | 102.31 |
| Replicated | Replicated | Skipped | 406895 | 11.74 | 96.88 | 96.85 | 97.29 |
| Sharded | Replicated | XCCL | 409694 | 9.81 | 98.41 | 98.40 | 98.86 |
| Replicated | Replicated | N3 | 414637 | 11.74 | 99.38 | 99.36 | 99.46 |
| Sharded | Replicated | N3 | 414638 | 9.81 | 95.76 | 95.75 | 95.85 |
| Sharded | Sharded | N3 | 414639 | 7.88 | 92.18 | 92.17 | 92.31 |
| Sharded | Sharded | Skipped | 414640 | 7.88 | 89.56 | 89.50 | 89.95 |

Median ITL saving per step:

| Step | From (ms) | To (ms) | Saving (ms) |
| --- | --- | --- | --- |
| XCCL -> N3 | 102.23 | 99.38 | 2.85 |
| Shard latent up proj | 99.38 | 95.76 | 3.62 |
| Shard latent down proj | 95.76 | 92.18 | 3.58 |
| **Total** | **102.23** | **92.18** | **10.05** |

The ITL drops by 10%, from 9.78 to 10.85 tokens/s.

All_reduce time per decode step, from the median ITL delta with and without
all_reduce (187 calls with both projections sharded: 92 x 7 KiB,
95 x 14 KiB):

| Config | Calls | With (ms) | Without (ms) | All_reduce (ms) | Per call (us) |
| --- | --- | --- | --- | --- | --- |
| XCCL, latent replicated | 141 | 102.32 | 96.88 | 5.44 | 38.6 |
| N3, latent up + down sharded | 187 | 92.18 | 89.56 | 2.62 | 14.0 |

Decode ITL breakdown (median):

| Config | ITL (ms) | All_reduce (ms) | Expert fetch (ms) | Remainder (ms) |
| --- | --- | --- | --- | --- |
| TP8, latent replicated, XCCL | 102.32 | 5.44 | 57.83 | 39.05 |
| TP8, latent sharded, N3 | 92.18 | 2.62 | 57.83 | 31.73 |

- N3 costs about 14 us per call at TP8, against 39 us for XCCL. With the
  latent replicated, XCCL -> N3 saves 2.85 ms over 141 calls (20.2 us per
  call).
- The remainder reads 7.61 GiB of dense weights plus 1.50 GiB of active
  experts per GPU, 287 GiB/s (332 GiB/s with the latent replicated).
  Expert fetch is now 63% of the ITL.
- Without all_reduce, sharding both projections saves 7.32 ms for 3.85 GiB,
  526 GiB/s, the same marginal rate as TP16 (523 GiB/s). Fitting the
  remainder as a fixed part plus bytes at 526 GiB/s leaves about 0.31 ms per
  layer at both TP8 (14.4 ms over 47 layers) and TP16 (29.2 ms over 93
  layers).
- The run without all_reduce and replicated latent (406895) is from
  2026-11-23; the N3 runs are from 2026-11-30.

### Accuracy

- Sharding: `tests/models/kimi_k3/test_xpu_latent_up_proj_shard.py` compares
  `KimiMoE` at TP2 and TP4 (up proj sharded, with and without the down proj
  sharded) against TP1 and the replicated layer. Outputs match within bf16
  reduction-order noise (max abs error 9.8e-3 at an output scale of 0.66),
  and the test checks the expected all_reduce count.
- N3: Kimi-Linear-48B-A3B-Instruct with real weights, 6 fixed chat prompts at
  temperature 0. At TP8 and TP16 the N3 outputs differ from XCCL only in
  wording, within XCCL run-to-run noise; the TP16 N3 output is identical to
  an earlier TP8 XCCL run. One bf16 token is 4.5 KiB for this model, so 1-
  and 2-token decode steps use N3.

| Kimi-Linear config | XCCL job | XCCL median ITL (ms) | N3 job | N3 median ITL (ms) |
| --- | --- | --- | --- | --- |
| TP8, 1 node | 414573 | 7.32 | 414585 | 6.10 |
| TP16, 2 nodes | 414591 | 9.38 | 414592 | 6.09 |

## Projected ITL for CRI

All projections use latent up + down proj sharding and N3 all_reduce. The
B70 measured rows show both the earlier replicated latent with XCCL and the
sharded latent with N3.

Assumptions:

- Projections use the full model, 93 layers (92 MoE layers, 371 all_reduce
  calls). B70 rows marked measured are the runs above.
- All_reduce time as measured on B70 with N3: 14.0 us per call at TP8
  (5.20 ms), 7.61 ms at TP16 (2 nodes, P2P node).
- Expert fetch over PCIe at 26 GiB/s per GPU, as on B70. With 16 CRI GPUs
  all routed experts fit in GPU memory, so there is no fetch.
- Weight streaming at the same efficiency as the B70 TP8 run:
  287 / 600 = 47.9% of peak. CRI peak 1.2 TiB/s (1228.8 GiB/s) gives
  588 GiB/s; B70 stays at 287 GiB/s.

Bytes streamed per GPU per decode step:

- Resident weights at 93 layers and TP8: 23.37 GiB with the latent
  replicated (scaled from the 47-layer run), minus 2 x 3.85 GiB for the
  sharded latent projections = 15.67 GiB, minus the 0.27 GiB embedding
  shard = 15.40 GiB dense. At TP16 the measured 8.41 GiB (8.27 GiB dense)
  is used.
- Active experts: 1,472 x 16.73 MiB = 24.06 GiB, so 3.01 GiB per GPU at
  TP8 and 1.50 GiB at TP16.
- Total: 18.41 GiB (TP8), 9.77 GiB (TP16).

| GPU | Config | Latent MoE + all_reduce | All_reduce (ms) | Expert fetch (ms) | Weight streaming BW per GPU (GiB/s) | Weight streaming (ms) | ITL (ms) | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B70 | 8 GPUs (TP8), 47 layers, measured | Replicated + XCCL | 5.44 | 57.83 | 332 | 39.05 | 102.32 | 9.77 |
| B70 | 8 GPUs (TP8), 47 layers, measured | Sharded + N3 | 2.62 | 57.83 | 287 | 31.73 | 92.18 | 10.85 |
| B70 | 8 GPUs (TP8), 93 layers, projected | Sharded + N3 | 5.20 | 115.65 | 287 | 64.12 | 184.97 | 5.41 |
| B70 | 16 GPUs (TP16), 93 layers, measured | Replicated + XCCL | 26.26 | 57.83 | 283 | 63.72 | 147.81 | 6.77 |
| B70 | 16 GPUs (TP16), 93 layers, measured | Sharded + N3 | 7.61 | 57.83 | 204 | 47.92 | 113.36 | 8.82 |
| B70 | 16 GPUs (TP16), 93 layers, perfect expert caching | Sharded + N3 | 7.61 | 0 | 204 | 47.92 | 55.53 | 18.01 |
| CRI | 8 GPUs (TP8), 93 layers | Sharded + N3 | 5.20 | 115.65 | 588 | 31.31 | 152.16 | 6.57 |
| CRI | 16 GPUs (TP16), 93 layers, experts resident | Sharded + N3 | 7.61 | 0 | 588 | 16.62 | 24.23 | 41.27 |
| CRI | 8 GPUs (TP8), 93 layers, perfect expert caching | Sharded + N3 | 5.20 | 0 | 588 | 31.31 | 36.51 | 27.39 |

Tokens/s is 1000 / ITL, single-stream decode at concurrency 1.

- With experts fetched from CPU, expert fetch over PCIe is 76% of the CRI
  TP8 ITL; the higher memory bandwidth only shortens weight streaming.
- Removing the expert fetch brings CRI ITL to 24 ms at TP16 (experts
  resident) and 37 ms at TP8 (perfect caching). On B70 TP16, perfect expert
  caching halves the ITL to 55.53 ms; the B70 cache only holds about 25% of
  the experts, see [Expert caching on B70 TP16](#expert-caching-on-b70-tp16).
- TP16 pays only 2.4 ms more all_reduce than TP8 and streams about half
  the bytes per GPU, so it is 34% faster than TP8 with perfect caching.
- Scaling the whole remainder by peak bandwidth assumes the non-bandwidth
  part (about 0.31 ms per layer on B70, previous section) also speeds up on
  CRI. If it stays at 29 ms over 93 layers and bytes stream at the B70
  marginal 88% of peak (1,077 GiB/s), CRI TP16 with experts resident is
  about 46 ms instead of 24 ms.

## KV cache at 250K context

KV cache per sequence from the Hugging Face config, with the defaults
`kv_cache_dtype=auto` (bf16) and a fp32 KDA recurrent state:

- MLA, 24 full-attention layers: latent 512 + RoPE 64 = 576 values x 2 B =
  1,152 B per token per layer, so 27,648 B per token. At 250,000 tokens:
  6.44 GiB.
- KDA, 69 layers: recurrent state 96 heads x 128 x 128 in fp32 (6 MiB) plus
  conv state 3 x 36,864 in bf16 (216 KiB) per layer, 428.6 MiB in total. This
  does not grow with context length.

TP does not shard the MLA cache. The latent is shared by all heads (one KV
head), so every TP rank stores and reads the full 6.44 GiB. The KDA state is
sharded by heads.

| Config | MLA KV per GPU (GiB) | KDA state per GPU (GiB) | Total per GPU (GiB) |
| --- | --- | --- | --- |
| TP8 | 6.44 | 0.05 | 6.49 |
| TP16 | 6.44 | 0.03 | 6.46 |

Decode reads the whole MLA cache once per token, assuming one 250K
sequence fits on the GPU. The ITL below adds that read, at the same per-GPU
streaming bandwidth as the weights, to the ITL from the previous section.
The KDA state read is already in the measured runs since it does not depend
on context length. MLA decode with 12 (TP8) or 6 (TP16) heads per GPU is
about 23 FLOP per byte read, so it is bandwidth bound.

Memory per GPU is resident weights plus KV cache. Resident weights exclude
the routed experts (on CPU), with the latent projections sharded:
15.67 GiB at TP8 with 93 layers (projected) and 8.41 GiB at TP16
(measured). With all experts resident at TP16 the
routed experts add 84.19 GiB per GPU (92 x 896 x 16.73 MiB = 1,347 GiB in
total). The CRI perfect caching row assumes an expert cache of 50% of all
routed experts (673.56 GiB), so 84.19 GiB per GPU at TP8. The B70 TP16
perfect caching rows use the expert cache that fits in B70 memory (about
17 to 25% of the experts, see
[Expert caching on B70 TP16](#expert-caching-on-b70-tp16)) and assume every
active expert hits.

| GPU | Config | Weights + KV cache per GPU (GiB) | ITL at short context (ms) | KV streaming BW per GPU (GiB/s) | KV read (ms) | ITL at 250K (ms) | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B70 | 8 GPUs (TP8), 93 layers, projected | 15.67 + 6.49 = 22.16 | 184.97 | 287 | 22.43 | 207.40 | 4.82 |
| B70 | 16 GPUs (TP16), 93 layers | 8.41 + 6.46 = 14.87 | 113.36 | 204 | 31.59 | 144.95 | 6.90 |
| B70 | 16 GPUs (TP16), 93 layers, perfect expert caching | 8.41 + 14.38 + 6.46 = 29.25 | 55.53 | 204 | 31.59 | 87.12 | 11.48 |
| CRI | 8 GPUs (TP8), 93 layers | 15.67 + 6.49 = 22.16 | 152.16 | 588 | 10.95 | 163.11 | 6.13 |
| CRI | 16 GPUs (TP16), 93 layers, experts resident | 8.41 + 84.19 + 6.46 = 99.06 | 24.23 | 588 | 10.95 | 35.18 | 28.43 |
| CRI | 8 GPUs (TP8), 93 layers, perfect expert caching | 15.67 + 84.19 + 6.49 = 106.35 | 36.51 | 588 | 10.95 | 47.46 | 21.07 |

- At 250K the KV read adds 30% (TP8) to 45% (TP16) to the CRI ITL once the
  expert fetch is removed.
- The KV read at the average remainder rate is pessimistic: at the 526 GiB/s
  marginal rate, B70 TP16 reads the cache in 12.2 ms instead of 31.59 ms.
- Adding GPUs does not shrink the per-GPU KV read with TP alone, since each
  rank reads the full cache.

## Decode context parallel (DCP) at 250K context

DCP splits the MLA cache by tokens across a group of TP ranks (the DCP
group is consecutive TP ranks, so DCP8 stays inside one node). Each rank
runs attention for all heads over its slice of tokens and the partial
outputs are merged with their log-sum-exp (LSE). The KDA layers are not
affected. The XPU Kimi K3 model does not support DCP yet; this is an
estimate.

With the default `dcp_comm_backend=ag_rs`, each MLA layer adds three
collectives per decode step on top of the TP all_reduce
(`vllm/v1/attention/ops/dcp.py`):

1. All_gather of the query over heads: 576 bf16 values per local head.
2. All_gather of the LSE: one fp32 value per head (96 heads at TP8 DCP8 and
   TP16 DCP16, 48 at TP16 DCP8).
3. Reduce_scatter of the attention output over heads: 512 bf16 values per
   head.

Message sizes per MLA layer and decode step, with D the DCP size and
H = D x (96 / TP) the heads covered by the DCP group:

| Collective | What moves | Size | TP8, DCP8 (H = 96) | TP16, DCP8 (H = 48) | TP16, DCP16 (H = 96) |
| --- | --- | --- | --- | --- | --- |
| Q all_gather | Query of the local heads (latent 512 + RoPE 64), gathered to all H heads | H x 576 x 2 B | 108 KiB | 54 KiB | 108 KiB |
| LSE all_gather | One fp32 LSE per head from each of the D ranks | D x H x 4 B | 3 KiB | 1.5 KiB | 6 KiB |
| Output reduce_scatter | Partial output of all H heads in latent space (512), scattered back to the local heads | H x 512 x 2 B | 96 KiB | 48 KiB | 96 KiB |

These sizes do not depend on context length. Each rank produces one partial
output and one LSE per head however many tokens it attends over, so the
collective cost is the same at 4K and 250K. Context length only sets the
per-rank KV read (250K / D tokens). The sizes scale with the number of
tokens decoded per step (batch size, or speculative / MTP tokens).

Isolated graph-mode latency with `torch_coll_bench.py` (reduce_scatter
added), same 2026.2 env and P2P node, 50 warmup / 200 timed iterations,
bf16, correctness checked at 108 KiB. Jobs 406919 (1x8, pcl-kini04) and
406920 (2x8). Sizes are the total gathered size (all_gather) and the total
input size (reduce_scatter); latency is taken at the next measured size up.

| Config | Q all_gather | LSE all_gather | Output reduce_scatter | Per MLA layer (us) | 24 layers (ms) |
| --- | --- | --- | --- | --- | --- |
| TP8, DCP8, 1 node | 108 KiB: 23.34 us | 3 KiB: 41.30 us | 96 KiB: 23.16 us | 87.80 | 2.11 |
| TP16, DCP8, within node | 54 KiB: 23.07 us | 1.5 KiB: 41.36 us | 48 KiB: 22.84 us | 87.27 | 2.09 |
| TP16, DCP16, 2 nodes | 108 KiB: 78.19 us | 6 KiB: 82.36 us | 96 KiB: 60.64 us | 221.19 | 5.31 |

Latency (us) by size, graph mode:

| Collective | Topology | 1.7 KiB | 3.4 KiB | 6.8 KiB | 13.5 KiB | 27 KiB | 54 KiB | 108 KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_gather | 1x8 | 41.36 | 41.30 | 36.50 | 22.73 | 22.87 | 23.07 | 23.34 |
| reduce_scatter | 1x8 | 39.53 | 38.60 | 29.62 | 25.05 | 22.68 | 22.84 | 23.16 |
| all_gather | 2x8 | 108.23 | 81.62 | 82.36 | 75.64 | 76.56 | 76.60 | 78.19 |
| reduce_scatter | 2x8 | 81.10 | 79.93 | 57.36 | 57.33 | 57.14 | 58.12 | 60.64 |

In graph mode, sizes below about 13.5 KiB are slower than larger ones
(eager is 26 to 29 us flat at 1x8), so the small LSE all_gather is the most
expensive of the three within a node.

ITL at 250K with DCP: the short-context ITL plus the per-GPU KV read (at
the weight streaming bandwidth) plus the DCP collectives. CRI uses the B70
collective latencies, as for all_reduce. KV cache per GPU is the MLA KV
divided by the DCP size (0.80 GiB at DCP8, 0.40 GiB at DCP16) plus the KDA
state sharded by TP. Weights are as in the previous section.

| GPU | Config | Weights + KV cache per GPU (GiB) | ITL at short context (ms) | KV read (ms) | DCP collectives (ms) | ITL at 250K (ms) | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B70 | 8 GPUs (TP8, DCP8), 93 layers, projected | 15.67 + 0.86 = 16.53 | 184.97 | 2.80 | 2.11 | 189.88 | 5.27 |
| B70 | 16 GPUs (TP16, DCP8), 93 layers | 8.41 + 0.83 = 9.24 | 113.36 | 3.95 | 2.09 | 119.40 | 8.38 |
| B70 | 16 GPUs (TP16, DCP16), 93 layers | 8.41 + 0.43 = 8.84 | 113.36 | 1.97 | 5.31 | 120.64 | 8.29 |
| B70 | 16 GPUs (TP16, DCP8), perfect expert caching | 8.41 + 20.01 + 0.83 = 29.25 | 55.53 | 3.95 | 2.09 | 61.57 | 16.24 |
| B70 | 16 GPUs (TP16, DCP16), perfect expert caching | 8.41 + 20.41 + 0.43 = 29.25 | 55.53 | 1.97 | 5.31 | 62.81 | 15.92 |
| CRI | 8 GPUs (TP8, DCP8), 93 layers | 15.67 + 0.86 = 16.53 | 152.16 | 1.37 | 2.11 | 155.64 | 6.43 |
| CRI | 16 GPUs (TP16, DCP8), experts resident | 8.41 + 84.19 + 0.83 = 93.43 | 24.23 | 1.37 | 2.09 | 27.69 | 36.11 |
| CRI | 16 GPUs (TP16, DCP16), experts resident | 8.41 + 84.19 + 0.43 = 93.03 | 24.23 | 0.68 | 5.31 | 30.22 | 33.09 |
| CRI | 8 GPUs (TP8, DCP8), perfect expert caching | 15.67 + 84.19 + 0.86 = 100.72 | 36.51 | 1.37 | 2.11 | 39.99 | 25.01 |

The DCP collectives (all_gather, reduce_scatter) stay on XCCL; N3 only
replaces the all_reduce.

- With the expert fetch removed, DCP8 cuts the CRI ITL at 250K by 16%
  (TP8) to 21% (TP16).
- At TP16, DCP8 is better than DCP16: the cross-node collectives cost
  2.5x more than the intra-node ones, which outweighs the halved KV read.
- DCP does not change the attention FLOPs per GPU (about 157 GFLOP per token
  at 250K, TP8), only the bytes read. The KV read times assume the MLA
  kernel stays bandwidth bound, which needs about 56 TFLOPS at B70 TP8 DCP8.

## Expert caching on B70 TP16

B70 has 31.25 GiB per GPU (vLLM `total_memory`). Keeping 2 GiB for the
runtime and activations leaves 29.25 GiB for weights, KV cache and an
expert cache. With the latent projections sharded, the resident weights
are 8.41 GiB at TP16, and all routed experts are 84.19 GiB per GPU, so the
expert cache holds a fraction f of the experts:

| Context | KV cache per GPU (GiB) | Expert cache per GPU (GiB) | f | ITL, no cache (ms) | Tokens/s, no cache | ITL, uniform routing (ms) | Tokens/s, uniform routing | ITL, perfect caching (ms) | Tokens/s, perfect caching |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Short | 0 | 20.84 | 25% | 113.36 | 8.82 | 99.05 | 10.10 | 55.53 | 18.01 |
| 250K | 6.46 | 14.38 | 17% | 144.95 | 6.90 | 135.07 | 7.40 | 87.12 | 11.48 |
| 250K, DCP8 | 0.83 | 20.01 | 24% | 119.40 | 8.38 | 105.65 | 9.47 | 61.57 | 16.24 |
| 250K, DCP16 | 0.43 | 20.41 | 24% | 120.64 | 8.29 | 106.62 | 9.38 | 62.81 | 15.92 |

The fetch time scales with the miss rate:
ITL = ITL without fetch + 57.83 ms x (1 - hit rate).

- Uniform routing (hit rate = f) is the lower bound on the benefit: about
  14 ms saved at short context. Perfect caching (hit rate 1) is the upper
  bound and saves the full 57.83 ms.
- The real hit rate depends on how skewed the routing is and on the cache
  policy; it needs to be measured with real weights and prompts.
- At 250K without DCP the KV cache takes 6.46 GiB that would otherwise hold
  7.7% more of the experts. DCP frees most of it.
- Perfect caching on B70 TP16 (55.53 ms) is 2.3x the CRI TP16 projection
  with experts resident (24.23 ms): same all_reduce, and the remainder
  scales with the 2.9x higher bandwidth.

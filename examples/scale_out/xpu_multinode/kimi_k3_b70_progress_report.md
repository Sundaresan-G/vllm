# Kimi K3 decode on 16 Intel Arc Pro B70 GPUs: progress

**Kimi K3.** The model has 93 layers: 24 MLA and 69 KDA (linear attention).
Layer 0 has a dense FFN. Each of the other 92 layers is MoE, with 896 routed
experts and 2 shared experts.

| Weights | Params | Dtype | Size |
| --- | --- | --- | --- |
| Dense (attention, shared experts, latent MoE projections, router, embedding, LM head) | 56.7B | BF16 | 105.7 GiB |
| Routed experts (92 x 896) | 2.72T | MXFP4 | 1,347 GiB |
| **Total** | **2.78T** | | **1,453 GiB (1.42 TiB)** |

**Sparsity and expert offload.** Only 16 of the 896 routed experts are active
per token in each layer (1.8%). One expert is 16.73 MiB, so a token needs
268 MiB of expert weights per layer and 24.06 GiB over all 92 MoE layers.

This sparsity lets us run Kimi K3 with vLLM at TP16 on 16 B70 GPUs: 2 nodes
with 8 GPUs each, 16 x 32 GB = 512 GB in total. The routed experts stay in
CPU memory, and the GPUs hold only the dense weights. Each decode step
fetches only the active experts, on demand. Each GPU fetches its TP shard,
1.50 GiB per step, over PCIe at 26 GiB/s. The 4 GPUs on a socket share
only two PCIe links to the Xeon, which limits each GPU to that rate.

**Baseline decode.** The median ITL at concurrency 1 was 147.81 ms
(6.77 tokens/s). It splits into three parts:

```text
|<-all_reduce->|<------- expert fetch ------>|<-- dense weight streaming --->|
|   26.26 ms   |          57.83 ms           |           63.72 ms            |
|     18%      |             39%             |              43%              |
```

- **All_reduce:** the ITL difference between runs with and without TP
  all_reduce.
- **Expert fetch:** 1.50 GiB per GPU at 26 GiB/s.
- **Dense weight streaming:** the rest. This covers the dense weights,
  compute and launch overhead.

**All_reduce.** Each layer issues three TP all_reduces, two of 14 KiB and one
of 7 KiB, so 279 per decode step. At these sizes the all_reduce is latency
bound.

The best oneCCL (XCCL) setting we found takes about 94 us per call in vLLM
with XPU graphs, 26.26 ms per step. In a standalone graph benchmark it takes
89 us at 14 KiB.

Our custom N3 all_reduce takes 16.3 us at 8 KiB and 17.9 us at 14 KiB in the
same standalone benchmark, 5x faster than oneCCL. In vLLM it takes 20.5 us
per call (4.6x faster), which saves 20.6 ms per decode step.

**Replicated weights.** At TP16 each GPU held 16.68 GiB of dense weights.
Only 5.94 GiB of that is sharded; 10.71 GiB is replicated on every rank.
Most of the replicated part is the latent MoE up and down projections
(7168 <-> 3584, BF16), 8.80 GiB per GPU. Every rank also streamed them in
every decode step.

**Weight sharding.** We shard both latent projections across the TP ranks.
This cuts the resident weights from 16.68 to 8.41 GiB per GPU, and the
replicated part from 10.71 to 1.91 GiB.

- **Up projection:** its partial sum is reduced in the existing 14 KiB
  all_reduce, so it adds no communication.
- **Down projection:** it adds one 7 KiB all_reduce per MoE layer, taking
  the step from 279 to 371 all_reduces. With N3 this costs about 1.9 ms and
  saves about 8 ms of weight streaming.

**Overall.**

| Step | ITL (ms) | Tokens/s |
| --- | --- | --- |
| Baseline (replicated latent, XCCL) | 147.81 | 6.77 |
| + shard latent up projection | 140.11 | 7.14 |
| + N3 all_reduce | 119.53 | 8.37 |
| + shard latent down projection | 113.36 | 8.82 |

The ITL is 23% lower and tokens/s is 30% higher.

```text
Baseline 147.81 ms |###########|=======================|.........................|
Now      113.36 ms |###|=======================|...................|
                    # all_reduce   = expert fetch   . dense weight streaming
```

| Part | Baseline (ms) | Now (ms) | Status |
| --- | --- | --- | --- |
| All_reduce | 26.26 | 7.61 | Optimized: 371 calls x 20.5 us |
| Routed expert fetch from CPU | 57.83 | 57.83 | Limited by PCIe: 2 GPUs share each link to the Xeon, 26 GiB/s per GPU |
| Dense weight streaming | 63.72 | 47.92 | Poor: 204 GiB/s per GPU, about a third of peak |

**Next steps.**

- **Smart expert caching (main focus).** Expert fetch is now 51% of the ITL.
    - Today every active expert is fetched on demand.
    - If every active expert were already on the GPU, the ITL would be
    55.53 ms (18 tokens/s).
    - After the weights, KV cache and runtime, B70 memory holds only about
    20% of the experts per GPU. The gain depends on routing skew and the
    cache policy, which we will study with real weights and prompts.
- **Faster dense streaming.** Dense weights stream at only 204 GiB/s per
  GPU, about a third of peak. Each layer runs many tiny kernels, so we will
  look into optimizing and fusing them.
- **Long context.**
    - All numbers so far use a negligible context.
    - With the weights sharded, each GPU has room for a 250K-token KV cache
    (6.46 GiB per GPU).
    - At that length, reading the MLA cache adds to the ITL in every decode
    step, because every TP rank reads the full cache (expected 6.9 tokens/s
    at 250K, 25 with perfect expert caching and dense streaming at about
    500 GiB/s). We will explore decode context parallel (DCP), which splits
    the cache by tokens across GPUs to bring the ITL back down (expected
    8.4 tokens/s at 250K with DCP8, 32 with perfect expert caching and
    dense streaming at about 500 GiB/s).

**Hardware setup.** There are two nodes, each with a two-socket Xeon. Each
socket (NUMA domain) has 4 B70 GPUs and 2 mlx5 400 Gb/s NICs behind a
Broadcom PEX890xx Gen5 PCIe switch.

```text
Per node (x2: pcl-kini03, pcl-kini04)
+------------ NUMA0 -------------+       +------------ NUMA1 -------------+
| Xeon socket 0 + DRAM (experts) |<=====>| Xeon socket 1 + DRAM (experts) |
|     PCIe link 1   PCIe link 2  |       |     PCIe link 3   PCIe link 4  |
|          |             |       |       |          |             |       |
|   PEX890xx Gen5 switch 0       |       |   PEX890xx Gen5 switch 1       |
|   [GPU0 GPU1 mlx5_0]           |       |   [GPU4 GPU5 mlx5_2]           |
|   [GPU2 GPU3 mlx5_1]           |       |   [GPU6 GPU7 mlx5_3]           |
+--------------------------------+       +--------------------------------+
         mlx5_0..3, 400 Gb/s each  ==>  InfiniBand switch  <==  other node
```

Each `[ ]` is a virtual switch with its own upstream PCIe link to the Xeon,
shared by its 2 GPUs and NIC. GPU g uses NIC `mlx5_(g/2)`.

**N3 all_reduce.** N3 is a SYCL kernel that follows the topology with a
hierarchical full exchange:

1. Within each NUMA domain, the 4 GPUs exchange their full inputs with direct
   GPU-to-GPU PCIe writes and sum them.
2. Each GPU swaps its partial sum with its partner GPU in the other NUMA
   domain, also with direct PCIe writes. For small messages these have lower
   latency than going through the NIC.
3. Each GPU swaps its node sum with the same GPU on the other node over mlx5
   GPU-direct RDMA. A CPU proxy thread drives libfabric for this step,
   polling a generation counter that the kernel advances.

There are no host waits in steady state, so the whole all_reduce can be
captured in an XPU graph.

<!-- vLLM uses N3 for TP all_reduces of up to 16 KiB, enabled with
`VLLM_XPU_N3_ALLREDUCE=1`. That covers every decode all_reduce at
concurrency 1. Larger messages stay on XCCL.

**Accuracy.**

- All Kimi K3 runs use dummy weights.
- The sharding was checked with a layer test that compares TP2 and TP4
  against TP1.
- N3 was checked on Kimi-Linear-48B with real weights. -->

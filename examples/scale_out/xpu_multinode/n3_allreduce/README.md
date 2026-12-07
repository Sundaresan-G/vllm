# Standalone N3 allreduce

`n3_allreduce.cpp` and `n3_allreduce.hpp` contain the SYCL kernel API. Build the
kernel without `N3_ALLREDUCE_TEST_MAIN` for library or binding use. To build the
smoke executable, define `N3_ALLREDUCE_TEST_MAIN` and link `n3_allreduce_test.cpp`.
The test driver owns its MPI bootstrap, Level Zero IPC setup, and libfabric
proxy; it does not link the original allreduce benchmark or oneCCL.
The Slurm launcher builds in a temporary subdirectory of the local `tmp/`
folder and removes that subdirectory when the job exits.

Submit the Slurm launchers from the vLLM repository root (or set `N3_SRC` to
this directory). The toolchain paths default to `$HOME/opt`; override `OPT`,
`DLE`, `LF`, `CCL_PREFIX`, `INTEL_GPU_VARS` and `ENV_PREFIX` as needed.
On the two-node Battlemage setup:

```sh
sbatch --wait -w pcl-kini03,pcl-kini04 \
    examples/scale_out/xpu_multinode/n3_allreduce/run_slurm.sh
```

The kernel always uses hierarchical full exchange: full inputs within each NUMA
half, full partial sums with the cross-NUMA partner, and full node sums with the
cross-node peer. By default the launcher checks 7 KiB and 16 KiB with BF16.
For a single case, pass bytes per GPU, dtype
(`bf16|fp16|fp32`), and iteration count after the script path. For example:

```sh
sbatch --wait -w pcl-kini03,pcl-kini04 \
    examples/scale_out/xpu_multinode/n3_allreduce/run_slurm.sh 16384 bf16 8
```

The test uses eight MPI ranks per node, verifies every output element on every
rank with changing inputs, and fails the job on a timeout or mismatch.
Append `--graph` to a single case for one-op and 1,000-op graph timings.
Timing is one graph submission and wait divided by its op
count, reported as the median of per-replay maxima over ranks (15 samples for
one op and 5 for 1,000 ops, plus one untimed warm-up each).

## Two-node comparison with oneCCL

With a 1,000-op SYCL graph on 16 GPUs (2 nodes), BF16, correctness checked on
all ranks, per-op time:

| Size | oneCCL (ring, scale-out proxy) | N3 |
| --- | --- | --- |
| 8 KiB | 89.12 us | 16.32 us |
| 14 KiB | 88.77 us | 17.93 us |
| 16 KiB | 88.86 us | 18.64 us |

## PyTorch XPU integration

Run the Torch build script with Bash to create `libn3_allreduce.so` and the
`_n3_torch` pybind extension in the local `tmp/torch` directory. Add that
directory and this source directory to `PYTHONPATH`. The Torch Slurm launcher
starts one `torchrun` agent per node with eight workers. It tests eager execution
and capture/replay with PyTorch XPU tensors; pass
`--nodes=1` to Slurm for the single-node case.
Set `N3_GRAPH_PERF=1` when submitting to compare 1,000-op BF16 graphs at
8, 14, and 16 KiB against native `torch.distributed.all_reduce` (XCCL),
with one warm-up and five timed replays per path and size.
Use `N3_GRAPH_PERF=custom` to time only the custom path at 8 and 16 KiB.
For diagnosis, `N3_TEST_MODE=native` runs only native XCCL eager correctness
checks at 16.5, 8, and 16 KiB. `N3_TEST_MODE=custom` runs those checks before
opening the N3 session, then runs the custom correctness and graph tests
without interleaving the 16.5 KiB native fallback.

With `TORCH_N3_ALLREDUCE=1`, initialize `n3_torch.AllReduce()`
collectively after initializing the PyTorch default process group, on the XPU
stream that will run the collectives. Use its `all_reduce(tensor)` in place of
`torch.distributed.all_reduce(tensor)`. N3 handles in-place SUM for contiguous,
16-byte-aligned BF16/FP16/FP32 XPU tensors with no gradients and a nonzero payload
divisible by 512 bytes and **at most 16 KiB**. Larger payloads, unsupported
tensors, other groups/ops and `async_op=True` keep PyTorch's native behavior.
This is opt-in at the call site; it does not monkey-patch PyTorch or oneCCL.
This interface targets the default world group. vLLM does not use it; with
`VLLM_XPU_N3_ALLREDUCE=1` and this build directory on `PYTHONPATH`, the XPU
communicator opens `_n3_torch` directly for TP8/TP16 groups (see
`N3_ALLREDUCE=1` in `../serve/tp_multinode_serve.sh`).

The custom path needs one or two nodes with eight consecutive Torch ranks per
node and one bound in-order XPU stream per rank. It reads `LOCAL_RANK` from
torchrun unless supplied explicitly. With one node
it uses `hier1_ll` (full exchange within each NUMA half and one cross-NUMA swap),
without a NIC or CPU proxy. With two nodes it adds the N3 rail exchange. Ranks must dispatch
identical collective sequences and sizes. The Torch session uses a CPU Gloo
group only for setup and teardown; it does not require MPI. Workers must trust
one another: bootstrap uses object collectives to exchange native handles.
Steady-state custom calls do not host-wait. Unlike the oneCCL replay host task,
N3's GPU kernel advances the generation at execution time. On two nodes, the
dedicated proxy polls that generation and drives libfabric. Capture on the bound stream;
keep captured tensors and the session alive until all graphs are destroyed and
all replays finish. Call `close()` collectively on the main thread before
destroying the Torch process group. On two nodes, set `FI_VERBS_DEVICE_NAME`
per rank to the local GPU's NIC before setup (the Slurm launcher does this).

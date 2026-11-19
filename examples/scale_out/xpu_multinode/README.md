# Kimi-K3 multi-node serving on XPU

Layout: `setup/` build scripts for the source-built XPU stack, `serve/` launch
scripts, `tools/` log/profile analysis (`merge_timings.py`), `runs/`
(gitignored) all run outputs.

## Software stack

Intel GPUs (BMG) only. Everything below the vLLM layer is built from source
against the oneAPI 2026.2 compiler.

| Component | Version | Install prefix |
| --- | --- | --- |
| oneAPI Deep Learning Essentials | 2026.2: DPC++/C++ compiler 2026.2.0 (2026.2.0.20261001), MKL 2026.2, TCM 1.6, UMF 1.2, PTI 1.2 | `~/opt/intel/oneapi-dle-2026.2` |
| GPU driver (NEO) | [compute-runtime](https://github.com/intel/compute-runtime) master `e0c5d3a2b57078036ed0b873c8467a60374d725e` (2026-11-09, "fix: load SIP header file next to SIP binary"), Level Zero loader v1.35.0, IGC + gmmlib from release 26.40.40196.8 | `~/opt/intel-gpu/neo-master-e0c5d3a2b5` |
| libfabric | [main](https://github.com/ofiwg/libfabric) `790f0fb944f4cbeeb4381c99db6ba827ce5ded27` + `setup/lf-afib-rxm-fix.patch` (rxm AF_IB peer lookup); verbs/rxm/shm/tcp, `--with-ze` | `~/opt/libfabric-main-afibfix-ze-2026.0` |
| oneCCL | v2 2022.3 from an internal source tree with additional patches; `CCL_ENABLE_ARCB=ON` | `~/opt/oneccl/2022.3-src-2026.2-bmg` |
| Intel MPI | 2021.19.2 (`impi-rt` / `impi-devel` wheels); launcher and oneCCL tests only | `~/opt/intel/impi-2021.19.2` |
| PyTorch | v2.15.0 from source (`2.15.0+xpu`), torch-xpu-ops `1dda266d` (pinned by `third_party/xpu.txt`); `USE_XCCL=1`, `TORCH_XPU_ARCH_LIST=bmg` | conda env `xpu_src_2026.2`, wheel in `~/opt/wheels` |
| Python deps | triton 3.9.0+xpu / triton-xpu 3.9.0, torchvision 0.29.2+xpu, torchaudio 2.11.1+xpu, torchcodec 0.17.0+cpu | |
| vllm-xpu-kernels | `d7a13b4` ([PR #480](https://github.com/vllm-project/vllm-xpu-kernels/pull/480), KDA / Kimi-Linear); AOT `bmg,bmg-g21-a0,bmg-g31-a0`, `VLLM_XPU_ENABLE_XE3P=OFF` | `~/vllm/vllm-xpu-kernels-2026.2` |
| vLLM | this tree, editable, `VLLM_VERSION_OVERRIDE=v0.28.1rc0+kimi.xpu.src2026.2` | conda env `vllm_0.28.1rc0+kimi_xpu_src_2026.2` |

The DLE `setvars.sh` is never sourced: its bundled oneCCL 2022.2 and
libfabric 2.6 would shadow the source-built ones. Only the individual
component `env/vars.sh` scripts are used.

## Installation Instructions

All scripts are staged (`STAGES="..."` reruns a subset) and keep their
intermediate trees under `~/opt/src`. Run them from this directory, in order.

### 1. GPU driver (NEO + Level Zero)

```bash
bash setup/build_neo_master.sh      # STAGES="l0 neo vars"
```

Clones compute-runtime at the pinned commit if `~/opt/src/neo/compute-runtime`
is missing and builds it with the system gcc (`NEO_SKIP_UNIT_TESTS=1`,
`DISABLE_LIBVA=1`). It also adds the plain `ocloc` link that Triton XPU AOT
needs and writes `intel_gpu_vars.sh` and `intel.icd` into the prefix.

### 2. oneCCL, PyTorch (and libfabric)

```bash
screen -dmS xpu262 bash -c 'CCL_SRC=<oneccl-v2 tree> bash setup/build_xpu_src_2026.2.sh > build_xpu_src_2026.2_$(date +%Y%m%d_%H%M%S).log 2>&1'
STAGES=wheel bash setup/build_xpu_src_2026.2.sh     # torch wheel -> ~/opt/wheels
```

Default stages are `impi env oneccl torch verify`:

- `impi`: Intel MPI from the PyPI wheels (DLE ships no `mpi.h` / `mpicc`).
- `env`: conda env `xpu_src_2026.2` with the DLE 2026.2 components and NEO.
- `oneccl`: builds the internal oneCCL tree in `CCL_SRC` (already patched)
  with icx/icpx, plus its benchmarks and tests
  (`~/opt/oneccl-benchmarks/2022.3-src-2026.2-bmg`).
- `torch`: v2.15.0 worktree `~/pytorch-2.15` built against that oneCCL. GCC 14
  needs `-Wno-error=free-nonheap-object` for torch-xpu-ops, which is patched in
  when `-Werror` is present.
- `libfabric` (opt-in): rebuilds libfabric with the rxm patch. By default the
  existing `~/opt/libfabric-main-afibfix-ze-2026.0` is reused.

### 3. vLLM + vllm-xpu-kernels

```bash
screen -dmS vllm262 bash -c 'bash setup/build_vllm_xpu_src_2026.2.sh > build_vllm_xpu_src_2026.2_$(date +%Y%m%d_%H%M%S).log 2>&1'
```

Stages `wheel env deps vllm kernels verify` create
`vllm_0.28.1rc0+kimi_xpu_src_2026.2`. In that env:

- torch is the source-built wheel, pinned via a constraints file.
- `requirements/xpu.txt` is installed without its torch/triton/kernels pins.
- vLLM is an editable install of this tree; its `.so` files move into the env's
  own `build/__editable__.vllm-*` dir.
- vllm-xpu-kernels is built from PR #480.
- `setup/xpu-vars-2026.2.activate.sh` is installed as
  `etc/conda/activate.d/xpu-vars.activate.sh`.

### Runtime environment (`xpu-vars-2026.2.activate.sh`)

Every value keeps a caller-provided override.

- `LD_PRELOAD` Intel `libiomp5` as the single OpenMP runtime (torch 2.15 loads
  both libgomp and libomp, and `Tensor.pin_memory()` hits libomp `kmp_runtime`
  asserts). `XPU_OMP_PRELOAD=` disables it.
- oneCCL over OFI: `FI_PROVIDER="verbs;ofi_rxm"`, `CCL_ATL_HMEM=1`, direct and
  pipelined GPU RDMA.
- `CCL_SYCL_P2P_LEVEL=node` (oneCCL default): GPU IPC across the whole node.
  `numa` keeps IPC within a NUMA node and sends cross-NUMA traffic over the
  NICs. `node` is faster for small messages, `numa` for large ones. Decode ITL
  is dominated by small collectives, so `node` is the default here (TP16 median
  ITL 148 ms vs 166 ms with `numa`).
- `PROXY=1` (default) enables the oneCCL scale-out proxy for all collectives.
- `GRAPH_SCALEOUT=1` (default, needs the proxy) forces graph-safe scale-out
  algorithms (`ring`, alltoall `scatter`). Under XPU graph capture "auto"
  otherwise picks host-staged "direct".
- `CCL_SYCL_HOST_TASK_TYPE=eventless`: the default host task cannot be captured
  in a graph and hung in eager allreduce. Requires the 2026.2 compiler.
- NEO: `NEOReadDebugKeys=1`, `RenderCompressedBuffersEnabled=0`,
  `EnableImplicitScaling=0`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`.

## Run Scripts

### Multi-node TP x PP

```bash
bash serve/tp_multinode_serve.sh                    # TP=16 over 2 nodes
PP=2 bash serve/tp_multinode_serve.sh               # TP=8 x PP=2 over 2 nodes
```

See the header of `serve/tp_multinode_serve.sh` for all knobs. Logs, profiles
and step timings go to `runs/`. To merge per-rank step timings
(`VLLM_LOG_STEP_TIMINGS=1`):

```bash
python tools/merge_timings.py runs/vllm_step_timings_<job>
```

### Single node

```bash
cd runs && sbatch ../serve/pure_gpu_trial.sh
```

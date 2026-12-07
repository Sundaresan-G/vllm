#!/usr/bin/env bash
#SBATCH --partition=bmtxb70
#SBATCH --job-name=n3_torch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
# shellcheck disable=SC1090,SC2016

set -eo pipefail
nodes=${SLURM_JOB_NUM_NODES:-0}
[[ $nodes == 1 || $nodes == 2 ]] || { echo 'Requires one or two Slurm nodes.' >&2; exit 1; }
OPT=${OPT:-$HOME/opt}
# Slurm may execute a spooled copy of this script, not the original file.
SRC=${N3_SRC:-${SLURM_SUBMIT_DIR}/examples/scale_out/xpu_multinode/n3_allreduce}
DLE=${DLE:-$OPT/intel/oneapi-dle-2026.2}
LF=${LF:-$OPT/libfabric-main-afibfix-ze-rndv0-2026.0}
CCL=${CCL_PREFIX:-$OPT/oneccl/2022.3-src-2026.2-bmg}
INTEL_GPU_VARS=${INTEL_GPU_VARS:-$OPT/intel-gpu/neo-master-e0c5d3a2b5/intel_gpu_vars.sh}
ENV_PREFIX=${ENV_PREFIX:-$HOME/miniforge3/envs/vllm_0.28.1rc0+kimi_xpu_src_2026.2}

unset LD_PRELOAD CPATH LIBRARY_PATH FI_PROVIDER_PATH ONEAPI_DEVICE_SELECTOR
export LD_LIBRARY_PATH=
source "$DLE/compiler/2026.2/env/vars.sh" >/dev/null
export TCM_ROOT="$DLE/tcm/1.6"
source "$DLE/tcm/1.6/env/vars.sh" >/dev/null
source "$DLE/umf/1.2/env/vars.sh" >/dev/null
source "$DLE/pti/1.2/env/vars.sh" >/dev/null
source "$INTEL_GPU_VARS"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$CCL/lib:$LF/lib:$DLE/mkl/2026.2/lib:${LD_LIBRARY_PATH}"
export LD_PRELOAD="$LF/lib/libfabric.so.1"
export CCL_PROCESS_LAUNCHER=none CCL_SYCL_P2P_LEVEL=node CCL_SYCL_HOST_TASK_TYPE=eventless
export CCL_OFI_LIBRARY_PATH="$LF/lib/libfabric.so" CCL_ATL_TRANSPORT=ofi CCL_ATL_HMEM=1
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
export CCL_SYCL_ENABLE_DIRECT_GPU_RDMA=1 CCL_SYCL_ENABLE_ALLREDUCE_SCALEOUT_PROXY=1
export FI_PROVIDER='verbs;ofi_rxm' FI_HMEM=ze MLX5_SCATTER_TO_CQE=0
export NEOReadDebugKeys=1 RenderCompressedBuffersEnabled=0 EnableImplicitScaling=0
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZE_AFFINITY_MASK=0,1,2,3,4,5,6,7
export N3_ALLOW_PIDFD=1
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export PYTHONPATH="${N3_BUILD_DIR:-$SRC/tmp/torch}:$SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

srun --ntasks="$nodes" --ntasks-per-node=1 --cpu-bind=none bash -c '
    set -eu
    py=$1
    script=$2
    exec "$py" -m torch.distributed.run --nnodes="$SLURM_JOB_NUM_NODES" --nproc-per-node=8 \
        --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        --max-restarts=0 --no-python bash -c '\''
            set -eu
            r=${LOCAL_RANK:?missing torchrun local rank}
            if [[ -n ${CCL_OFI_DOMAIN_NAMES:-} ]]; then
                unset FI_VERBS_DEVICE_NAME
            else
                export FI_VERBS_DEVICE_NAME=mlx5_$((r / 2))
            fi
            export CCL_LOCAL_RANK=$r CCL_LOCAL_SIZE=$LOCAL_WORLD_SIZE
            exec numactl --cpunodebind=$((r / 4)) --membind=$((r / 4)) "$@"
        '\'' worker "$py" -u "$script"
' agent "$ENV_PREFIX/bin/python" "$SRC/test_torch_n3.py"
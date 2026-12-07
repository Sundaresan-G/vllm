#!/usr/bin/env bash
#SBATCH --partition=bmtxb70
#SBATCH --job-name=n3_allreduce
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --exclusive
#SBATCH --time=00:05:00
# shellcheck disable=SC1090,SC2016

set -eo pipefail
bench_args=("$@")
if [[ -z ${SLURM_JOB_ID:-} || ${SLURM_JOB_NUM_NODES:-0} != 2 ]]; then
    echo 'Submit this script with sbatch on exactly two GPU nodes.' >&2
    exit 1
fi

# Slurm may execute a spooled copy of this script, not the original file.
OPT=${OPT:-$HOME/opt}
SRC=${N3_SRC:-${SLURM_SUBMIT_DIR}/examples/scale_out/xpu_multinode/n3_allreduce}
DLE=${DLE:-${OPT}/intel/oneapi-dle-2026.2}
MPI_HOME=${MPI_HOME:-${OPT}/intel/impi-2021.19.2}
LF=${LF:-${OPT}/libfabric-main-afibfix-ze-rndv0-2026.0}
INTEL_GPU_VARS=${INTEL_GPU_VARS:-${OPT}/intel-gpu/neo-master-e0c5d3a2b5/intel_gpu_vars.sh}

unset LD_PRELOAD CONDA_PREFIX CONDA_DEFAULT_ENV CPATH LIBRARY_PATH FI_PROVIDER_PATH I_MPI_ROOT ONEAPI_DEVICE_SELECTOR
export LD_LIBRARY_PATH=
source "${DLE}/compiler/2026.2/env/vars.sh" >/dev/null
export TCM_ROOT=${DLE}/tcm/1.6
source "${DLE}/tcm/1.6/env/vars.sh" >/dev/null
source "${DLE}/umf/1.2/env/vars.sh" >/dev/null
source "${INTEL_GPU_VARS}"
source "${MPI_HOME}/env/vars.sh" >/dev/null
export LD_LIBRARY_PATH="${LF}/lib:${LD_LIBRARY_PATH}"
if [[ -d ${LF}/lib/libfabric ]]; then export FI_PROVIDER_PATH=${LF}/lib/libfabric; fi
export I_MPI_OFI_LIBRARY=${LF}/lib/libfabric.so I_MPI_OFI_LIBRARY_INTERNAL=0 I_MPI_PIN=0
export I_MPI_HYDRA_IFACE=${I_MPI_HYDRA_IFACE:-enp0s20f0u6c2}
export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=off I_MPI_HYDRA_BOOTSTRAP=slurm
export FI_PROVIDER=${FI_PROVIDER:-verbs\;ofi_rxm} FI_HMEM=${FI_HMEM:-ze} MLX5_SCATTER_TO_CQE=0
export NEOReadDebugKeys=1 RenderCompressedBuffersEnabled=0 EnableImplicitScaling=0
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZE_AFFINITY_MASK=0,1,2,3,4,5,6,7

mkdir -p "${SRC}/tmp"
build=$(mktemp -d "${SRC}/tmp/build.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
TMPDIR="${build}" mpiicpx -std=c++20 -fsycl -O3 -Wall -DN3_ALLREDUCE_TEST_MAIN -I"${LF}/include" \
    "${SRC}/n3_allreduce.cpp" "${SRC}/n3_allreduce_test.cpp" \
    -L"${LF}/lib" -Wl,-rpath,"${LF}/lib" -lfabric -lze_loader -o "${build}/n3_allreduce_test"

wrap='set -eu
r=${MPI_LOCALRANKID:?missing MPI local rank}
export ONEAPI_DEVICE_SELECTOR=level_zero:${r}
if [[ -n ${CCL_OFI_DOMAIN_NAMES:-} ]]; then
    unset FI_VERBS_DEVICE_NAME
else
    export FI_VERBS_DEVICE_NAME=mlx5_$((r / 2))
fi
exec numactl --cpunodebind=$((r / 4)) --membind=$((r / 4)) "$@"'
run() {
    timeout --kill-after=5 "${TMO:-90}" "${MPI_HOME}/bin/mpirun" -n 16 -ppn 8 \
        bash -c "${wrap}" wrap "${build}/n3_allreduce_test" "$@"
}
if ((${#bench_args[@]})); then
    run "${bench_args[@]}"
else
    run 7168 bf16 8
    run 16384 bf16 8
fi
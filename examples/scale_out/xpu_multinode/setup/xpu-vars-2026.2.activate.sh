#!/bin/bash
# shellcheck disable=SC1090
# XPU runtime for the source-built 2026.2 stack: oneAPI DLE 2026.2
# (~/opt/intel/oneapi-dle-2026.2: compiler/mkl 2026.2, tcm 1.6, umf 1.2, pti 1.2), Intel GPU
# driver (NEO master e0c5d3a2b5 + level-zero 1.35 from ~/opt/intel-gpu, NUMA-aware host USM),
# oneCCL ~/opt/oneccl/2022.3-src-2026.2-bmg (internal source + additional patches; torch 2.15
# is built against it), libfabric ~/opt/libfabric-main-afibfix-ze-2026.0,
# Intel MPI 2021.19.2 (~/opt/intel/impi-2021.19.2) as launcher only. Does not source the DLE
# setvars.sh (its bundled oneCCL 2022.2 / libfabric 2.6 would shadow ours).
# Every knob below keeps a caller-provided value.
# Installed as etc/conda/activate.d/xpu-vars.activate.sh by build_vllm_xpu_src_2026.2.sh.

case $- in *u*) _xv_set_u=1; set +u ;; *) _xv_set_u= ;; esac

_xv_opt=${XPU_OPT:-${HOME}/opt}
_xv_oneapi=${XPU_ONEAPI:-${_xv_opt}/intel/oneapi-dle-2026.2}
_xv_mpi=${XPU_MPI:-${_xv_opt}/intel/impi-2021.19.2}
_xv_ccl=${XPU_CCL_PREFIX:-${_xv_opt}/oneccl/2022.3-src-2026.2-bmg}
_xv_lf=${XPU_LF:-${_xv_opt}/libfabric-main-afibfix-ze-2026.0}

# Stale values from a previously sourced setvars.sh / oneapi-vars.sh / impi-rt.
unset FI_PROVIDER_PATH CCL_CONFIGURATION CCL_CONFIGURATION_PATH I_MPI_ROOT

. "${_xv_oneapi}/compiler/2026.2/env/vars.sh" >/dev/null 2>&1
# torch 2.15 loads both libgomp and system libomp; the CPU copy in
# Tensor.pin_memory() then hits libomp "kmp_runtime.cpp(7700) t_stack_id"
# asserts (vLLM UVA expert offload). Preloading Intel libiomp5 as the single
# OpenMP runtime avoids it. Set XPU_OMP_PRELOAD= to disable.
_xv_iomp=${XPU_OMP_PRELOAD-${_xv_oneapi}/compiler/2026.2/lib/libiomp5.so}
if [ -n "${_xv_iomp}" ] && [[ ":${LD_PRELOAD:-}:" != *":${_xv_iomp}:"* ]]; then
    export LD_PRELOAD=${_xv_iomp}${LD_PRELOAD:+:${LD_PRELOAD}}
fi
. "${_xv_oneapi}/mkl/2026.2/env/vars.sh" >/dev/null
export TCM_ROOT=${_xv_oneapi}/tcm/1.6
. "${_xv_oneapi}/tcm/1.6/env/vars.sh" >/dev/null
. "${_xv_oneapi}/umf/1.2/env/vars.sh" >/dev/null 2>&1
. "${_xv_oneapi}/pti/1.2/env/vars.sh" >/dev/null
. "${XPU_GPU_VARS:-${_xv_opt}/intel-gpu/neo-master-e0c5d3a2b5/intel_gpu_vars.sh}"
. "${_xv_mpi}/env/vars.sh"

export CCL_ROOT=${_xv_ccl}
export CPATH="${_xv_ccl}/include${CPATH:+:${CPATH}}"
export LD_LIBRARY_PATH="${_xv_ccl}/lib:${_xv_lf}/lib:${LD_LIBRARY_PATH}"
export PATH="${_xv_lf}/bin:${PATH}"
[ -d "${_xv_lf}/lib/libfabric" ] && export FI_PROVIDER_PATH="${_xv_lf}/lib/libfabric"

export I_MPI_OFI_LIBRARY="${_xv_lf}/lib/libfabric.so"
export I_MPI_OFI_LIBRARY_INTERNAL=0
export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=${I_MPI_JOB_RESPECT_PROCESS_PLACEMENT:-off}
export I_MPI_HYDRA_IFACE=${I_MPI_HYDRA_IFACE:-enp0s20f0u6c2}

export CCL_PROCESS_LAUNCHER=${CCL_PROCESS_LAUNCHER:-none}
export CCL_ATL_TRANSPORT=ofi
export FI_PROVIDER=${FI_PROVIDER:-"verbs;ofi_rxm"}
export CCL_OFI_LIBRARY_PATH="${_xv_lf}/lib/libfabric.so"
export CCL_ATL_HMEM=${CCL_ATL_HMEM:-1}
export CCL_SYCL_ENABLE_DIRECT_GPU_RDMA=${CCL_SYCL_ENABLE_DIRECT_GPU_RDMA:-1}
export CCL_SYCL_ENABLE_PIPELINE_GPU_RDMA=${CCL_SYCL_ENABLE_PIPELINE_GPU_RDMA:-1}
export CCL_SYCL_PIPELINE_GPU_RDMA=${CCL_SYCL_PIPELINE_GPU_RDMA:-2}
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=${CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK:-0}
# node (oneCCL default): GPU IPC across the node, faster for small messages.
# numa sends cross-NUMA traffic (with the additional oneCCL patches also
# send/recv) over the NICs, faster for large messages. node for decode ITL.
export CCL_SYCL_P2P_LEVEL=${CCL_SYCL_P2P_LEVEL:-node}
# Scale-out proxy; PROXY=0 at activation disables all of it.
_xv_proxy=${PROXY:-1}
export CCL_SYCL_ENABLE_ALLREDUCE_SCALEOUT_PROXY=${CCL_SYCL_ENABLE_ALLREDUCE_SCALEOUT_PROXY:-${_xv_proxy}}
export CCL_SYCL_ENABLE_REDUCE_SCATTER_SCALEOUT_PROXY=${CCL_SYCL_ENABLE_REDUCE_SCATTER_SCALEOUT_PROXY:-${_xv_proxy}}
export CCL_SYCL_ENABLE_ALLGATHERV_SCALEOUT_PROXY=${CCL_SYCL_ENABLE_ALLGATHERV_SCALEOUT_PROXY:-${_xv_proxy}}
export CCL_SYCL_ENABLE_ALLTOALL_SCALEOUT_PROXY=${CCL_SYCL_ENABLE_ALLTOALL_SCALEOUT_PROXY:-${_xv_proxy}}
export CCL_SYCL_ENABLE_BROADCAST_SCALEOUT_PROXY=${CCL_SYCL_ENABLE_BROADCAST_SCALEOUT_PROXY:-${_xv_proxy}}
export CCL_SYCL_BROADCAST_SCATTER_ALLGATHER_ENABLE=${CCL_SYCL_BROADCAST_SCATTER_ALLGATHER_ENABLE:-${_xv_proxy}}
export CCL_SYCL_BROADCAST_SCATTER_ALLGATHER_FORCE=${CCL_SYCL_BROADCAST_SCATTER_ALLGATHER_FORCE:-0}
# XPU/SYCL graph capture: oneCCL's "auto" scale-out selection always picks
# "direct" while the queue is recording (coll/algorithms/utils/sycl_selection.cpp),
# even with the proxy on. Under OFI, allreduce/reduce_scatter "direct" is host
# staging + a CPU recursive-doubling reduce: a captured 64-256 MiB allreduce
# drops from ~36 to ~3 GiB/s (2026.0 jobs 401196 vs 401210).
# Forcing the proxy-backed algorithms keeps the GPU-RDMA pipeline inside the graph.
# They are only legal under recording with the matching *_SCALEOUT_PROXY=1
# (otherwise oneCCL throws), so they are set only when the proxy is on;
# GRAPH_SCALEOUT=0 at activation leaves "auto". Cost (job 401216, 1 node,
# scale-out = cross-NUMA): eager allreduce is unchanged or faster; captured
# allreduce <=512 KiB is ~+50 us, break-even ~512 KiB-1 MiB, then 2-10x faster.
# Eager alltoall >256 MiB uses scatter instead of gdr_only_pairwise.
if [ "${_xv_proxy}" = 1 ] && [ "${GRAPH_SCALEOUT:-1}" = 1 ]; then
    export CCL_SYCL_ALLREDUCE_SCALEOUT=${CCL_SYCL_ALLREDUCE_SCALEOUT:-ring}
    export CCL_SYCL_REDUCE_SCATTER_SCALEOUT=${CCL_SYCL_REDUCE_SCATTER_SCALEOUT:-ring}
    # Also covers allgather (torch all_gather_into_tensor): allgather_sycl uses the
    # allgatherv scale-out selector. CCL_ALLGATHER_SCALEOUT is the non-SYCL path only.
    export CCL_SYCL_ALLGATHERV_SCALEOUT=${CCL_SYCL_ALLGATHERV_SCALEOUT:-ring}
    # Only "scatter" has an alltoall proxy (gdr_only_pairwise/numa_gdr_split throw under graph).
    export CCL_SYCL_ALLTOALL_SCALEOUT=${CCL_SYCL_ALLTOALL_SCALEOUT:-scatter}
fi
# Host tasks via syclexp::host_task (restricted). The default ("auto" -> handler
# host_task) throws "Only restricted host tasks may be captured in native
# recording mode" under graph capture (oneCCL swallows it, so the collective is
# missing from the graph), and also hung in eager 1 MiB allreduce on kini01
# (404605). eventless passed eager+graph checks (404608). 2026.2 compiler only.
export CCL_SYCL_HOST_TASK_TYPE=${CCL_SYCL_HOST_TASK_TYPE:-eventless}

export MLX5_SCATTER_TO_CQE=${MLX5_SCATTER_TO_CQE:-0}
export NEOReadDebugKeys=${NEOReadDebugKeys:-1}
export RenderCompressedBuffersEnabled=${RenderCompressedBuffersEnabled:-0}
export EnableImplicitScaling=${EnableImplicitScaling:-0}
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=${ZE_ENABLE_PCI_ID_DEVICE_ORDER:-1}

unset _xv_opt _xv_oneapi _xv_mpi _xv_ccl _xv_lf _xv_proxy _xv_iomp
[ -n "${_xv_set_u}" ] && set -u
unset _xv_set_u

#!/bin/bash
#SBATCH --job-name=vllm_pptp
#SBATCH --output=slurm-pptp-%j.out
#SBATCH --time=02:59:00

# ===========================================================================
# Unified single/multi-node PP+TP online serving + benchmark for Kimi-K3 on
# XPU. Covers single-node (PP=1) and multi-node runs; sizes the allocation
# from PP.
#
# LAUNCH WITH bash (NOT sbatch). The script computes the node count from PP and
# submits itself via sbatch:
#   PP=1 TP=8 bash pp_tp_serve.sh            # single node, 8-way TP
#   PP=2 TP=8 bash pp_tp_serve.sh            # two nodes, PP=2 x TP=8
#   PP=4 TP=8 bash pp_tp_serve.sh            # four nodes, PP=4 x TP=8
# Common overrides:
#   NUM_LAYERS=6 DUMMY_WEIGHTS=1 PP=2 bash pp_tp_serve.sh
#   VLLM_LOG_STEP_TIMINGS=1 NUM_PROMPTS=20 PP=2 bash pp_tp_serve.sh
#
# Three phases, selected by env markers:
#   1. bash launcher (no $SLURM_JOB_ID): sbatch --nodes=PP <self>.
#   2. sbatch head   ($SLURM_JOB_ID set, PP_UNDER_SRUN unset): resolve the
#      head-node IP for the xccl rendezvous, then srun fan-out to the PP nodes.
#   3. per-node body (PP_UNDER_SRUN=1): per-node NUMA GPU placement; node 0
#      serves + benchmarks, nodes 1..PP-1 run headless PP-stage workers. For
#      PP=1 node 0 is the whole job (no headless worker, no cross-node flags).
# ===========================================================================

set -x

PIDS=()
MODEL=${MODEL:-"moonshotai/Kimi-K3"}
INPUT_LEN=${INPUT_LEN:-4}
OUTPUT_LEN=${OUTPUT_LEN:-21}
NUM_PROMPTS=${NUM_PROMPTS:-3}

# Pipeline- and tensor-parallel sizes. TP is the GPUs per node; PP is the node
# count. world_size = PP * TP. PP=1 is a single-node TP-only run.
PP=${PP:-2}
TP=${TP:-8}

# Client concurrency for `vllm bench serve`. To keep a PP pipeline full you need
# at least PP independent requests in flight (one per stage), so default to PP.
# Raise for throughput; set 1 to force the single-request bubble.
MAX_CONCURRENCY=${MAX_CONCURRENCY:-$PP}

# Nodes used by this topology (= PP). world_size = PP * TP must equal total GPUs
# across the used nodes.
NNODES_USED=${NNODES_USED:-$PP}

# UVA CPU offloading of expert weights (matched by ".experts."), up to
# CPU_OFFLOAD_GB per GPU. Set to 0 to disable.
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-2000}
CPU_OFFLOAD_PARAMS=${CPU_OFFLOAD_PARAMS:-experts}

# DUMMY_WEIGHTS=1 -> --load-format dummy (random weights, every kernel/memory
#   path still runs; output is garbage but fast to bring up).
# NUM_LAYERS=<N>  -> truncate to the first N decoder layers (nested under
#   text_config for Kimi-K3). N=0 keeps the full model (all layers).
DUMMY_WEIGHTS=${DUMMY_WEIGHTS:-1}
NUM_LAYERS=${NUM_LAYERS:-0}

EXTRA_SERVE_ARGS=""
if [[ "$DUMMY_WEIGHTS" == "1" ]]; then
    EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS} --load-format dummy"
fi
if [[ "$NUM_LAYERS" != "0" ]]; then
    EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS} --hf-overrides '{\"text_config\":{\"num_hidden_layers\":${NUM_LAYERS}}}'"
fi

# Torch profiler: USE_PROFILER=1 enables the torch profiler on every serve
# process (--profiler-config, so node-1+ PP-stage workers also capture) and
# triggers a capture window during `vllm bench serve` (--profile). Default off.
USE_PROFILER=${USE_PROFILER:-0}
PROFILER_DIR=${PROFILER_DIR:-"./vllm_profile"}
PROFILER_CONFIG_JSON=${PROFILER_CONFIG_JSON:-'{"profiler": "torch", "torch_profiler_dir": "'"${PROFILER_DIR}"'", "torch_profiler_record_shapes": 1, "torch_profiler_with_flops": 1, "torch_profiler_with_stack": 0, "torch_profiler_with_memory": 1}'}
PROFILER_SERVE_ARGS=""
PROFILE_BENCH_ARG=""
if [[ "$USE_PROFILER" == "1" ]]; then
    PROFILER_SERVE_ARGS="--profiler-config '${PROFILER_CONFIG_JSON}'"
    PROFILE_BENCH_ARG="--profile"
fi

# Host-memory / GPU-memory monitoring.
#   MEM_WATCH=1          -> background loop prints per-node host memory (and
#                           nvtop GPU mem) every MEM_WATCH_INTERVAL seconds.
#   USE_NVTOP=1          -> include `sudo nvtop -s` GPU mem_util in the dumps.
MEM_WATCH=${MEM_WATCH:-1}
MEM_WATCH_INTERVAL=${MEM_WATCH_INTERVAL:-30}
USE_NVTOP=${USE_NVTOP:-1}

GPU_ENV=${GPU_ENV:-"vllm_0.28.1rc0+kimi_xpu"}
CONDA_BASE=${CONDA_BASE:-"/data/nfs_home/sundares/miniforge3"}
SCRIPT_DIR=${SCRIPT_DIR:-"/data/nfs_home/sundares/vllm/vllm/examples/others/nixl_connector"}
SELF="${SCRIPT_DIR}/pp_tp_serve.sh"

# sbatch submission knobs (used by the bash launcher phase).
PARTITION=${PARTITION:-bmtxb70}
JOB_NAME=${JOB_NAME:-vllm_pptp}
TIME_LIMIT=${TIME_LIMIT:-02:59:00}
OUTPUT_PATTERN=${OUTPUT_PATTERN:-"slurm-pptp-%j.out"}

# Full set of knobs forwarded across the bash->sbatch->srun boundaries.
_FORWARD_ENV=(
    MODEL INPUT_LEN OUTPUT_LEN NUM_PROMPTS PP TP MAX_CONCURRENCY NNODES_USED
    CPU_OFFLOAD_GB CPU_OFFLOAD_PARAMS DUMMY_WEIGHTS NUM_LAYERS
    USE_PROFILER PROFILER_DIR PROFILER_CONFIG_JSON
    MEM_WATCH MEM_WATCH_INTERVAL USE_NVTOP
    GPU_ENV CONDA_BASE SCRIPT_DIR GPU_SCHEME
    PINNED_MAX_ROUND_MB
    CCL_ATL_HMEM CCL_WORKER_AFFINITY CCL_OFI_DOMAIN_NAMES
    CCL_SYCL_ENABLE_DIRECT_GPU_RDMA CCL_SYCL_ENABLE_PIPELINE_GPU_RDMA
    CCL_SYCL_PIPELINE_GPU_RDMA
    VLLM_LOG_STEP_TIMINGS VLLM_STEP_TIMING_LOG_DIR
    VLLM_XPU_MOE_GATHER_OFFLOAD VLLM_XPU_ENABLE_XPU_GRAPH VLLM_LOGGING_LEVEL
    MASTER_PORT
)

# ---------------------------------------------------------------------------
# Phase 1: bash launcher. No SLURM context yet -> size the allocation from PP
# and submit this same script via sbatch. This is the intended entry point.
# ---------------------------------------------------------------------------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    if [[ ! -f "$SELF" ]]; then
        echo "[launcher] cannot find shared script at $SELF" >&2
        exit 1
    fi
    export "${_FORWARD_ENV[@]}"
    echo "[launcher] submitting sbatch: nodes=${NNODES_USED} (PP=${PP}) TP=${TP}" \
         "partition=${PARTITION} self=${SELF}"
    exec sbatch --nodes="${NNODES_USED}" --ntasks-per-node=1 \
        --partition="${PARTITION}" --job-name="${JOB_NAME}" \
        --output="${OUTPUT_PATTERN}" --time="${TIME_LIMIT}" \
        --export=ALL "${SELF}"
fi

# ---------------------------------------------------------------------------
# Phase 2: sbatch head (one task on the batch host). Resolve the head-node IP
# for the xccl rendezvous, then fan out to the PP nodes with srun.
# ---------------------------------------------------------------------------
if [[ -z "${PP_UNDER_SRUN:-}" ]]; then
    if [[ "${SLURM_NNODES:-1}" -lt "$NNODES_USED" ]]; then
        echo "[launcher] allocation=${SLURM_NNODES} < needed ${NNODES_USED}" \
             "(PP=${PP}); launch with 'bash ${SELF##*/}' so it sizes the job." >&2
        exit 1
    fi
    mapfile -t _hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    MASTER_HOST="${_hosts[0]}"
    MASTER_ADDR=$(getent hosts "$MASTER_HOST" | awk '{print $1; exit}')
    [[ -z "$MASTER_ADDR" ]] && MASTER_ADDR="$MASTER_HOST"
    export MASTER_ADDR
    export MASTER_PORT="${MASTER_PORT:-29500}"
    export PP_UNDER_SRUN=1
    echo "[launcher] nodes=${_hosts[*]} master_addr=${MASTER_ADDR}" \
         "port=${MASTER_PORT} self=${SELF}"
    srun --nodes="${NNODES_USED}" --ntasks="${NNODES_USED}" \
        --kill-on-bad-exit=1 --ntasks-per-node=1 --export=ALL bash "$SELF"
    exit $?
fi

# ===========================================================================
# Phase 3: per-node body (under srun)
# ===========================================================================
NODE_RANK=${SLURM_PROCID:-0}

hostname
echo "[node ${NODE_RANK}] master_addr=${MASTER_ADDR:-} port=${MASTER_PORT:-} PP=${PP} TP=${TP}"
numactl -H | grep -E 'node [0-9]+ (size|free)'

# ---------------------------------------------------------------------------
# Per-node NUMA GPU placement. Each node has its own TP GPUs, so the BDF-sorted
# mask is computed locally; TP ranks on this node map onto this node's GPUs.
#   linear     - consecutive GPUs: rank g -> BDF GPU g (node0 first, then node1).
#   interleave - round-robin across NUMA nodes.
# ---------------------------------------------------------------------------
ZE_AFFINITY_ENV=""
NUMA_BIND_SERVE_ARGS=""
GPU_SCHEME=${GPU_SCHEME:-linear}
if [[ -n "$GPU_SCHEME" ]]; then
    mapfile -t _gpu_bdf_node < <(
        for d in /sys/bus/pci/devices/*; do
            cls=$(cat "$d/class" 2>/dev/null)
            ven=$(cat "$d/vendor" 2>/dev/null)
            [[ "$ven" == "0x8086" && "$cls" == 0x0300* ]] || continue
            echo "$(basename "$d") $(cat "$d/numa_node" 2>/dev/null)"
        done | sort
    )
    n_gpu="${#_gpu_bdf_node[@]}"
    if [[ "$n_gpu" -lt "$TP" ]]; then
        echo "GPU_SCHEME: need $TP Intel GPUs, found $n_gpu" >&2
        exit 1
    fi
    order=()
    case "$GPU_SCHEME" in
        linear)
            for ((g = 0; g < TP; g++)); do order+=("$g"); done
            ;;
        interleave)
            declare -A _bucket=()
            _nodes_seen=()
            for ((g = 0; g < n_gpu; g++)); do
                nn="${_gpu_bdf_node[g]##* }"
                [[ -z "$nn" || "$nn" == "-1" ]] && nn=0
                [[ -z "${_bucket[$nn]:-}" ]] && _nodes_seen+=("$nn")
                _bucket[$nn]="${_bucket[$nn]:-} $g"
            done
            mapfile -t _sorted_nodes < <(printf '%s\n' "${_nodes_seen[@]}" | sort -n)
            declare -A _cursor=()
            while [[ "${#order[@]}" -lt "$TP" ]]; do
                _progressed=0
                for nn in "${_sorted_nodes[@]}"; do
                    read -r -a _arr <<<"${_bucket[$nn]}"
                    idx="${_cursor[$nn]:-0}"
                    if [[ "$idx" -lt "${#_arr[@]}" ]]; then
                        order+=("${_arr[$idx]}")
                        _cursor[$nn]=$((idx + 1))
                        _progressed=1
                        [[ "${#order[@]}" -ge "$TP" ]] && break
                    fi
                done
                [[ "$_progressed" -eq 0 ]] && break
            done
            ;;
        *)
            echo "GPU_SCHEME: unknown scheme '$GPU_SCHEME' (use linear|interleave)" >&2
            exit 1
            ;;
    esac
    mask_ids=(); node_list=()
    rank=0
    for gi in "${order[@]}"; do
        entry="${_gpu_bdf_node[gi]}"
        bdf="${entry%% *}"
        nn="${entry##* }"
        [[ -z "$nn" || "$nn" == "-1" ]] && nn=0
        mask_ids+=("$gi")
        node_list+=("$nn")
        echo "GPU_SCHEME(${GPU_SCHEME}) node${NODE_RANK}: rank${rank} -> xpu:${rank} = idx${gi}(${bdf}) node${nn}"
        rank=$((rank + 1))
    done
    ze_mask=$(
        IFS=,
        echo "${mask_ids[*]}"
    )
    ZE_AFFINITY_ENV="ZE_AFFINITY_MASK=${ze_mask}"
    # numactl --cpunodebind/--membind per worker; the NEO driver places
    # pinned/USM-host memory on the bound node.
    NUMA_BIND_SERVE_ARGS="--numa-bind --numa-bind-nodes ${node_list[*]}"
fi

export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-DEBUG}

# Disable PyTorch's power-of-two pinned-host rounding so each UVA expert buffer
# is allocated at its true size (see the UVA offload rationale in the repo).
PINNED_MAX_ROUND_MB=${PINNED_MAX_ROUND_MB:-0}
if [[ "$PINNED_MAX_ROUND_MB" != "max" ]]; then
    export PYTORCH_ALLOC_CONF="pinned_max_round_threshold_mb:${PINNED_MAX_ROUND_MB}"
fi

# oneCCL comm env. The stack (oneCCL 2022.3 src build, libfabric
# ~/opt/libfabric-main-afibfix-ze-2026.0) and the transport defaults (ofi,
# FI_PROVIDER=verbs;ofi_rxm, GPU-direct RDMA) come from the conda env's
# activate.d/xpu-vars.activate.sh. Only the per-rank layout is set here:
#   - local coords: CCL_PROCESS_LAUNCHER=torchrun reads LOCAL_RANK (set per
#     worker by xpu_worker) and LOCAL_WORLD_SIZE (= TP GPUs per node; vLLM
#     would default it to the whole world).
#   - NIC: CCL_OFI_DOMAIN_NAMES is indexed by local rank, so the rank on GPU g
#     uses mlx5_<g/2>. Set on one node too: with CCL_SYCL_P2P_LEVEL=numa,
#     cross-NUMA peers go through scale-out. vLLM has no XPU hook to set
#     FI_VERBS_DEVICE_NAME per worker.
#   - CCL worker thread on the core above each rank's (g<4: 2+4g, else
#     62+4(g-4)).
CCL_LAYOUT_ENV="CCL_PROCESS_LAUNCHER=torchrun LOCAL_WORLD_SIZE=${TP}"
_ccl_wrk=(); _ccl_nic=()
for ((r = 0; r < TP; r++)); do
    g=${mask_ids[r]:-$r}
    c=$(( g < 4 ? 2 + 4 * g : 62 + 4 * (g - 4) ))
    _ccl_wrk+=("$((c + 1))")
    _ccl_nic+=("mlx5_$((g / 2))")
done
export CCL_WORKER_AFFINITY=${CCL_WORKER_AFFINITY:-$(IFS=,; echo "${_ccl_wrk[*]}")}
export CCL_OFI_DOMAIN_NAMES=${CCL_OFI_DOMAIN_NAMES:-$(IFS=,; echo "${_ccl_nic[*]}")}

# When step timing is on, pin one shared dump folder for the whole job keyed on
# the SLURM job id so every rank on every node writes per-rank files into one
# folder (shared NFS cwd), readable by merge_timings as a single directory.
STEP_TIMING_ENV=""
if [[ "${VLLM_LOG_STEP_TIMINGS:-0}" == "1" ]]; then
    STEP_TIMING_DIR=${VLLM_STEP_TIMING_LOG_DIR:-"${SCRIPT_DIR}/vllm_step_timings_${SLURM_JOB_ID}"}
    STEP_TIMING_ENV="VLLM_STEP_TIMING_LOG_DIR=${STEP_TIMING_DIR}"
fi

# Cross-node distributed flags. For PP=1 (single node) they are omitted so the
# invocation matches a plain TP-only serve.
DIST_SERVE_ARGS="-pp ${PP}"
if (( NNODES_USED > 1 )); then
    DIST_SERVE_ARGS="-pp ${PP} --nnodes ${NNODES_USED} --node-rank ${NODE_RANK} \
--master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT}"
fi

# Per-command env shared by the serve invocations. Per-node affinity vars (set
# above) are expanded now; the result is spliced in as a command prefix.
COMMON_SERVE_ENV="VLLM_XPU_MOE_GATHER_OFFLOAD=${VLLM_XPU_MOE_GATHER_OFFLOAD:-1} \
ZE_ENABLE_PCI_ID_DEVICE_ORDER=${ZE_ENABLE_PCI_ID_DEVICE_ORDER:-1} \
VLLM_LOG_STEP_TIMINGS=${VLLM_LOG_STEP_TIMINGS:-0} \
${STEP_TIMING_ENV} \
VLLM_XPU_ENABLE_XPU_GRAPH=${VLLM_XPU_ENABLE_XPU_GRAPH:-1} \
TRITON_DEFAULT_BACKEND=intel \
${CCL_LAYOUT_ENV} \
${ZE_AFFINITY_ENV}"

# Physical-node tag so interleaved srun stdout from every node is
# distinguishable. The bare NUMA labels (node0/node1) and GPU indices repeat on
# each host, so prefix every monitoring line with "rank<PP-rank>@<hostname>".
HOST_TAG="rank${NODE_RANK}@$(hostname -s)"

log() {
    local file="${BASH_SOURCE[1]##*/}"
    local line="${BASH_LINENO[0]}"
    local func="${FUNCNAME[1]:-main}"
    echo "[${file}:${line} ${func}() ${HOST_TAG}] $*" >&2
}

# ---- memory / GPU monitoring -----------------------------------------------
# Per-node host memory, human-readable. Each line is tagged with the physical
# node (HOST_TAG) so multi-node dumps stay attributable under interleaved srun.
print_per_node_mem() {
    for node in /sys/devices/system/node/node[0-9]*; do
        local nid
        nid=$(basename "$node" | tr -d 'node')
        awk -v n="$nid" -v tag="$HOST_TAG" '/MemTotal/{t=$4} /MemFree/{f=$4} /FilePages/{c=$4} /Slab/{s=$4} END{printf "[%s] node%s: total=%.2fGB free=%.2fGB actual_used=%.2fGB page_cache=%.2fGB\n", tag, n, t/1024/1024, f/1024/1024, (t-f-c-s)/1024/1024, (c+s)/1024/1024}' "$node/meminfo"
    done
}

# GPU memory utilization via nvtop (needs sudo); best-effort. Tagged per host.
print_gpu_mem() {
    [[ "${USE_NVTOP:-1}" == "1" ]] || return 0
    sudo nvtop -s 2>/dev/null | grep mem_util | awk -v tag="$HOST_TAG" '{print "[" tag "] GPU " NR-1 ":", $0}' || true
}

# Per-node stats as "nodeN=free:actual_used:page_cache" (kB) for baseline/diff.
snapshot_stats_per_node() {
    for node in /sys/devices/system/node/node[0-9]*; do
        local nid
        nid=$(basename "$node" | tr -d 'node')
        awk -v n="$nid" '/MemTotal/{t=$4} /MemFree/{f=$4} /FilePages/{c=$4} /Slab/{s=$4} END{printf "node%s=%d:%d:%d\n", n, f, t-f-c-s, c+s}' "$node/meminfo"
    done
}

capture_mem_baseline() {
    while IFS='=:' read -r node free_kb actual_kb cache_kb; do
        declare -g "BASELINE_${node^^}_FREE=$free_kb"
        declare -g "BASELINE_${node^^}_ACTUAL=$actual_kb"
        declare -g "BASELINE_${node^^}_CACHE=$cache_kb"
    done < <(snapshot_stats_per_node)
    log "Memory baseline: $(snapshot_stats_per_node | tr '\n' ' ')"
    print_gpu_mem
}

mem_diff_report() {
    while IFS='=:' read -r node free_kb actual_kb cache_kb; do
        local vfree="BASELINE_${node^^}_FREE"
        local vactual="BASELINE_${node^^}_ACTUAL"
        local vcache="BASELINE_${node^^}_CACHE"
        local b_free=${!vfree} b_actual=${!vactual} b_cache=${!vcache}
        [[ -z "$b_free" ]] && continue
        local lost_gb b_free_gb free_gb b_actual_gb actual_gb b_cache_gb cache_gb
        lost_gb=$(echo "scale=2; ($b_free - $free_kb) / 1048576" | bc)
        b_free_gb=$(echo "scale=2; $b_free / 1048576" | bc)
        free_gb=$(echo "scale=2; $free_kb / 1048576" | bc)
        b_actual_gb=$(echo "scale=2; $b_actual / 1048576" | bc)
        actual_gb=$(echo "scale=2; $actual_kb / 1048576" | bc)
        b_cache_gb=$(echo "scale=2; $b_cache / 1048576" | bc)
        cache_gb=$(echo "scale=2; $cache_kb / 1048576" | bc)
        log "${node}: free: ${b_free_gb}GB -> ${free_gb}GB (lost ${lost_gb}GB)  |  actual_used: ${b_actual_gb}GB -> ${actual_gb}GB  |  page_cache: ${b_cache_gb}GB -> ${cache_gb}GB"
    done < <(snapshot_stats_per_node)
}

# Continual host/GPU memory watcher (background).
MEM_WATCH_PID=""
mem_watch_loop() {
    while true; do
        log "---- mem watch (node${NODE_RANK}) ----"
        print_per_node_mem
        print_gpu_mem
        sleep "${MEM_WATCH_INTERVAL:-30}"
    done
}
start_mem_watch() {
    [[ "${MEM_WATCH:-1}" == "1" ]] || return 0
    mem_watch_loop &
    MEM_WATCH_PID=$!
    log "Started mem watcher pid=${MEM_WATCH_PID} interval=${MEM_WATCH_INTERVAL}s"
}
stop_mem_watch() {
    [[ -n "$MEM_WATCH_PID" ]] || return 0
    kill "$MEM_WATCH_PID" 2>/dev/null || true
    MEM_WATCH_PID=""
}

kill_session() {
    local sid=$1
    local signal=${2:-TERM}
    [[ -z "$sid" ]] && return 0
    pkill -"$signal" -s "$sid" 2>/dev/null || true
}

stop_server() {
    log "Stopping server…"
    stop_mem_watch
    for sid in "${PIDS[@]}"; do
        kill_session "$sid" TERM
    done
    sleep 30
    for sid in "${PIDS[@]}"; do
        kill_session "$sid" KILL
    done
    wait -- "${PIDS[@]}" 2>/dev/null || true
    PIDS=()
    log "Cleaning up shared memory..."
    find /dev/shm -maxdepth 1 -user "$USER" -type f -exec rm -f {} + 2>/dev/null || true
    mem_diff_report
}

# End the whole SLURM job so headless workers on other nodes also exit once the
# head node has finished benchmarking (the worker serve blocks until killed).
terminate_job() {
    log "Terminating SLURM job ${SLURM_JOB_ID} to stop all nodes."
    scancel "${SLURM_JOB_ID}" 2>/dev/null || true
}

cleanup() {
    local reason=${1:-interrupt}
    log "Stopping everything… (reason: ${reason})"
    trap '' INT TERM
    stop_server
    (( NNODES_USED > 1 )) && terminate_job
    exit 0
}

wait_for_server() {
    local port=$1
    local pid=$2
    local timeout_seconds=12000
    local start_time
    start_time=$(date +%s)
    log "Waiting for server on port $port..."
    while true; do
        if ! kill -0 "$pid" 2>/dev/null; then
            log "Server PID $pid terminated unexpectedly."
            cleanup unexpected
        fi
        if curl -s "localhost:${port}/health" >/dev/null 2>&1; then
            return 0
        fi
        local now
        now=$(date +%s)
        if (( now - start_time >= timeout_seconds )); then
            log "ERROR: Timeout waiting for server on port $port"
            cleanup timeout
        fi
        sleep 2
    done
}

head_main() {
    trap cleanup INT
    trap cleanup TERM
    capture_mem_baseline
    start_mem_watch

    setsid bash -c "
        sycl-ls --verbose

        ${COMMON_SERVE_ENV} \\
        \$(which vllm) serve ${MODEL} --trust-remote-code \\
        --port 9000 --max-model-len 2000 --max-num-seqs 10 \\
        -tp ${TP} ${DIST_SERVE_ARGS} \\
        --max-num-batched-tokens 2000 \\
        --no-enable-prefix-caching --block-size 64 --num-gpu-blocks-override 10 \\
        --gpu-memory-utilization 0.80 \\
        --cpu-offload-gb ${CPU_OFFLOAD_GB} --cpu-offload-params ${CPU_OFFLOAD_PARAMS} \\
        ${EXTRA_SERVE_ARGS} \\
        ${NUMA_BIND_SERVE_ARGS} \\
        ${PROFILER_SERVE_ARGS}
    " > >(tee server_head.log) 2>&1 &

    server_pid=$!
    PIDS+=("$server_pid")

    wait_for_server 9000 "$server_pid"

    log "=================================================="
    log "Server up (PP=${PP} TP=${TP} across ${NNODES_USED} node(s)). Benchmarking…"
    log "=================================================="

    $(which vllm) bench serve --port 9000 --seed "$(date +%s)" \
        --model "$MODEL" --trust-remote-code \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$MAX_CONCURRENCY" ${PROFILE_BENCH_ARG} \
        2>&1 | tee "benchmark_pp${PP}_tp${TP}.log"

    cleanup success
}

worker_main() {
    trap 'stop_server; exit 0' INT TERM
    capture_mem_baseline
    start_mem_watch

    setsid bash -c "
        sycl-ls --verbose

        ${COMMON_SERVE_ENV} \\
        \$(which vllm) serve ${MODEL} --trust-remote-code --headless \\
        --port 9001 --max-model-len 2000 --max-num-seqs 10 \\
        -tp ${TP} ${DIST_SERVE_ARGS} \\
        --max-num-batched-tokens 2000 \\
        --no-enable-prefix-caching --block-size 64 --num-gpu-blocks-override 10 \\
        --gpu-memory-utilization 0.80 \\
        --cpu-offload-gb ${CPU_OFFLOAD_GB} --cpu-offload-params ${CPU_OFFLOAD_PARAMS} \\
        ${EXTRA_SERVE_ARGS} \\
        ${NUMA_BIND_SERVE_ARGS} \\
        ${PROFILER_SERVE_ARGS}
    " > >(tee server_worker.log) 2>&1 &

    worker_pid=$!
    PIDS+=("$worker_pid")
    log "Headless worker serving (ranks $((TP * NODE_RANK))..$((TP * NODE_RANK + TP - 1)))."
    # Block until the head tears the job down (SIGTERM via scancel).
    wait "$worker_pid"
}

main() {
    cd "$SCRIPT_DIR"
    # A submit shell may carry an old oneCCL/SYCL preload or a per-rank NIC.
    unset LD_PRELOAD FI_VERBS_DEVICE_NAME
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$GPU_ENV"

    if [[ "$NODE_RANK" == "0" ]]; then
        head_main
    else
        worker_main
    fi
}

main

#!/bin/bash
#SBATCH --job-name=vllm_tp
#SBATCH --output=slurm-tp-%j.out
#SBATCH --time=02:59:00

# Multi-node pure-TP (PP=1, TP = GPN * NNODES) online serving + benchmark for
# Kimi-K3 on XPU. Launch with bash; the script submits itself:
#   bash tp_multinode_serve.sh                        # TP=16: 2 nodes x 8 GPUs
#   GPN=1 bash tp_multinode_serve.sh                  # TP=2:  2 nodes x GPU 0
#   GPN=1 GPU_IDS=4 NUM_LAYERS=2 bash tp_multinode_serve.sh
#   GPN=4 NNODES=2 GPU_IDS=0,1,2,3 bash tp_multinode_serve.sh    # TP=8
#   GPN=1 GPU_IDS=0:4 NUM_LAYERS=6 bash tp_multinode_serve.sh  # node0 GPU0, node1 GPU4
# GPU_IDS (default 0..GPN-1) picks the GPUs used on every node, in rank order;
# ':'-separated lists give node k its own list (k-th entry).
# NUMA_WATCH=<sec> (default 60, 0 = off) logs numastat per-node memory of each
# worker process, to check pinned host memory lands on the GPU's NUMA node, and
# per mlx5 NIC the node's ranks use, TX/RX MB in the last interval and since a
# baseline taken before server start.
# HANG_DUMP=<sec> (default 0 = off): that many seconds after the benchmark
# starts, and again 60 s later, node 0 writes gdb backtraces of all threads of
# its VLLM::EngineCore / VLLM::Worker processes to gdb_<job>_<pid>_<n>.txt.
# DEBUGPY=<port> (default 0 = off): node 0 runs vllm serve under debugpy
# listening on 0.0.0.0:<port> without waiting; attach any time, child
# processes (EngineCore, workers) show up in the same session. Also raises
# VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS so a hang stays alive for inspection.
# TRACE=1 (default 0): SYCL_UR_TRACE=2 + CCL_LOG_LEVEL=info, line-buffered, so
# the last UR/oneCCL calls before a hang land in the server log.
# Node 0 runs `vllm serve` + `vllm bench serve`; other nodes run --headless.
#
# oneCCL stack/transport come from the conda env's activate.d (ofi,
# verbs;ofi_rxm, GPU RDMA). Per-rank layout set here:
#   - every worker sees all GPU_IDS of its node (GPU RDMA init needs the
#     visible GPU count to match the ranks per node);
#   - CCL_PROCESS_LAUNCHER=torchrun + LOCAL_WORLD_SIZE=GPN so oneCCL takes its
#     node-local coords from the LOCAL_RANK xpu_worker sets (CCL_LAUNCHER=none:
#     oneCCL gets them from the ATL instead);
#   - CCL_OFI_DOMAIN_NAMES gives the rank on GPU g NIC mlx5_<g/2>.

set -x

GPN=${GPN:-8}
NNODES=${NNODES:-2}
TP=$((GPN * NNODES))
GPU_IDS=${GPU_IDS:-$(seq -s, 0 $((GPN - 1)))}
PIDS=()
MODEL=${MODEL:-"moonshotai/Kimi-K3"}
INPUT_LEN=${INPUT_LEN:-4}
OUTPUT_LEN=${OUTPUT_LEN:-21}
NUM_PROMPTS=${NUM_PROMPTS:-3}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-1}
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-2000}
CPU_OFFLOAD_PARAMS=${CPU_OFFLOAD_PARAMS:-experts}
DUMMY_WEIGHTS=${DUMMY_WEIGHTS:-1}
NUM_LAYERS=${NUM_LAYERS:-0}
NUMA_WATCH=${NUMA_WATCH:-60}
HANG_DUMP=${HANG_DUMP:-0}
DEBUGPY=${DEBUGPY:-0}
TRACE=${TRACE:-0}
CCL_LAUNCHER=${CCL_LAUNCHER:-torchrun}

GPU_ENV=${GPU_ENV:-"vllm_0.28.1rc0+kimi_xpu"}
CONDA_BASE=${CONDA_BASE:-"/data/nfs_home/sundares/miniforge3"}
SCRIPT_DIR=${SCRIPT_DIR:-"/data/nfs_home/sundares/vllm/vllm/examples/others/nixl_connector"}
SELF="${SCRIPT_DIR}/tp_multinode_serve.sh"
PARTITION=${PARTITION:-bmtxb70}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    export GPN NNODES GPU_IDS MODEL INPUT_LEN OUTPUT_LEN NUM_PROMPTS \
        MAX_CONCURRENCY CPU_OFFLOAD_GB CPU_OFFLOAD_PARAMS DUMMY_WEIGHTS \
        NUM_LAYERS GPU_ENV CONDA_BASE SCRIPT_DIR MASTER_PORT NUMA_WATCH \
        HANG_DUMP DEBUGPY TRACE CCL_LAUNCHER
    exec \sbatch --nodes="${NNODES}" --ntasks-per-node=1 \
        --partition="${PARTITION}" --job-name="vllm_tp${TP}" \
        --output="slurm-tp${TP}-n${NNODES}-%j.out" --export=ALL "${SELF}"
fi

if [[ -z "${TP16_UNDER_SRUN:-}" ]]; then
    mapfile -t _hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    MASTER_ADDR=$(getent hosts "${_hosts[0]}" | awk '{print $1; exit}')
    export MASTER_ADDR=${MASTER_ADDR:-${_hosts[0]}}
    export MASTER_PORT=${MASTER_PORT:-29500}
    export TP16_UNDER_SRUN=1
    echo "[launcher] nodes=${_hosts[*]} master_addr=${MASTER_ADDR}:${MASTER_PORT}"
    \srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
        --kill-on-bad-exit=1 --export=ALL bash "$SELF"
    exit $?
fi

# ---- per-node body ----------------------------------------------------------
NODE_RANK=${SLURM_PROCID:-0}
HOST_TAG="rank${NODE_RANK}@$(hostname -s)"
log() { echo "[${HOST_TAG}] $*" >&2; }

# Local rank r -> GPU_IDS[r], indexed in PCI order
# (ZE_ENABLE_PCI_ID_DEVICE_ORDER=1).
mapfile -t _gpu_numa < <(
    for d in /sys/bus/pci/devices/*; do
        [[ "$(cat "$d/vendor")" == 0x8086 && "$(cat "$d/class")" == 0x0300* ]] \
            || continue
        echo "$(basename "$d") $(cat "$d/numa_node")"
    done | sort | awk '{print ($2 < 0 ? 0 : $2)}'
)
IFS=: read -r -a _node_gpu_ids <<<"$GPU_IDS"
if (( ${#_node_gpu_ids[@]} > 1 )); then
    if (( ${#_node_gpu_ids[@]} != NNODES )); then
        log "GPU_IDS=${GPU_IDS} has ${#_node_gpu_ids[@]} node lists, expected NNODES=${NNODES}"
        exit 1
    fi
    GPU_IDS=${_node_gpu_ids[NODE_RANK]}
fi
IFS=, read -r -a gpu_ids <<<"$GPU_IDS"
if (( ${#gpu_ids[@]} != GPN )); then
    log "GPU_IDS=${GPU_IDS} has ${#gpu_ids[@]} entries, expected GPN=${GPN}"
    exit 1
fi
mask=(); numa=(); wrk=(); nic=()
for g in "${gpu_ids[@]}"; do
    if (( g >= ${#_gpu_numa[@]} )); then
        log "GPU ${g} not present (found ${#_gpu_numa[@]} Intel GPUs)"
        exit 1
    fi
    mask+=("$g")
    numa+=("${_gpu_numa[g]}")
    wrk+=("$(( (g < 4 ? 2 + 4 * g : 62 + 4 * (g - 4)) + 1 ))")
    nic+=("mlx5_$((g / 2))")
done
log "GPU_IDS=${GPU_IDS} numa_bind_nodes=${numa[*]} nics=${nic[*]}"
mapfile -t nic_uniq < <(printf '%s\n' "${nic[@]}" | sort -u)

SERVE_ENV="ZE_AFFINITY_MASK=$(IFS=,; echo "${mask[*]}") \
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 \
CCL_PROCESS_LAUNCHER=${CCL_LAUNCHER} LOCAL_WORLD_SIZE=${GPN} \
CCL_WORKER_AFFINITY=$(IFS=,; echo "${wrk[*]}") \
CCL_OFI_DOMAIN_NAMES=$(IFS=,; echo "${nic[*]}") \
VLLM_XPU_MOE_GATHER_OFFLOAD=${VLLM_XPU_MOE_GATHER_OFFLOAD:-1} \
VLLM_XPU_ENABLE_XPU_GRAPH=${VLLM_XPU_ENABLE_XPU_GRAPH:-1} \
VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-DEBUG} \
PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:0 \
TRITON_DEFAULT_BACKEND=intel"
[[ "$TRACE" == "1" ]] && SERVE_ENV+=" SYCL_UR_TRACE=2 CCL_LOG_LEVEL=info \
stdbuf -oL -eL"

SERVE_ARGS="--trust-remote-code --max-model-len 2000 --max-num-seqs 10 \
-tp ${TP} -pp 1 --nnodes ${NNODES} --node-rank ${NODE_RANK} \
--master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} \
--max-num-batched-tokens 2000 --no-enable-prefix-caching --block-size 64 \
--num-gpu-blocks-override 10 --gpu-memory-utilization 0.80 \
--cpu-offload-gb ${CPU_OFFLOAD_GB} --cpu-offload-params ${CPU_OFFLOAD_PARAMS} \
--numa-bind --numa-bind-nodes ${numa[*]}"
[[ "$DUMMY_WEIGHTS" == "1" ]] && SERVE_ARGS+=" --load-format dummy"
[[ "$NUM_LAYERS" != "0" ]] && SERVE_ARGS+=" --hf-overrides \
'{\"text_config\":{\"num_hidden_layers\":${NUM_LAYERS}}}'"

# Every NUMA_WATCH seconds: per-NUMA-node memory (MB, numastat Total row) of
# each vLLM worker process on this node, and per NIC in nic_uniq the TX/RX MB
# in the last interval and since the pre-start baseline (port_xmit_data and
# port_rcv_data count 4-byte words).
mlx5_bytes() {
    local c=/sys/class/infiniband/$1/ports/1/counters
    [[ -r $c/port_xmit_data && -r $c/port_rcv_data ]] || return 1
    echo "$(( $(<"$c/port_xmit_data") * 4 )) $(( $(<"$c/port_rcv_data") * 4 ))"
}
declare -A base_tx=() base_rx=()
mlx5_baseline() {
    local n tx rx
    for n in "${nic_uniq[@]}"; do
        if read -r tx rx < <(mlx5_bytes "$n"); then
            base_tx[$n]=$tx; base_rx[$n]=$rx
            log "mlx5 ${n} baseline: tx_bytes=${tx} rx_bytes=${rx}"
        else
            log "mlx5 ${n}: counters not readable, skipping"
        fi
    done
}
numa_watch() {
    set +x
    local -A prev_tx=() prev_rx=()
    local n tx rx
    for n in "${!base_tx[@]}"; do
        prev_tx[$n]=${base_tx[$n]}; prev_rx[$n]=${base_rx[$n]}
    done
    while sleep "$NUMA_WATCH"; do
        for pid in $(pgrep -u "$USER" -f 'VLLM::Worker'); do
            log "numastat pid=${pid} $(tr -d '\0' </proc/"$pid"/comm 2>/dev/null)" \
                "$(numastat -p "$pid" 2>/dev/null | awk '/^Total/{$1=""; print}')"
        done
        for n in "${!base_tx[@]}"; do
            read -r tx rx < <(mlx5_bytes "$n") || continue
            log "mlx5 ${n}: $(awk -v w="$NUMA_WATCH" \
                -v dt=$((tx - prev_tx[$n])) -v dr=$((rx - prev_rx[$n])) \
                -v bt=$((tx - base_tx[$n])) -v br=$((rx - base_rx[$n])) \
                'BEGIN{m=1048576; printf "last %ss tx=+%.2fMB rx=+%.2fMB | " \
                "since baseline tx=+%.2fMB rx=+%.2fMB", w, dt/m, dr/m, bt/m, br/m}')"
            prev_tx[$n]=$tx; prev_rx[$n]=$rx
        done
    done
}
WATCH_PID=""

hang_dump() {
    set +x
    local n pid out
    log "hang_dump: ptrace_scope=$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null)"
    sleep "$HANG_DUMP"
    for n in 1 2; do
        for pid in $(pgrep -u "$USER" -f 'VLLM::(EngineCore|Worker)'); do
            out="gdb_${SLURM_JOB_ID}_${pid}_${n}.txt"
            log "hang_dump ${n}: pid=${pid} $(tr -d '\0' </proc/"$pid"/comm) -> ${out}"
            timeout 300 gdb -p "$pid" -batch -nx -ex 'set pagination off' \
                -ex 'info threads' -ex 'thread apply all bt' >"$out" 2>&1
        done
        sleep 60
    done
}
DUMP_PID=""

stop_server() {
    [[ -n "$WATCH_PID" ]] && kill "$WATCH_PID" 2>/dev/null
    [[ -n "$DUMP_PID" ]] && kill "$DUMP_PID" 2>/dev/null
    for sid in "${PIDS[@]}"; do pkill -TERM -s "$sid" 2>/dev/null; done
    sleep 30
    for sid in "${PIDS[@]}"; do pkill -KILL -s "$sid" 2>/dev/null; done
    PIDS=()
    find /dev/shm -maxdepth 1 -user "$USER" -type f -delete 2>/dev/null
}

cleanup() {
    log "stopping (${1:-interrupt})"
    trap '' INT TERM
    stop_server
    scancel "${SLURM_JOB_ID}" 2>/dev/null
    exit 0
}

head_main() {
    trap cleanup INT TERM
    local launcher="\$(which vllm)"
    if (( DEBUGPY > 0 )); then
        launcher="env VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=86400 \$(which python) \
-m debugpy --listen 0.0.0.0:${DEBUGPY} \$(which vllm)"
        log "debugpy: attach to $(hostname -s):${DEBUGPY}"
    fi
    setsid bash -c "${SERVE_ENV} ${launcher} serve ${MODEL} --port 9000 \
${SERVE_ARGS}" > >(tee "server_tp${TP}_n${NNODES}_head_${SLURM_JOB_ID}.log") 2>&1 &
    local pid=$!
    PIDS+=("$pid")
    log "waiting for server on :9000"
    until curl -s localhost:9000/health >/dev/null 2>&1; do
        kill -0 "$pid" 2>/dev/null || cleanup "server exited"
        sleep 2
    done
    log "server up (TP=${TP} over ${NNODES} nodes), benchmarking"
    if (( HANG_DUMP > 0 )); then
        hang_dump &
        DUMP_PID=$!
    fi
    vllm bench serve --port 9000 --seed "$(date +%s)" \
        --model "$MODEL" --trust-remote-code \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$MAX_CONCURRENCY" \
        2>&1 | tee "benchmark_tp${TP}_n${NNODES}_${SLURM_JOB_ID}.log"
    cleanup success
}

worker_main() {
    trap 'stop_server; exit 0' INT TERM
    setsid bash -c "${SERVE_ENV} \$(which vllm) serve ${MODEL} --headless \
--port 9001 ${SERVE_ARGS}" \
        > >(tee "server_tp${TP}_n${NNODES}_worker${NODE_RANK}_${SLURM_JOB_ID}.log") 2>&1 &
    PIDS+=("$!")
    wait "$!"
}

cd "$SCRIPT_DIR"
unset LD_PRELOAD FI_VERBS_DEVICE_NAME
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$GPU_ENV"
hostname
numactl -H | grep -E 'node [0-9]+ (size|free)'
mlx5_baseline
if (( NUMA_WATCH > 0 )); then
    numa_watch &
    WATCH_PID=$!
fi
if [[ "$NODE_RANK" == "0" ]]; then
    head_main
else
    worker_main
fi

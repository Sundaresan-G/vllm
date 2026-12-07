#!/bin/bash
#SBATCH --job-name=vllm_tp
#SBATCH --output=slurm-tp-%j.out
#SBATCH --time=02:59:00

# Multi-node TP x PP (TP = GPN * NNODES / PP) online serving + benchmark for
# Kimi-K3 on XPU. Launch with bash; the script submits itself:
#   bash tp_multinode_serve.sh                        # TP=16: 2 nodes x 8 GPUs
#   PP=2 bash tp_multinode_serve.sh                   # TP=8 x PP=2 over 2 nodes
#   GPN=1 bash tp_multinode_serve.sh                  # TP=2:  2 nodes x GPU 0
#   GPN=1 GPU_IDS=4 NUM_LAYERS=2 bash tp_multinode_serve.sh
#   GPN=4 NNODES=2 GPU_IDS=0,1,2,3 bash tp_multinode_serve.sh    # TP=8
#   GPN=1 GPU_IDS=0:4 NUM_LAYERS=6 bash tp_multinode_serve.sh  # node0 GPU0, node1 GPU4
#   NNODES=1 GPN=2 NUM_LAYERS=6 PARTITION=kini bash tp_multinode_serve.sh  # TP=2 on kini01
#   NNODES=1 GPN=2 NUM_LAYERS=6 NODELIST=pcl-kini04 bash tp_multinode_serve.sh  # TP=2 on kini04
# GPU_IDS (default 0..GPN-1) picks the GPUs used on every node, in rank order;
# ':'-separated lists give node k its own list (k-th entry).
# Run outputs (slurm/server/benchmark logs, profiles, gdb dumps, step timings)
# go to RUN_DIR (default ../runs next to SCRIPT_DIR).
# MAX_CONCURRENCY defaults to PP so every pipeline stage has a request in flight.
# VLLM_LOG_STEP_TIMINGS=1: every rank writes per-rank step timings to
# RUN_DIR/vllm_step_timings_<job> (override with VLLM_STEP_TIMING_LOG_DIR);
# feed that folder to tools/merge_timings.py.
# NUMA_WATCH=<sec> (default 60, 0 = off) logs per NUMA node the memory consumed
# since start / free at start / free now, per mlx5 NIC the node's ranks use,
# TX/RX MB in the last interval and since a baseline taken before server
# start, and (USE_NVTOP=1, default) per-GPU memory from `sudo -n nvtop -s`.
# HANG_DUMP=<sec> (default 0 = off): that many seconds after the benchmark
# starts, and again 60 s later, node 0 writes gdb backtraces of all threads of
# its VLLM::EngineCore / VLLM::Worker processes to gdb_<job>_<pid>_<n>.txt.
# DEBUGPY=<port> (default 0 = off): node 0 runs vllm serve under debugpy
# listening on 0.0.0.0:<port> without waiting; attach any time, child
# processes (EngineCore, workers) show up in the same session. Also raises
# VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS so a hang stays alive for inspection.
# TRACE=1 (default 0): SYCL_UR_TRACE=2 + CCL_LOG_LEVEL=info, line-buffered, so
# the last UR/oneCCL calls before a hang land in the server log.
# PROFILE=1 (default 0): torch profiler over the whole benchmark (bench
# --profile); traces in RUN_DIR/profiles/<job>/, plus copies of the slurm,
# server and benchmark logs at exit.
# MAX_MODEL_LEN (default 2000) also sets --max-num-batched-tokens.
# NUM_GPU_BLOCKS (default 10; empty = let vLLM size the KV cache from
# --gpu-memory-utilization) -> --num-gpu-blocks-override.
# GPU_MEM_UTIL (default 0.80) -> --gpu-memory-utilization.
# VERIFY=1 (default 0): before the benchmark, node 0 sends a few fixed chat
# prompts (temperature 0, VERIFY_MAX_TOKENS, default 512) and writes prompt +
# response to verify_<tag>_n<nodes>_<job>.log, as a sanity check with real weights.
# N3_ALLREDUCE=1 (default 0): TP all_reduces of at most 16 KiB use the N3
# kernel (_n3_torch in N3_BUILD_DIR, built by ../n3_allreduce/build_torch.sh).
# PIN_MODE (default cores): CPU placement of the GPU workers and the oneCCL
# worker/proxy thread (CCL_WORKER_AFFINITY). The allowed physical cores of
# each NUMA node (sysfs) are split evenly among the node's GPUs; the last core
# of a GPU's block is its oneCCL core. cores = worker on the rest of its block
# + HT siblings (--numa-bind-cpus), oneCCL thread alone on its core (sibling
# left idle); numa = worker on its whole NUMA node, oneCCL thread on the same
# core; auto = worker on its NUMA node, CCL_WORKER_AFFINITY=auto. Memory is
# bound to the GPU's NUMA node in all modes. Thread affinities are logged at
# server up.
# Node 0 runs `vllm serve` + `vllm bench serve`; other nodes run --headless.
#
# oneCCL stack/transport come from the conda env's activate.d (ofi,
# verbs;ofi_rxm, GPU RDMA). Per-rank layout set here:
#   - every worker sees all GPU_IDS of its node (GPU RDMA init needs the
#     visible GPU count to match the ranks per node);
#   - CCL_PROCESS_LAUNCHER=torchrun + LOCAL_WORLD_SIZE=GPN so oneCCL takes its
#     node-local coords from the LOCAL_RANK xpu_worker sets (CCL_LAUNCHER=none:
#     oneCCL gets them from the ATL instead);
#   - CCL_OFI_DOMAIN_NAMES gives the rank on GPU g NIC mlx5_<g/2>. Nodes
#     without those NICs (pcl-kini01: hfi1 only) get FI_PROVIDER=tcp with
#     GPU RDMA off instead (fine for single-node TP, which stays on GPU IPC).

set -x

GPN=${GPN:-8}
NNODES=${NNODES:-2}
PP=${PP:-1}
TP=$((GPN * NNODES / PP))
TAG="tp${TP}"
(( PP > 1 )) && TAG+="pp${PP}"
GPU_IDS=${GPU_IDS:-$(seq -s, 0 $((GPN - 1)))}
PIDS=()
MODEL=${MODEL:-"moonshotai/Kimi-K3"}
INPUT_LEN=${INPUT_LEN:-4}
OUTPUT_LEN=${OUTPUT_LEN:-21}
NUM_PROMPTS=${NUM_PROMPTS:-3}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-$PP}
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-2000}
CPU_OFFLOAD_PARAMS=${CPU_OFFLOAD_PARAMS:-experts}
DUMMY_WEIGHTS=${DUMMY_WEIGHTS:-1}
NUM_LAYERS=${NUM_LAYERS:-0}
MIN_MOE_INTER=${MIN_MOE_INTER:-192}
SHARD_UP_PROJ=${SHARD_UP_PROJ:-0}
SHARD_DOWN_PROJ=${SHARD_DOWN_PROJ:-0}
N3_ALLREDUCE=${N3_ALLREDUCE:-0}
NUMA_WATCH=${NUMA_WATCH:-60}
USE_NVTOP=${USE_NVTOP:-1}
HANG_DUMP=${HANG_DUMP:-0}
DEBUGPY=${DEBUGPY:-0}
TRACE=${TRACE:-0}
PROFILE=${PROFILE:-0}
CCL_LAUNCHER=${CCL_LAUNCHER:-torchrun}
PIN_MODE=${PIN_MODE:-cores}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2000}
NUM_GPU_BLOCKS=${NUM_GPU_BLOCKS-10}
VERIFY=${VERIFY:-0}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.80}
VERIFY_MAX_TOKENS=${VERIFY_MAX_TOKENS:-512}

GPU_ENV=${GPU_ENV:-"vllm_0.28.1rc0+kimi_xpu_src_2026.2"}
CONDA_BASE=${CONDA_BASE:-"/data/nfs_home/sundares/miniforge3"}
SCRIPT_DIR=${SCRIPT_DIR:-"/data/nfs_home/sundares/vllm/vllm/examples/scale_out/xpu_multinode/serve"}
SELF="${SCRIPT_DIR}/tp_multinode_serve.sh"
RUN_DIR=${RUN_DIR:-"${SCRIPT_DIR%/*}/runs"}
N3_BUILD_DIR=${N3_BUILD_DIR:-"${SCRIPT_DIR%/*}/n3_allreduce/tmp/torch"}
PARTITION=${PARTITION:-bmtxb70}
NODELIST=${NODELIST:-}  # optional sbatch --nodelist, e.g. pcl-kini04

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    export GPN NNODES PP GPU_IDS MODEL INPUT_LEN OUTPUT_LEN NUM_PROMPTS \
        MAX_CONCURRENCY CPU_OFFLOAD_GB CPU_OFFLOAD_PARAMS DUMMY_WEIGHTS \
        NUM_LAYERS MIN_MOE_INTER SHARD_UP_PROJ SHARD_DOWN_PROJ N3_ALLREDUCE \
        N3_BUILD_DIR GPU_ENV CONDA_BASE SCRIPT_DIR RUN_DIR MASTER_PORT \
        NUMA_WATCH USE_NVTOP HANG_DUMP DEBUGPY TRACE PROFILE CCL_LAUNCHER PIN_MODE \
        MAX_MODEL_LEN NUM_GPU_BLOCKS VERIFY VERIFY_MAX_TOKENS GPU_MEM_UTIL
    mkdir -p "$RUN_DIR"
    exec sbatch --nodes="${NNODES}" --ntasks-per-node=1 \
        --partition="${PARTITION}" ${NODELIST:+--nodelist="${NODELIST}"} \
        --job-name="vllm_${TAG}" \
        --output="${RUN_DIR}/slurm-${TAG}-n${NNODES}-%j.out" --export=ALL "${SELF}"
fi

if [[ -z "${TP16_UNDER_SRUN:-}" ]]; then
    mapfile -t _hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    MASTER_ADDR=$(getent hosts "${_hosts[0]}" | awk '{print $1; exit}')
    export MASTER_ADDR=${MASTER_ADDR:-${_hosts[0]}}
    export MASTER_PORT=${MASTER_PORT:-29500}
    export TP16_UNDER_SRUN=1
    echo "[launcher] nodes=${_hosts[*]} master_addr=${MASTER_ADDR}:${MASTER_PORT}"
    srun --nodes="${NNODES}" --ntasks="${NNODES}" --ntasks-per-node=1 \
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

# CPU lists in sysfs/numactl syntax ("0-3,8,10-11").
expand_cpus() {
    local r
    for r in ${1//,/ }; do seq "${r%-*}" "${r#*-}"; done
}
compress_cpus() {
    sort -n | awk 'NR==1 {s = p = $1; next} $1 == p + 1 {p = $1; next}
        {printf "%s%s,", s, (s == p ? "" : "-" p); s = p = $1}
        END {if (NR) printf "%s%s\n", s, (s == p ? "" : "-" p)}'
}
declare -A _allowed=()
for _c in $(expand_cpus "$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status)"); do
    _allowed[$_c]=1
done
siblings() {
    local s
    for s in $(expand_cpus "$(< "/sys/devices/system/cpu/cpu$1/topology/thread_siblings_list")"); do
        [[ -n ${_allowed[$s]:-} ]] && echo "$s"
    done
}
# Allowed physical cores (lowest HT sibling) of NUMA node $1.
node_cores() {
    local c
    for c in $(expand_cpus "$(< "/sys/devices/system/node/node$1/cpulist")"); do
        [[ -n ${_allowed[$c]:-} && $(siblings "$c" | head -1) == "$c" ]] && echo "$c"
    done
}
# GPU $1's share of its NUMA node: blk_cpus = all but the last physical core
# + their HT siblings, blk_ccl = the last physical core.
gpu_block() {
    local n=${_gpu_numa[$1]} h i=0 k=0 per c
    for h in "${!_gpu_numa[@]}"; do
        [[ ${_gpu_numa[h]} == "$n" ]] || continue
        (( h < $1 )) && i=$((i + 1))
        k=$((k + 1))
    done
    local -a pc blk
    mapfile -t pc < <(node_cores "$n")
    per=$(( ${#pc[@]} / k ))
    if (( per < 2 )); then
        log "NUMA node ${n}: ${#pc[@]} allowed cores for ${k} GPUs, need >= 2 each"
        exit 1
    fi
    blk=("${pc[@]:i * per:per}")
    blk_ccl=${blk[per - 1]}
    blk_cpus=$(for c in "${blk[@]:0:per - 1}"; do siblings "$c"; done | compress_cpus)
}
IFS=, read -r -a gpu_ids <<<"$GPU_IDS"
if (( ${#gpu_ids[@]} != GPN )); then
    log "GPU_IDS=${GPU_IDS} has ${#gpu_ids[@]} entries, expected GPN=${GPN}"
    exit 1
fi
mask=(); numa=(); ccl_cpu=(); nic=(); cpus=()
for g in "${gpu_ids[@]}"; do
    if (( g >= ${#_gpu_numa[@]} )); then
        log "GPU ${g} not present (found ${#_gpu_numa[@]} Intel GPUs)"
        exit 1
    fi
    mask+=("$g")
    numa+=("${_gpu_numa[g]}")
    gpu_block "$g"
    ccl_cpu+=("$blk_ccl")
    [[ "$PIN_MODE" == "cores" ]] && cpus+=("$blk_cpus")
    [[ -e /sys/class/infiniband/mlx5_$((g / 2)) ]] && nic+=("mlx5_$((g / 2))")
done
[[ "$PIN_MODE" == "auto" ]] && ccl_cpu=(auto)
nic_uniq=()
if (( ${#nic[@]} == ${#mask[@]} )); then
    NIC_ENV="CCL_OFI_DOMAIN_NAMES=$(IFS=,; echo "${nic[*]}")"
    mapfile -t nic_uniq < <(printf '%s\n' "${nic[@]}" | sort -u)
else
    log "missing mlx5_<g/2> NICs (have: $(find /sys/class/infiniband -mindepth 1 -maxdepth 1 -printf "%f " 2>/dev/null)): FI_PROVIDER=tcp, GPU RDMA off"
    nic=()
    NIC_ENV="FI_PROVIDER=tcp CCL_ATL_HMEM=0 CCL_SYCL_ENABLE_DIRECT_GPU_RDMA=0 \
CCL_SYCL_ENABLE_PIPELINE_GPU_RDMA=0"
fi
log "GPU_IDS=${GPU_IDS} numa_bind_nodes=${numa[*]} nics=${nic[*]} \
PIN_MODE=${PIN_MODE} worker_affinity=${ccl_cpu[*]} cpus=${cpus[*]}"

SERVE_ENV="ZE_AFFINITY_MASK=$(IFS=,; echo "${mask[*]}") \
ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 \
CCL_PROCESS_LAUNCHER=${CCL_LAUNCHER} LOCAL_WORLD_SIZE=${GPN} \
CCL_WORKER_AFFINITY=$(IFS=,; echo "${ccl_cpu[*]}") \
${NIC_ENV} \
VLLM_XPU_MOE_GATHER_OFFLOAD=${VLLM_XPU_MOE_GATHER_OFFLOAD:-1} \
VLLM_XPU_ENABLE_XPU_GRAPH=${VLLM_XPU_ENABLE_XPU_GRAPH:-1} \
VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-DEBUG} \
PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:0 \
TRITON_DEFAULT_BACKEND=intel"
[[ "${VLLM_LOG_STEP_TIMINGS:-0}" == "1" ]] && SERVE_ENV+=" VLLM_LOG_STEP_TIMINGS=1 \
VLLM_STEP_TIMING_LOG_DIR=${VLLM_STEP_TIMING_LOG_DIR:-${RUN_DIR}/vllm_step_timings_${SLURM_JOB_ID}}"
[[ "$N3_ALLREDUCE" == "1" ]] && SERVE_ENV+=" VLLM_XPU_N3_ALLREDUCE=1 \
N3_ALLOW_PIDFD=1 PYTHONPATH=${N3_BUILD_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
[[ "$TRACE" == "1" ]] && SERVE_ENV+=" SYCL_UR_TRACE=2 CCL_LOG_LEVEL=info \
stdbuf -oL -eL"

SERVE_ARGS="--trust-remote-code --max-model-len ${MAX_MODEL_LEN} --max-num-seqs 10 \
-tp ${TP} -pp ${PP} --nnodes ${NNODES} --node-rank ${NODE_RANK} \
--master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} \
--max-num-batched-tokens ${MAX_MODEL_LEN} --no-enable-prefix-caching --block-size 64 \
${NUM_GPU_BLOCKS:+--num-gpu-blocks-override ${NUM_GPU_BLOCKS}} --gpu-memory-utilization ${GPU_MEM_UTIL} \
--numa-bind --numa-bind-nodes ${numa[*]}"
[[ "$CPU_OFFLOAD_GB" != "0" ]] && SERVE_ARGS+=" --cpu-offload-gb ${CPU_OFFLOAD_GB} \
--cpu-offload-params ${CPU_OFFLOAD_PARAMS}"
(( ${#cpus[@]} )) && SERVE_ARGS+=" --numa-bind-cpus ${cpus[*]}"
[[ "$DUMMY_WEIGHTS" == "1" ]] && SERVE_ARGS+=" --load-format dummy"
TEXT_OVR=()
[[ "$NUM_LAYERS" != "0" ]] && TEXT_OVR+=("\"num_hidden_layers\":${NUM_LAYERS}")
[[ "$MIN_MOE_INTER" != "0" ]] && \
    TEXT_OVR+=("\"min_moe_intermediate_per_partition\":${MIN_MOE_INTER}")
[[ "$SHARD_UP_PROJ" == "1" ]] && \
    TEXT_OVR+=("\"shard_latent_moe_up_proj\":true")
[[ "$SHARD_DOWN_PROJ" == "1" ]] && \
    TEXT_OVR+=("\"shard_latent_moe_down_proj\":true")
(( ${#TEXT_OVR[@]} )) && SERVE_ARGS+=" --hf-overrides \
'{\"text_config\":{$(IFS=,; echo "${TEXT_OVR[*]}")}}'"
PROFILE_DIR="${RUN_DIR}/profiles/${SLURM_JOB_ID}"
BENCH_ARGS=()
if [[ "$PROFILE" == "1" ]]; then
    SERVE_ARGS+=" --profiler-config '{\"profiler\":\"torch\",\
\"torch_profiler_dir\":\"${PROFILE_DIR}\",\"torch_profiler_with_stack\":false,\
\"torch_profiler_record_shapes\":true,\"torch_profiler_with_memory\":true,\
\"torch_profiler_with_flops\":true}'"
    BENCH_ARGS+=(--profile)
fi

# Every NUMA_WATCH seconds: per NUMA node, MemFree consumed since the
# pre-start baseline / baseline MemFree / current MemFree (GiB; covers pinned
# host memory that per-process numastat misses), and per NIC in nic_uniq the
# TX/RX MB in the last interval and since the pre-start baseline
# (port_xmit_data and port_rcv_data count 4-byte words).
numa_free_kb() {
    awk '/MemFree:/{print $4}' "/sys/devices/system/node/node$1/meminfo"
}
declare -A base_free=()
numa_baseline() {
    local d n
    for d in /sys/devices/system/node/node[0-9]*; do
        n=${d##*node}
        base_free[$n]=$(numa_free_kb "$n")
        log "numa node${n} baseline: free=$(awk -v k="${base_free[$n]}" \
            'BEGIN{printf "%.2f", k / 1048576}') GiB"
    done
}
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
    local n tx rx free
    for n in "${!base_tx[@]}"; do
        prev_tx[$n]=${base_tx[$n]}; prev_rx[$n]=${base_rx[$n]}
    done
    while sleep "$NUMA_WATCH"; do
        for n in $(printf '%s\n' "${!base_free[@]}" | sort -n); do
            free=$(numa_free_kb "$n")
            log "numa node${n}: $(awk -v b="${base_free[$n]}" -v f="$free" \
                'BEGIN{g=1048576; printf "consumed %.2f GiB / total %.2f GiB / " \
                "remaining %.2f GiB", (b - f) / g, b / g, f / g}')"
        done
        if [[ "$USE_NVTOP" == "1" ]]; then
            sudo -n nvtop -s 2>/dev/null | grep mem_util \
                | awk '{print "GPU " NR - 1 ": " $0}' \
                | while read -r l; do log "$l"; done
        fi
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

# Per VLLM process: thread count per allowed-CPU list, and threads that are
# pinned to one CPU or busy (>5% CPU), with the CPU they last ran on.
affinity_snapshot() {
    set +x
    local pid t
    for pid in $(pgrep -u "$USER" -f 'VLLM::|vllm serve'); do
        log "affinity pid=${pid} $(tr -d '\0' </proc/"$pid"/comm) \
process=$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/"$pid"/status)"
        for t in /proc/"$pid"/task/*; do
            sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' "$t/status"
        done | sort | uniq -c | while read -r n l; do
            log "  ${n} threads allowed=${l}"
        done
        ps -L -o tid=,psr=,pcpu=,comm= -p "$pid" | while read -r t c u name; do
            l=$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/"$pid"/task/"$t"/status)
            [[ "$l" =~ ^[0-9]+$ ]] || awk -v u="$u" 'BEGIN{exit !(u > 5)}' || continue
            log "  tid=${t} ${name} cpu=${c} pcpu=${u} allowed=${l}"
        done
    done
    set -x
}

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
    if [[ "$PROFILE" == "1" ]]; then
        local out
        out=$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/^ *StdOut=//p')
        [[ -f "$out" ]] || \
            out="${RUN_DIR}/slurm-${TAG}-n${NNODES}-${SLURM_JOB_ID}.out"
        mkdir -p "${PROFILE_DIR}"
        cp -f "$out" "server_${TAG}_n${NNODES}_head_${SLURM_JOB_ID}.log" \
            "benchmark_${TAG}_n${NNODES}_${SLURM_JOB_ID}.log" "${PROFILE_DIR}/" \
            2>/dev/null
        log "logs copied to ${PROFILE_DIR}"
    fi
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
${SERVE_ARGS}" > >(tee "server_${TAG}_n${NNODES}_head_${SLURM_JOB_ID}.log") 2>&1 &
    local pid=$!
    PIDS+=("$pid")
    log "waiting for server on :9000"
    until curl -s localhost:9000/health >/dev/null 2>&1; do
        kill -0 "$pid" 2>/dev/null || cleanup "server exited"
        sleep 2
    done
    log "server up (TP=${TP} PP=${PP} over ${NNODES} nodes), benchmarking"
    affinity_snapshot
    if (( HANG_DUMP > 0 )); then
        hang_dump &
        DUMP_PID=$!
    fi
    if [[ "$VERIFY" == "1" ]]; then
        python - "$MODEL" "$VERIFY_MAX_TOKENS" <<'PY' 2>&1 | \
            tee "verify_${TAG}_n${NNODES}_${SLURM_JOB_ID}.log"
import json, sys, urllib.request
model, max_tokens = sys.argv[1], int(sys.argv[2])
prompts = [
    "What is the capital of France? Answer in one sentence.",
    "What is 17 * 23? Show your steps briefly.",
    "Write a Python function is_prime(n) that returns True if n is prime.",
    "Explain in two or three sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    "Translate to German: 'The weather is nice today, let's go for a walk.'",
]
for p in prompts:
    body = {"model": model, "messages": [{"role": "user", "content": p}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(
        "http://localhost:9000/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900))
        c = r["choices"][0]
        print(f"### PROMPT: {p}\n### RESPONSE ({r['usage']['completion_tokens']} tok, "
              f"finish={c['finish_reason']}):\n{c['message']['content']}\n", flush=True)
    except Exception as e:
        print(f"### PROMPT: {p}\n### FAILED: {e!r}\n", flush=True)
PY
    fi
    vllm bench serve --port 9000 --seed "$(date +%s)" \
        --model "$MODEL" --trust-remote-code \
        --dataset-name random --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$MAX_CONCURRENCY" \
        "${BENCH_ARGS[@]}" 2>&1 | tee "benchmark_${TAG}_n${NNODES}_${SLURM_JOB_ID}.log"
    cleanup success
}

worker_main() {
    trap 'stop_server; exit 0' INT TERM
    setsid bash -c "${SERVE_ENV} \$(which vllm) serve ${MODEL} --headless \
--port 9001 ${SERVE_ARGS}" \
        > >(tee "server_${TAG}_n${NNODES}_worker${NODE_RANK}_${SLURM_JOB_ID}.log") 2>&1 &
    PIDS+=("$!")
    wait "$!"
}

cd "$RUN_DIR"
unset LD_PRELOAD FI_VERBS_DEVICE_NAME
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$GPU_ENV"
hostname
numactl -H | grep -E 'node [0-9]+ (size|free)'
mlx5_baseline
if (( NUMA_WATCH > 0 )); then
    numa_baseline
    numa_watch &
    WATCH_PID=$!
fi
if [[ "$NODE_RANK" == "0" ]]; then
    head_main
else
    worker_main
fi

#!/bin/bash
# vLLM (editable, this tree) + vllm-xpu-kernels on the source-built 2026.2 XPU stack
# (torch 2.15.0, internal oneCCL 2022.3 + patches, DLE 2026.2; see build_xpu_src_2026.2.sh),
# new conda env. See examples/scale_out/xpu_multinode/README.md.
#   - torch is the 2.15.0+xpu wheel of the xpu_src_2026.2 build (STAGES=wheel there);
#     a constraints file keeps pip from replacing it
#   - activate.d/xpu-vars.activate.sh from setup/xpu-vars-2026.2.activate.sh
#   - requirements/xpu.txt without its torch/triton/vllm_xpu_kernels pins; triton 3.9.0+xpu
#     (torch 2.15 pin), torchvision 0.29.2+xpu / torchaudio 2.11.1+xpu (newest on the XPU index),
#     torchcodec 0.17.0+cpu
#   - vllm-xpu-kernels from a worktree (~/vllm/vllm-xpu-kernels-2026.2), BMG AOT only;
#     ~/vllm/vllm-xpu-kernels and its build/ are left untouched
#   - VLLM_VERSION gets its own build/__editable__.vllm-* dir in the shared vLLM tree
#
#   screen -dmS vllm262 bash -c 'bash setup/build_vllm_xpu_src_2026.2.sh > build_vllm_xpu_src_2026.2_$(date +%Y%m%d_%H%M%S).log 2>&1'
#   STAGES="kernels verify" bash setup/build_vllm_xpu_src_2026.2.sh
set -eo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_NAME=${ENV_NAME:-vllm_0.28.1rc0+kimi_xpu_src_2026.2}
STAGES=${STAGES:-wheel env deps vllm kernels verify}
JOBS=${JOBS:-96}

OPT=${OPT:-${HOME}/opt}
SRC=${OPT}/src
CONDA_BASE=${HOME}/miniforge3
TORCH_VER=2.15.0+xpu
WHEEL_DIR=${OPT}/wheels
VLLM_SRC=$(git -C "${HERE}" rev-parse --show-toplevel)
VLLM_VERSION=${VLLM_VERSION:-v0.28.1rc0+kimi.xpu.src2026.2}
KERN_REPO=${HOME}/vllm/vllm-xpu-kernels
KERN_REF=${KERN_REF:-d7a13b4}   # PR #480 (KDA / Kimi-Linear), as in the kimi_xpu env
KERN_SRC=${HOME}/vllm/vllm-xpu-kernels-2026.2
BMG_AOT=bmg,bmg-g21-a0,bmg-g31-a0
XPU_INDEX=https://download.pytorch.org/whl/xpu
VLLM_XPU_INDEX=https://wheels.vllm.ai/xpu/

export http_proxy=${http_proxy:-http://proxy-dmz.intel.com:912}
export https_proxy=${https_proxy:-$http_proxy}
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
export no_proxy=${no_proxy:-intel.com,localhost,127.0.0.1,::1}
export TMPDIR=${SRC}/tmp
mkdir -p "${TMPDIR}"

source "${CONDA_BASE}/etc/profile.d/conda.sh"

log() { echo "[$(date '+%F %T')] $*"; }
has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

# ------------------------------------------------------------------- wheel
if has_stage wheel; then
    if ! ls "${WHEEL_DIR}"/torch-"${TORCH_VER}"-cp312-*.whl >/dev/null 2>&1; then
        log "stage wheel: torch ${TORCH_VER} -> ${WHEEL_DIR}"
        STAGES=wheel bash "${HERE}/build_xpu_src_2026.2.sh"
    fi
fi

# --------------------------------------------------------------------- env
if has_stage env; then
    log "stage env: ${ENV_NAME}"
    conda env list | awk '{print $1}' | grep -qxF "${ENV_NAME}" ||
        conda create -y -n "${ENV_NAME}" python=3.12
    A=${CONDA_BASE}/envs/${ENV_NAME}/etc/conda/activate.d
    mkdir -p "${A}"
    rm -f "${A}/xpu-src-vars.sh"
    install -m 755 "${HERE}/xpu-vars-2026.2.activate.sh" "${A}/xpu-vars.activate.sh"
fi

# oneAPI vars scripts are not set -e clean.
set +e; conda activate "${ENV_NAME}"; set -e
log "env: ${CONDA_PREFIX} python=$(python -V 2>&1) icpx=$(command -v icpx) CCL_ROOT=${CCL_ROOT}"

C=${TMPDIR}/vllm-xpu-src-2026.2-constraints.txt
cat > "${C}" <<EOF
torch==${TORCH_VER}
triton==3.9.0+xpu
triton-xpu==3.9.0
torchvision==0.29.2+xpu
torchaudio==2.11.1+xpu
torchcodec==0.17.0+cpu
EOF

# -------------------------------------------------------------------- deps
if has_stage deps; then
    log "stage deps"
    pip install "pip<26"
    pip install "$(ls "${WHEEL_DIR}"/torch-"${TORCH_VER}"-cp312-*.whl)"
    pip install -c "${C}" triton-xpu==3.9.0 --extra-index-url "${XPU_INDEX}"
    pip install -c "${C}" --no-deps triton==3.9.0+xpu --extra-index-url "${VLLM_XPU_INDEX}"
    pip install -c "${C}" torchvision==0.29.2+xpu torchaudio==2.11.1+xpu \
        --extra-index-url "${XPU_INDEX}"
    # PyPI torchcodec is the CUDA build (needs libnvrtc); the XPU index has the CPU one.
    pip install -c "${C}" --no-deps torchcodec==0.17.0+cpu --index-url "${XPU_INDEX}"
    R=${TMPDIR}/vllm-xpu-src-2026.2-requirements.txt
    sed -E -e "s#^-r common.txt#-r ${VLLM_SRC}/requirements/common.txt#" \
        -e '/^(torch|torchaudio|torchvision|triton|vllm_xpu_kernels)([ =<>~!]|$)/d' \
        -e '/^--extra-index-url/d' "${VLLM_SRC}/requirements/xpu.txt" > "${R}"
    pip install -c "${C}" -r "${R}" -v
fi

# -------------------------------------------------------------------- vllm
if has_stage vllm; then
    log "stage vllm ${VLLM_VERSION} ($(git -C "${VLLM_SRC}" rev-parse --short HEAD))"
    cd "${VLLM_SRC}"
    VLLM_VERSION_OVERRIDE=${VLLM_VERSION} VLLM_TARGET_DEVICE=xpu \
        pip install -e . --no-build-isolation --no-deps -v --config-settings editable_mode=strict
    # In-tree .so files go to this env's editable dir (README step), so other envs
    # sharing the tree are not affected.
    # shellcheck disable=SC2012  # newest first
    TARGET_DIR=$(ls -dt build/__editable__.vllm-"${VLLM_VERSION#v}"-* | head -1)
    [[ -n "${TARGET_DIR}" ]] || { echo "Error: No editable build directory found"; exit 1; }
    git ls-files --others --exclude='.vscode' --exclude='example*' --exclude="build*" --exclude=".deps" |
        grep -E "\.so$" |
        while IFS= read -r file; do
            mkdir -p "${TARGET_DIR}/$(dirname "${file}")"
            mv "${file}" "${TARGET_DIR}/${file}"
            echo "Moved: ${file} to ${TARGET_DIR}/${file}"
        done
fi

# ----------------------------------------------------------------- kernels
if has_stage kernels; then
    [[ -d "${KERN_REPO}" ]] ||
        git clone https://github.com/vllm-project/vllm-xpu-kernels.git "${KERN_REPO}"
    git -C "${KERN_REPO}" cat-file -e "${KERN_REF}^{commit}" 2>/dev/null ||
        git -C "${KERN_REPO}" fetch -q origin pull/480/head
    if [[ ! -d "${KERN_SRC}" ]]; then
        git -C "${KERN_REPO}" worktree add --detach "${KERN_SRC}" "${KERN_REF}"
    fi
    cd "${KERN_SRC}"
    log "stage kernels $(git rev-parse --short HEAD) AOT=${BMG_AOT}"
    pip uninstall -y vllm-xpu-kernels || true
    VLLM_XPU_AOT_DEVICES=${BMG_AOT} VLLM_XPU_XE2_AOT_DEVICES=${BMG_AOT} \
    VLLM_XPU_ENABLE_XE3P=OFF MAX_JOBS=${JOBS} \
    VLLM_CHUNK_PREFILL_CONFIG=chunk_prefill_default.conf \
    VLLM_PAGED_DECODE_CONFIG=paged_decode_default.conf \
        pip install --no-build-isolation --no-deps -v .
fi

# ------------------------------------------------------------------ verify
if has_stage verify; then
    log "stage verify"
    cd "${HOME}"
    python - <<'EOF'
import torch, torch.distributed as dist, triton, vllm, vllm_xpu_kernels
import vllm_xpu_kernels._C, vllm_xpu_kernels._moe_C, vllm_xpu_kernels._xpu_C
import vllm_xpu_kernels._vllm_fa2_C
print("torch", torch.__version__, "xpu", torch.xpu.is_available(), "xccl", dist.is_xccl_available())
print("triton", triton.__version__, "vllm", vllm.__version__, vllm.__file__)
maps = {l.split()[-1] for l in open("/proc/self/maps") if "libccl" in l}
print("\n".join(sorted(maps)))
EOF
    pip list 2>/dev/null | grep -E '^(torch|triton|vllm|nixl)'
    pip check || true
fi

log "done: ${STAGES}"

#!/bin/bash
# Source build of an XPU stack, BMG only, with oneAPI DLE 2026.2 (~/opt/intel/oneapi-dle-2026.2),
# into a new conda env:
#   libfabric (afib/rxm fix, ze; reused from the 2026.0 build) -> oneCCL v2 2022.3 (ARCB,
#   internal source with additional patches, CCL_SRC) -> torch v2.15.0 (XCCL, PTI 1.2, bmg AOT;
#   worktree of ~/pytorch)
#
#   screen -dmS xpu262 bash -c 'CCL_SRC=... bash setup/build_xpu_src_2026.2.sh > build_xpu_src_2026.2_$(date +%Y%m%d_%H%M%S).log 2>&1'
#   STAGES="torch verify" bash setup/build_xpu_src_2026.2.sh      # rerun selected stages
#   STAGES=libfabric bash setup/build_xpu_src_2026.2.sh           # rebuild libfabric with icx 2026.2
#   STAGES=wheel bash setup/build_xpu_src_2026.2.sh   # torch wheel -> ~/opt/wheels (other envs)
set -eo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_NAME=${ENV_NAME:-xpu_src_2026.2}
STAGES=${STAGES:-impi env oneccl torch verify}
JOBS=${JOBS:-96}

OPT=${OPT:-${HOME}/opt}
SRC=${OPT}/src
ONEAPI=${OPT}/intel/oneapi-dle-2026.2
# Runtime GPU UMD (kini nodes have none system-wide).
GPU_VARS=${GPU_VARS:-${OPT}/intel-gpu/neo-master-e0c5d3a2b5/intel_gpu_vars.sh}
# DLE ships only the MPI runtime (no mpi.h / mpicc); full Intel MPI from the
# official impi-rt + impi-devel wheels (PyPI).
IMPI_VER=${IMPI_VER:-2021.19.2}
IMPI_ROOT=${OPT}/intel/impi-${IMPI_VER}
LF_PATCH=${HERE}/lf-afib-rxm-fix.patch
LF_SRC=${SRC}/libfabric-main-afibfix-2026.0
LF_PREFIX=${LF_PREFIX:-${OPT}/libfabric-main-afibfix-ze-2026.0}
# oneCCL v2 (2022.3) comes from an internal source tree with additional patches
# (pt2pt over scale-out, proxy fixes). Point CCL_SRC at that prepared tree.
CCL_SRC=${CCL_SRC:-}
CCL_BUILD=${CCL_SRC}/build-2026.2-bmg
CCL_PREFIX=${OPT}/oneccl/2022.3-src-2026.2-bmg
# Native benchmarks/tests, same layout as oneccl-benchmarks/2022.0.0.49306 (BENCH_ROOT).
BENCH_DIR=${OPT}/oneccl-benchmarks/2022.3-src-2026.2-bmg
TORCH_REPO=${HOME}/pytorch
TORCH_REF=v2.15.0
TORCH_SRC=${HOME}/pytorch-2.15
WHEEL_DIR=${OPT}/wheels
ZE_ROOT=/data/swtools/intel-gpu/latest/level-zero

export http_proxy=${http_proxy:-http://proxy-dmz.intel.com:912}
export https_proxy=${https_proxy:-$http_proxy}
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
export no_proxy=${no_proxy:-intel.com,localhost,127.0.0.1,::1}

# / is nearly full; keep compiler/pip temp files on NFS.
export TMPDIR=${SRC}/tmp
mkdir -p "${TMPDIR}"

source "${HOME}/miniforge3/etc/profile.d/conda.sh"

log() { echo "[$(date '+%F %T')] $*"; }
has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

# -------------------------------------------------------------------- impi
if has_stage impi; then
    log "stage impi ${IMPI_VER} -> ${IMPI_ROOT}"
    W=${TMPDIR}/impi-${IMPI_VER}
    rm -rf "${W}" && mkdir -p "${W}"
    python3 -m pip download -q --no-deps --only-binary=:all: --python-version 3.12 \
        --platform manylinux_2_28_x86_64 -d "${W}" \
        "impi-rt==${IMPI_VER}" "impi-devel==${IMPI_VER}"
    for w in "${W}"/*.whl; do unzip -qo "${w}" -d "${W}/x"; done
    mkdir -p "${IMPI_ROOT}/env"
    for d in "${W}"/x/impi_rt-*.data/data "${W}"/x/impi_devel-*.data/data; do
        cp -a "${d}"/. "${IMPI_ROOT}/"
    done
    rm -rf "${IMPI_ROOT}/etc/conda"
    # Wrappers carry an install-dir placeholder (overridable by I_MPI_ROOT).
    grep -lI I_MPI_SUBSTITUTE_INSTALLDIR "${IMPI_ROOT}"/bin/* |
        xargs -r sed -i "s#I_MPI_SUBSTITUTE_INSTALLDIR#${IMPI_ROOT}#g"
    # The DLE vars.sh is location-independent in <root>/env/ (sets I_MPI_ROOT=<root>).
    cp "${ONEAPI}/mpi/2021.19/env/vars.sh" "${IMPI_ROOT}/env/vars.sh"
    rm -rf "${W}"
    ( set +e; . "${IMPI_ROOT}/env/vars.sh"; set -e
      mpirun -V | head -1; mpiicpx -show )
fi

# --------------------------------------------------------------------- env
if has_stage env; then
    log "stage env: ${ENV_NAME}"
    conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}" ||
        conda create -y -n "${ENV_NAME}" python=3.12
    conda activate "${ENV_NAME}"
    mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
    # Individual DLE components only: its bundled libfabric 2.6 / oneCCL 2022.2 /
    # MPI stay out of the paths so the source-built ones are used.
    cat > "${CONDA_PREFIX}/etc/conda/activate.d/xpu-src-vars.sh" <<EOF
# oneAPI DLE 2026.2 components + source-built stack.
_xpu_src_vars() { local f=\$1; shift; . "\$f"; }
_xpu_src_vars ${ONEAPI}/compiler/2026.2/env/vars.sh
_xpu_src_vars ${ONEAPI}/mkl/2026.2/env/vars.sh
export TCM_ROOT=${ONEAPI}/tcm/1.6
_xpu_src_vars ${ONEAPI}/tcm/1.6/env/vars.sh
_xpu_src_vars ${ONEAPI}/umf/1.2/env/vars.sh >/dev/null
_xpu_src_vars ${ONEAPI}/pti/1.2/env/vars.sh
_xpu_src_vars ${GPU_VARS}
unset -f _xpu_src_vars
export CCL_ROOT=${CCL_PREFIX}
export CPATH=${CCL_PREFIX}/include\${CPATH:+:\$CPATH}
export LD_LIBRARY_PATH=${CCL_PREFIX}/lib:${LF_PREFIX}/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export PATH=${LF_PREFIX}/bin:\$PATH
EOF
    conda deactivate
fi

# oneAPI vars scripts are not set -e clean.
set +e; conda activate "${ENV_NAME}"; set -e
has_stage env && pip install -q "cmake>=3.27,<4.5" ninja
log "env: ${CONDA_PREFIX} python=$(python -V 2>&1) icpx=$(command -v icpx)"

# --------------------------------------------------------------- libfabric
# Not a default stage: the 2026.0 build (plain C, icx; needs libsvml from the
# compiler runtime) is reused. Rebuilding overwrites LF_PREFIX unless it is set.
if has_stage libfabric; then
    log "stage libfabric -> ${LF_PREFIX}"
    if [[ ! -d "${LF_SRC}" ]]; then
        git clone -q https://github.com/ofiwg/libfabric.git "${LF_SRC}"
        git -C "${LF_SRC}" checkout -q 790f0fb944f4cbeeb4381c99db6ba827ce5ded27
        git -C "${LF_SRC}" apply "${LF_PATCH}"
    fi
    cd "${LF_SRC}"
    git --no-pager diff --stat
    [[ -x configure ]] || ./autogen.sh
    CC=icx ./configure -q --prefix="${LF_PREFIX}" \
        --enable-verbs=yes --enable-shm=yes --enable-tcp=yes --enable-rxm=yes \
        --enable-rxd=yes --enable-sockets=no --enable-psm3=no --enable-psm2=no \
        --enable-efa=no --enable-usnic=no --enable-opx=no --enable-cxi=no \
        --enable-lpp=no --enable-ucx=no --with-ze="${ZE_ROOT}"
    /usr/bin/make -j"${JOBS}"
    /usr/bin/make install
    "${LF_PREFIX}/bin/fi_info" --version
fi

# ------------------------------------------------------------------ oneCCL
if has_stage oneccl; then
    [[ -n "${CCL_SRC}" && -d "${CCL_SRC}" ]] ||
        { echo "set CCL_SRC to the prepared oneCCL v2 source tree"; exit 1; }
    git -C "${CCL_SRC}" submodule update --init --recursive --jobs 8
    log "stage oneccl ${CCL_SRC} -> ${CCL_PREFIX}"
    # MPI for the libccl examples (benchmark, ccl_bw, ccl_latency) and tests.
    ( set +e; . "${IMPI_ROOT}/env/vars.sh"; set -e
      cmake -S "${CCL_SRC}" -B "${CCL_BUILD}" -G "Unix Makefiles" \
          -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
          -DCMAKE_BUILD_TYPE=release \
          -DCMAKE_INSTALL_PREFIX="${CCL_PREFIX}" \
          -DCCL_ENABLE_ARCB=ON \
          -DONECCL_BUILD_TESTS=ON \
          -DONECCL_LIBCCL_BUILD_FT=ON \
          -DONECCL_LIBCCL_BUILD_REG_TESTS=ON \
          -DONECCL_LIBCCL_BUILD_EXAMPLES=ON
      cmake --build "${CCL_BUILD}" --parallel "${JOBS}"
      cmake --install "${CCL_BUILD}" )
    install -D -m 755 "${CCL_BUILD}/libccl/examples/benchmark/benchmark" \
        "${CCL_PREFIX}/bin/benchmark"
    ls -l "${CCL_PREFIX}/lib"

    log "oneccl benchmarks/tests -> ${BENCH_DIR}"
    EX=${CCL_BUILD}/libccl/examples
    mkdir -p "${BENCH_DIR}"/{benchmark,pt2pt,sycl,cpu,common}
    install -m 755 "${EX}/benchmark/benchmark" "${BENCH_DIR}/benchmark/"
    install -m 755 "${EX}/pt2pt/ccl_bw" "${EX}/pt2pt/ccl_latency" "${BENCH_DIR}/pt2pt/"
    install -m 755 "${EX}/common/version" "${BENCH_DIR}/common/"
    for d in sycl cpu; do
        find "${EX}/${d}" -maxdepth 1 -type f -executable \
            -exec install -m 755 {} "${BENCH_DIR}/${d}/" \;
    done
    # Test binaries keep their build-tree layout:
    #   tests/libccl/{functional,reg_tests,unit}/...  tests/oneccl2/...
    copy_tests() {
        local src=$1 dst=$2
        [[ -d "${src}" ]] || { echo "no tests in ${src}"; return 0; }
        mkdir -p "${dst}"
        ( cd "${src}" && find . -type f -executable -not -path '*/CMakeFiles/*' \
              -not -name '*.so*' -exec cp --parents -p {} "${dst}/" \; )
    }
    copy_tests "${CCL_BUILD}/libccl/tests" "${BENCH_DIR}/tests/libccl"
    copy_tests "${CCL_BUILD}/tests" "${BENCH_DIR}/tests/oneccl2"
    ( cd "${BENCH_DIR}" && find . -type f -executable | awk -F/ '{NF--; print}' OFS=/ |
          sort | uniq -c )
fi

# ------------------------------------------------------------------- torch
torch_build_env() {
    export CCL_ROOT=${CCL_PREFIX}
    # torch_python includes <oneapi/ccl.h> (xccl.h) without torch::xccl's include dirs.
    [[ ":${CPATH:-}:" == *":${CCL_PREFIX}/include:"* ]] ||
        export CPATH=${CCL_PREFIX}/include${CPATH:+:$CPATH}
    export USE_XPU=1 USE_XCCL=1 USE_C10D_XCCL=1 USE_DISTRIBUTED=1
    export TORCH_XPU_ARCH_LIST=bmg
    export USE_CUDA=0 USE_ROCM=0 USE_MPI=0 BUILD_TEST=0
    export MAX_JOBS=${JOBS}
    export PYTORCH_BUILD_VERSION=2.15.0+xpu PYTORCH_BUILD_NUMBER=0
}

if has_stage torch; then
    log "stage torch ${TORCH_REF} (${TORCH_SRC})"
    # Separate worktree: ~/pytorch (and its build/) is left untouched.
    [[ -d "${TORCH_REPO}" ]] || git clone https://github.com/pytorch/pytorch.git "${TORCH_REPO}"
    if [[ ! -d "${TORCH_SRC}" ]]; then
        git -C "${TORCH_REPO}" worktree add --detach "${TORCH_SRC}" "${TORCH_REF}"
    fi
    cd "${TORCH_SRC}"
    [[ -z "$(git status --porcelain --untracked-files=no --ignore-submodules=dirty)" ]] ||
        { echo "${TORCH_SRC} has local changes; aborting"; exit 1; }
    git checkout -q "${TORCH_REF}"
    git submodule sync -q
    git submodule update --init --recursive --jobs 16
    pip install -q -r requirements-build.txt -r requirements.txt

    # torch-xpu-ops is cloned by cmake at configure time; pre-clone it at the
    # pinned commit so it can be checked/patched.
    XO=third_party/torch-xpu-ops
    XO_COMMIT=$(tr -d '\n' < third_party/xpu.txt)
    if [[ ! -d "${XO}/.git" ]]; then
        if [[ -d "${TORCH_REPO}/${XO}/.git" ]]; then
            git clone -q "${TORCH_REPO}/${XO}" "${XO}"
        else
            git clone -q https://github.com/intel/torch-xpu-ops.git "${XO}"
        fi
        git -C "${XO}" remote set-url origin https://github.com/intel/torch-xpu-ops.git
    fi
    git -C "${XO}" checkout -q "${XO_COMMIT}" 2>/dev/null ||
        { git -C "${XO}" fetch -q origin && git -C "${XO}" checkout -q "${XO_COMMIT}"; }
    # Older torch-xpu-ops compiled SYCL host code with -Werror, and GCC 14 emits a
    # false positive -Wfree-nonheap-object (Indexing.cpp). Patch only if present.
    BF=${XO}/cmake/BuildFlags.cmake
    if grep -q 'list(APPEND SYCL_HOST_FLAGS -Werror)' "${BF}" &&
       ! grep -q 'Wno-error=free-nonheap-object' "${BF}"; then
        sed -i '/list(APPEND SYCL_HOST_FLAGS -Werror)/a\      list(APPEND SYCL_HOST_FLAGS -Wno-error=free-nonheap-object)' "${BF}"
    fi
    log "torch-xpu-ops $(git -C "${XO}" rev-parse --short HEAD)"; grep -n 'Werror' "${BF}" || true

    torch_build_env
    python -m pip install --no-build-isolation --no-deps -v .
fi

# ------------------------------------------------------------------- wheel
# Packages the existing build (same config as the torch stage; near no-op
# rebuild) for `pip install --no-deps` into other py3.12 envs.
if has_stage wheel; then
    log "stage wheel -> ${WHEEL_DIR}"
    cd "${TORCH_SRC}"
    torch_build_env
    mkdir -p "${WHEEL_DIR}"
    python -m pip wheel --no-build-isolation --no-deps -w "${WHEEL_DIR}" -v .
    ls -l "${WHEEL_DIR}"
fi

# ------------------------------------------------------------------ verify
if has_stage verify; then
    log "stage verify"
    cd "${HOME}"
    python - <<'EOF'
import torch, torch.distributed as dist
print("torch", torch.__version__, "xpu", torch.xpu.is_available(),
      "arch", torch.xpu.get_arch_list(), "xccl", dist.is_xccl_available())
maps = {l.split()[-1] for l in open("/proc/self/maps")
        if any(s in l for s in ("libccl", "libsycl", "libpti"))}
print("\n".join(sorted(maps)))
EOF
    L=$(python -c 'import torch,os;print(os.path.dirname(torch.__file__))')/lib
    readelf -d "${L}/libtorch_xpu.so" | grep -E "NEEDED.*(ccl|sycl)|RPATH|RUNPATH"
    readelf -d "${L}/libtorch_cpu.so" | grep -E "NEEDED.*pti"
fi

log "done: ${STAGES}"

#!/bin/bash
# Build Level Zero loader + NEO (compute-runtime) master with system gcc/g++ (per NEO BUILD.md).
# IGC/gmmlib reused from /swtools/intel-gpu/${BASE_VER}.
# Usage: STAGES="l0 neo vars" bash setup/build_neo_master.sh
set -eo pipefail

BASE_VER=${BASE_VER:-26.40.40196.8}
BASE=/swtools/intel-gpu/${BASE_VER}
L0_TAG=${L0_TAG:-v1.35.0}
NEO_REF=${NEO_REF:-e0c5d3a2b57078036ed0b873c8467a60374d725e}
SRC=${SRC:-$HOME/opt/src/neo}
NEO_SRC=${SRC}/compute-runtime
L0_SRC=${SRC}/level-zero
JOBS=${JOBS:-64}
STAGES=${STAGES:-"l0 neo vars"}

if [[ ! -d ${NEO_SRC} ]]; then
  git clone https://github.com/intel/compute-runtime.git "${NEO_SRC}"
  git -C "${NEO_SRC}" checkout -q "${NEO_REF}"
fi
NEO_SHA=$(git -C "${NEO_SRC}" rev-parse --short=10 HEAD)
PREFIX=${PREFIX:-$HOME/opt/intel-gpu/neo-master-${NEO_SHA}}

export TMPDIR=$HOME/opt/src/tmp
mkdir -p "${TMPDIR}"
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export LD_LIBRARY_PATH=${BASE}/igc/lib64:${BASE}/gmmlib/lib64:${LD_LIBRARY_PATH}

echo "PREFIX=${PREFIX} NEO=${NEO_SHA} BASE=${BASE} L0=${L0_TAG} STAGES=${STAGES}"
mkdir -p "${PREFIX}"

for stage in ${STAGES}; do
  case ${stage} in
  l0)
    [[ -d ${L0_SRC} ]] || git clone https://github.com/oneapi-src/level-zero.git "${L0_SRC}"
    git -C "${L0_SRC}" fetch --tags -q
    git -C "${L0_SRC}" checkout -q "${L0_TAG}"
    cmake -S "${L0_SRC}" -B "${L0_SRC}/build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${PREFIX}/level-zero" -DCMAKE_INSTALL_LIBDIR=lib64
    cmake --build "${L0_SRC}/build" -j "${JOBS}"
    cmake --install "${L0_SRC}/build"
    ;;
  neo)
    cmake -S "${NEO_SRC}" -B "${NEO_SRC}/build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${PREFIX}/neo" -DCMAKE_INSTALL_LIBDIR=lib64 \
      -DNEO_SKIP_UNIT_TESTS=1 -DDISABLE_LIBVA=1 -DCCACHE_ALLOWED=FALSE -DOCL_ICD_VENDORDIR="${PREFIX}/neo" \
      -DIGC_DIR="${BASE}/igc" -DGMM_DIR="${BASE}/gmmlib" -DLEVEL_ZERO_ROOT="${PREFIX}/level-zero"
    cmake --build "${NEO_SRC}/build" -j "${JOBS}"
    cmake --install "${NEO_SRC}/build"
    # NEO installs only ocloc-<ver>; packages add the plain `ocloc` link that
    # Triton XPU invokes for AOT kernel compiles.
    ocloc_bins=("${PREFIX}"/neo/bin/ocloc-*)
    ln -sfn "$(basename "${ocloc_bins[0]}")" "${PREFIX}/neo/bin/ocloc"
    ;;
  vars)
    # shellcheck disable=SC2016  # literal ${SWNAME}/${NEO} in the sed patterns
    sed -e "s|^SWNAME=.*|SWNAME=${BASE}\nNEO=${PREFIX}|" \
        -e 's|${SWNAME}/neo/|${NEO}/neo/|g' -e 's|${SWNAME}/level-zero/|${NEO}/level-zero/|g' \
        "${BASE}/intel_gpu_vars.sh" > "${PREFIX}/intel_gpu_vars.sh"
    ls "${PREFIX}/neo/lib64/intel-opencl/libigdrcl.so" >/dev/null
    printf '%s\n' "${PREFIX}/neo/lib64/intel-opencl/libigdrcl.so" > "${PREFIX}/neo/intel.icd"
    ;;
  *) echo "unknown stage ${stage}"; exit 1 ;;
  esac
done
echo "DONE: source ${PREFIX}/intel_gpu_vars.sh"

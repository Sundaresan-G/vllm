#!/usr/bin/env bash
# shellcheck disable=SC1090,SC2016
set -eo pipefail

SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OPT=${OPT:-$HOME/opt}
DLE=${DLE:-$OPT/intel/oneapi-dle-2026.2}
LF=${LF:-$OPT/libfabric-main-afibfix-ze-rndv0-2026.0}
CCL=${CCL_PREFIX:-$OPT/oneccl/2022.3-src-2026.2-bmg}
INTEL_GPU_VARS=${INTEL_GPU_VARS:-$OPT/intel-gpu/neo-master-e0c5d3a2b5/intel_gpu_vars.sh}
ENV_PREFIX=${ENV_PREFIX:-$HOME/miniforge3/envs/vllm_0.28.1rc0+kimi_xpu_src_2026.2}
out=${1:-$SRC/tmp/torch}
mkdir -p "$out"
out=$(cd "$out" && pwd)

unset LD_PRELOAD CPATH LIBRARY_PATH FI_PROVIDER_PATH I_MPI_ROOT ONEAPI_DEVICE_SELECTOR
export LD_LIBRARY_PATH=
source "$DLE/compiler/2026.2/env/vars.sh" >/dev/null
export TCM_ROOT="$DLE/tcm/1.6"
source "$DLE/tcm/1.6/env/vars.sh" >/dev/null
source "$DLE/umf/1.2/env/vars.sh" >/dev/null
source "$DLE/pti/1.2/env/vars.sh" >/dev/null
source "$INTEL_GPU_VARS"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$CCL/lib:$LF/lib:$DLE/mkl/2026.2/lib:${LD_LIBRARY_PATH}"

mapfile -t meta < <("$ENV_PREFIX/bin/python" - <<'PY'
import pathlib
import sysconfig
import torch
print(pathlib.Path(torch.__file__).parent)
print(int(torch.compiled_with_cxx11_abi()))
print(sysconfig.get_path("include"))
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
)
[[ ${#meta[@]} == 4 ]] || exit 1
torch_dir=${meta[0]}
export TMPDIR
TMPDIR=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
common=(-std=c++20 -fsycl -O3 -fPIC -shared "-D_GLIBCXX_USE_CXX11_ABI=${meta[1]}")
icpx "${common[@]}" -DN3_ALLREDUCE_SESSION -I"$LF/include" \
    "$SRC/n3_allreduce.cpp" "$SRC/n3_allreduce_test.cpp" \
    -L"$LF/lib" -Wl,-rpath,"$LF/lib" -Wl,-soname,libn3_allreduce.so -lfabric -lze_loader \
    -o "$TMPDIR/libn3_allreduce.so"
icpx "${common[@]}" -I"${meta[2]}" -isystem "$torch_dir/include" \
    -isystem "$torch_dir/include/torch/csrc/api/include" "$SRC/n3_torch.cpp" \
    -L"$TMPDIR" -ln3_allreduce -Wl,-rpath,'$ORIGIN' -L"$torch_dir/lib" -Wl,-rpath,"$torch_dir/lib" \
    -ltorch_python -ltorch -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu -o "$TMPDIR/_n3_torch${meta[3]}"
mv "$TMPDIR/libn3_allreduce.so" "$TMPDIR/_n3_torch${meta[3]}" "$out/"
PYTHONPATH="$out:${PYTHONPATH:-}" "$ENV_PREFIX/bin/python" -c 'import torch; import _n3_torch'
printf 'N3 library and binding: %s\n' "$out"
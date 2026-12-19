#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build Arcaine in the arcaine-dev image (AOT for B70 / bmg-g31). Runs no GPU work.
set -euo pipefail
SRC=${SRC:?set SRC to the Arcaine checkout}
IMG=${IMG:-arcaine-dev:onednn-v3.13.3}
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$SRC":/src -w /src "$IMG" bash -lc '
  source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
  export CMAKE_PREFIX_PATH=/opt/onednn:${CMAKE_PREFIX_PATH:-}
  cmake -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
        -DARCAINE_SYCL_TARGETS=intel_gpu_bmg_g31 -Ddnnl_DIR=/opt/onednn/lib/cmake/dnnl
  cmake --build build -j"$(nproc)" '"${*:-}"'
'

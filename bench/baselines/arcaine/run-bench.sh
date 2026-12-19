#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Arcaine single-stream decode benchmarks on one B70.
# Usage: run-bench.sh agentworld|flint|flint-gen [GPU index, default 1]
# The binaries carry RPATH /src/third_party/onnxruntime/lib:/opt/onednn/lib,
# so the Arcaine checkout (ARCAINE_SRC) is mounted at /src and the arcaine-dev image used.
# ARCAINE_SRC: Arcaine source tree (required); MODELS: model directory mounted at /models (required).
set -euo pipefail
which=${1:?agentworld|flint|flint-gen}; gpu=${2:-1}
D=(docker run --rm --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro --group-add "$(stat -c %g /dev/dri/renderD128)"
   -u "$(id -u):$(id -g)" -e HOME=/tmp -e SYCL_CACHE_PERSISTENT=1 -e SYCL_CACHE_DIR=/tmp/sycl
   -e ONEAPI_DEVICE_SELECTOR=level_zero:$gpu
   -v "${ARCAINE_SRC:?set ARCAINE_SRC to the Arcaine checkout}":/src -v "${MODELS:?set MODELS to the model directory}":/models:ro -w /src)
# Flint flags = docs/flint-grouped-moe/decode.md "Reproduce" set (78 tok/s @ 512 published).
FLINT=(-e ARCAINE_FLINT_GPU_PREFILL=1 -e ARCAINE_FLINT_GPU_DECODE=1
   -e ARCAINE_FLINT_DECODE_VEC=4 -e ARCAINE_FLINT_DECODE_AWQ_VEC=1
   -e ARCAINE_FLINT_DECODE_ROUTER=1 -e ARCAINE_FLINT_DECODE_ATTN_SPLIT=16
   -e ARCAINE_FLINT_FLASH_DECODE=16 -e ARCAINE_FLINT_FLASH_DECODE_SINGLE_EXP=1
   -e ARCAINE_FLINT_DECODE_PARALLEL_SAMPLE=1 -e ARCAINE_FLINT_DECODE_SAMPLE_GROUPS=64
   -e ARCAINE_FLINT_AWQ_XMX=1 -e IGC_allowDecompose2DBlockFuncs=0)
IMG=arcaine-dev:onednn-v3.13.3
case $which in
  agentworld) exec "${D[@]}" "$IMG" ./build/arcaine_mbench \
      --model /models/Frosty40/Qwen-AgentWorld-35B-A3B-NVFP4 -p 512 -n 512 -d 0 -w 1 -r 3 ;;
  flint) exec "${D[@]}" "${FLINT[@]}" -e ARCAINE_FLINT_MBENCH_GPU_CHECKPOINT=1 "$IMG" ./build/arcaine_mbench \
      --model /models/mattbucci/Flint-AWQ -p 512 -n 512 -d 512 -w 1 -r 3 ;;
  flint-gen) exec "${D[@]}" "${FLINT[@]}" "$IMG" ./build/arcaine_mbench flint-generate \
      /models/mattbucci/Flint-AWQ --ctx 4224 --max-new 512 --runs 3 ;;
  *) echo "unknown: $which" >&2; exit 2 ;;
esac

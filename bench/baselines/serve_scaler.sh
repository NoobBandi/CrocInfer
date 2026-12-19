#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start intel/llm-scaler-vllm with a model on both B70s (TP=2) for a decode baseline.
#   serve_scaler.sh <model dir> <served name> [extra vllm serve args...]
# Uses its own compile cache and container name so it never touches the production launcher's state.
set -euo pipefail
MODEL="$1"; NAME="$2"; shift 2
IMAGE="${SCALER_IMAGE:-intel/llm-scaler-vllm:1.5}"
CACHE="${SCALER_CACHE:-$(cd "$(dirname "$0")" && pwd)/cache-scaler}"  # git-ignored
mkdir -p "$CACHE"
exec docker run --rm --init --name bench-scaler \
  --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro --shm-size 16g --network host --ipc host --cap-add SYS_PTRACE \
  -e HF_HUB_OFFLINE=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0,1 \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 -e CCL_SYCL_ALLTOALL_TMP_BUF=1 \
  -v "$CACHE:/root/.cache" -v "$MODEL:/model:ro" \
  --entrypoint vllm "$IMAGE" serve /model --served-model-name "$NAME" --host 127.0.0.1 --port 8199 \
  --tensor-parallel-size 2 --max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 4 \
  --trust-remote-code "$@"

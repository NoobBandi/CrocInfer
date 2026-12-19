#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/run.sh <cmd...>: run a command inside the pinned SYCL build image with this repo at /src.
# CARDS selects the visible GPUs as Level Zero indices (default "1"; "0,1" for both cards).
# B70_DOCKER_ARGS adds docker options, e.g. "-v $HOME/ai/models:/models:ro".
# GPU runs must only happen when the cards are idle: check `curl -s 127.0.0.1:8080/running` and xpu-smi first.
# B70_DOCKER_ARGS adds docker run arguments, e.g. read-only mounts of the checkpoint and oracle dumps:
#   B70_DOCKER_ARGS="-v $MODEL:/model:ro -v $DUMPS:/dumps:ro" scripts/run.sh "B70_MODEL=/model ..."
set -euo pipefail
IMAGE="${B70_IMAGE:-b70-engine-dev:2026.1-26.35-20261205}"  # docker/build-image.sh
REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro \
  -e ONEAPI_DEVICE_SELECTOR="level_zero:${CARDS:-1}" -e SYCL_CACHE_PERSISTENT=0 \
  --ulimit memlock=-1:-1 -u "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/dri/renderD128)" --group-add "$(stat -c %g /dev/dri/card0 2>/dev/null || stat -c %g /dev/dri/card1)" -e HOME=/tmp \
  ${B70_DOCKER_ARGS:-} -v "$REPO":/src -w /src --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; $*"

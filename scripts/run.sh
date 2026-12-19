#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/run.sh <cmd...>: run a command inside the pinned SYCL build image with this repo at /src.
# CROCINFER_IMAGE overrides the image (default crocinfer-dev:2026.1-26.35, built by docker/build-image.sh).
# CARDS selects the visible GPUs as Level Zero indices (default "1"; "0,1" for both cards).
# GPU runs must only happen when the cards are idle (check xpu-smi first).
# CROCINFER_DOCKER_ARGS adds docker run arguments, e.g. read-only mounts of the checkpoint and oracle dumps:
#   CROCINFER_DOCKER_ARGS="-v $MODEL:/model:ro -v $DUMPS:/dumps:ro" scripts/run.sh "CROCINFER_MODEL=/model ..."
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_image
gpu_docker_args 1
# shellcheck disable=SC2086  # CROCINFER_DOCKER_ARGS is split into words on purpose
exec docker run --rm "${GPU_ARGS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp \
  ${CROCINFER_DOCKER_ARGS:-} -v "$REPO":/src -w /src --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; $*"

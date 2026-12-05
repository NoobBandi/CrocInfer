#!/usr/bin/env bash
# scripts/run.sh <cmd...>: run a command inside the pinned SYCL build image with this repo at /src.
# CARDS selects the visible GPUs as Level Zero indices (default "1"; "0,1" for both cards).
# GPU runs must only happen when the cards are idle: check `curl -s 127.0.0.1:8080/running` and xpu-smi first.
set -euo pipefail
IMAGE="${B70_IMAGE:-strata-sycl-dev@sha256:f96ece19a197cbc14dc21bce4e0e2c5ff572fe7c1def78862fd30c2b53476c97}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro \
  -e ONEAPI_DEVICE_SELECTOR="level_zero:${CARDS:-1}" -e SYCL_CACHE_PERSISTENT=0 \
  -u "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/dri/renderD128)" --group-add "$(stat -c %g /dev/dri/card0 2>/dev/null || stat -c %g /dev/dri/card1)" -e HOME=/tmp \
  -v "$REPO":/src -w /src --entrypoint bash "$IMAGE" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; $*"

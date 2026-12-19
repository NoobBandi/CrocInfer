#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs ref/oracle/vision_oracle.py (HF Qwen4ExpVisionModel on the CPU, bf16) inside the
# qwen4-vllm-xpu image. Extra arguments go to the script, e.g. --cases sq32,batch2.
#
#   MODEL=/path/to/Qwen4-35B-A3B-FP8 DUMPS=/scratch/vision ref/oracle/run_vision.sh
set -euo pipefail

MODEL=${MODEL:?set MODEL to the Qwen4-35B-A3B-FP8 checkpoint directory}
DUMPS=${DUMPS:?set DUMPS to a scratch directory (dumps are never committed)}
IMAGE=${IMAGE:-qwen4-vllm-xpu:dflash2-20261204}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DUMPS"

exec docker run --rm --name "b70-vision-oracle-$$" \
  --entrypoint /opt/venv/bin/python \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  --memory "${MEM_LIMIT:-32g}" \
  -v "$MODEL":/model:ro \
  -v "$HERE":/oracle:ro \
  -v "$DUMPS":/dumps \
  "$IMAGE" /oracle/vision_oracle.py --model /model --out /dumps "$@"

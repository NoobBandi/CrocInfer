#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs ref/oracle/run_oracle.py on the CPU inside the qwen4-vllm-xpu:dflash2-20261204 image
# (torch 2.15, transformers 5.23 with qwen4_exp). Extra arguments go to the script.
#
#   MODEL=/path/to/Qwen4-35B-A3B-FP8 ref/oracle/run.sh                 # full run
#   MODEL=... ref/oracle/run.sh --prompts en --gen 4 --dump-steps 1,2  # smoke test
#
# Dumps go to <main checkout>/ref/dumps (also from a git worktree), or $DUMPS.
set -euo pipefail

MODEL=${MODEL:?set MODEL to the Qwen4-35B-A3B-FP8 checkpoint directory}
IMAGE=${IMAGE:-qwen4-vllm-xpu:dflash2-20261204}
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -z ${DUMPS:-} ]]; then
  common=$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)
  DUMPS=$(dirname "$common")/ref/dumps
fi
mkdir -p "$DUMPS"

exec docker run --rm --name "b70-oracle-$$" \
  --entrypoint /opt/venv/bin/python \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  --memory "${MEM_LIMIT:-96g}" \
  -v "$MODEL":/model:ro \
  -v "$HERE":/oracle:ro \
  -v "$DUMPS":/dumps \
  "$IMAGE" /oracle/run_oracle.py --model /model --out /dumps "$@"

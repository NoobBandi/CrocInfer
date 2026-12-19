#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs ref/oracle/run_oracle.py on the CPU inside the reference image
# built from ref/Dockerfile (python:3.14-slim, torch 2.15 CPU, transformers 5.23 with qwen4_exp; see
# ref/requirements.txt). The image is built on first use; IMAGE=... uses another image that has
# the same packages under /opt/venv. Extra arguments go to the script.
#
#   MODEL=/path/to/Qwen4-35B-A3B-FP8 ref/oracle/run.sh                 # full run
#   MODEL=... ref/oracle/run.sh --prompts en --gen 4 --dump-steps 1,2  # smoke test
#
# Dumps go to <main checkout>/ref/dumps (also from a git worktree), or $DUMPS.
set -euo pipefail

MODEL=${MODEL:?set MODEL to the Qwen4-35B-A3B-FP8 checkpoint directory}
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-crocinfer-ref:cpu}
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  [[ $IMAGE == crocinfer-ref:cpu ]] || { echo "image $IMAGE not found" >&2; exit 1; }
  docker build -t "$IMAGE" "$HERE/.."
fi
if [[ -z ${DUMPS:-} ]]; then
  common=$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)
  DUMPS=$(dirname "$common")/ref/dumps
fi
mkdir -p "$DUMPS"

exec docker run --rm --name "crocinfer-oracle-$$" \
  --entrypoint /opt/venv/bin/python \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  --memory "${MEM_LIMIT:-96g}" \
  -v "$MODEL":/model:ro \
  -v "$HERE":/oracle:ro \
  -v "$DUMPS":/dumps \
  "$IMAGE" /oracle/run_oracle.py --model /model --out /dumps "$@"

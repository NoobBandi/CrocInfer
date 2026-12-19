#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs ref/nano/nano_ref.py on the CPU (no GPU device is passed in) inside the
# qwen4-vllm-xpu:dflash2-20261204 image (torch 2.15, mistral_common 1.13). Extra arguments go
# to the script.
#
#   MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview ref/nano/run.sh                  # en, zh, code
#   MODEL=... ref/nano/run.sh --prompts en --gen 4 --dump-steps 1                  # smoke test
#   MODEL=... ref/nano/run.sh --mode check                                         # path agreement
#   SCRIPT=check_modules.py MODEL=... ref/nano/run.sh                              # unit cross-checks
#
# Dumps go to <main checkout>/ref/dumps/nano (also from a git worktree), or $DUMPS.
set -euo pipefail

MODEL=${MODEL:?set MODEL to the NemoChonk-Nano-95B-A7B-Preview checkpoint directory}
IMAGE=${IMAGE:-qwen4-vllm-xpu:dflash2-20261204}
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -z ${DUMPS:-} ]]; then
  common=$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)
  DUMPS=$(dirname "$common")/ref/dumps/nano
fi
mkdir -p "$DUMPS"

exec docker run --rm --name "b70-nano-ref-$$" \
  --entrypoint /opt/venv/bin/python \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  --cpus "${CPUS:-12}" --memory "${MEM_LIMIT:-40g}" \
  -v "$MODEL":/model:ro \
  -v "$HERE":/nano:ro \
  -v "$DUMPS":/dumps \
  "$IMAGE" "/nano/${SCRIPT:-nano_ref.py}" --model /model --out /dumps --threads "${CPUS:-12}" "$@"

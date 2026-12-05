#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run a simulator command with numpy: the host python if it has numpy, else a
# CPU-only container (no GPU devices are passed in). IMAGE must have numpy
# (and pytest for the tests).
#   ./run.sh report.py --traces traces/spec-trace
#   ./run.sh -m pytest -q test_sim.py
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
if python3 -c "import numpy" 2>/dev/null; then exec python3 "$@"; fi
exec docker run --rm --network none -v "$HERE":/sim -w /sim -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint python3 "${IMAGE:-qwen4-vllm-xpu:dev}" "$@"

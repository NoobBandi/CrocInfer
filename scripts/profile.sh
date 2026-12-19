#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/profile.sh [STEPS [M]]: per-kernel device timeline of a real two-card decode under unitrace
# (intel/pti-gpu), summarised per section by scripts/profile_sections.py.
#
#   UNITRACE_DIR  directory holding the unitrace binary and libunitrace_tool.so (required)
#   CROCINFER_PACKS     pack directory (required)
#   PROFILE_OUT   output directory (default: prof/ in this repo, git-ignored)
#
# The graph replays run on the legacy Level Zero adapter (SYCL_UR_USE_LEVEL_ZERO_V2=0): under the
# default v2 adapter unitrace's timestamp query on a graph's counter-based events blocks ~10 s once
# per step. Kernel durations are the same on both adapters (their sum matches the v2 step time to
# ~2.5 %); the legacy adapter adds event-reset commands, which the summary lists apart.
set -euo pipefail
STEPS="${1:-30}"
ROWS="${2:-1}"  # tokens per step (M > 1: the cost of a speculative verify step)
: "${UNITRACE_DIR:?set UNITRACE_DIR to the unitrace build directory}"
: "${CROCINFER_PACKS:?set CROCINFER_PACKS to the pack directory}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${PROFILE_OUT:-$REPO/prof}"
mkdir -p "$OUT"
rm -f "$OUT"/crocinfer-run.*.json
CARDS="${CARDS:-0,1}" CROCINFER_DOCKER_ARGS="-e SYCL_UR_USE_LEVEL_ZERO_V2=0 -v $CROCINFER_PACKS:/packs:ro -v $UNITRACE_DIR:/ut:ro -v $OUT:/out ${CROCINFER_DOCKER_ARGS:-}" \
  "$REPO/scripts/run.sh" "cd /out && /ut/unitrace --chrome-kernel-logging --chrome-no-thread-on-device -o /out/timeline.json /src/build/crocinfer-run --packs /packs --decode-bench $STEPS --decode-m $ROWS"
TL="$(ls -t "$OUT"/crocinfer-run.*.json | head -1)"
echo "timeline: $TL"
python3 "$REPO/scripts/profile_sections.py" "$TL" 20

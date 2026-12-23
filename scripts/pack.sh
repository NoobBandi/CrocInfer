#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/pack.sh: convert a checkpoint into the engine's weight packs (crocinfer-pack) in the build image.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

usage() {
  cat <<'EOF'
Usage: scripts/pack.sh --model CKPT_DIR --out PACK_DIR [options] [crocinfer-pack args...]

Converts a checkpoint once into three pack files (one per card and one host file) in PACK_DIR.
The model type comes from the checkpoint directory. Needs no GPU, about 60 GB of free disk space
and some minutes.

  NemoChonk Nano  -> nano-95b-a7b.{rank0,rank1,host}.b70pack   (28.6 / 28.6 / 1.6 GB)
  Qwen4-35B-A3B   -> qwen4-35b-a3b.{rank0,rank1,host}.b70pack  (19 / 19 / 20.5 GB)

Required:
  --model DIR   the checkpoint directory (safetensors and config), mounted read-only
  --out DIR     where the packs go (created if missing)

Options:
  --bin DIR     build directory or install prefix (cmake --install) holding crocinfer-pack
                (default: the repository's build/)
  -h, --help    show this help

Any other arguments go to crocinfer-pack unchanged. For Qwen4 add --dense-fp8 (FP8 dense projections,
faster decode). "--" may separate them.

Environment:
  CROCINFER_IMAGE        build image (default crocinfer-dev:2026.1-26.35, see docker/build-image.sh)
  CROCINFER_PREBUILT=1   run the binaries inside CROCINFER_IMAGE (a release image) instead of --bin
  CROCINFER_DOCKER_ARGS  extra docker run arguments
EOF
}

model="" out="" bin="$REPO/build" extra=()
need() { [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value (see --help)"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) need "$@"; model="$2"; shift 2 ;;
    --out) need "$@"; out="$2"; shift 2 ;;
    --bin) need "$@"; bin="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; extra+=("$@"); break ;;
    *) extra+=("$1"); shift ;;
  esac
done
[[ -n "$model" && -n "$out" ]] || { usage >&2; exit 2; }

model="$(abspath "$model")"
mkdir -p "$out"
out="$(abspath "$out")"
[[ "${CROCINFER_PREBUILT:-}" == 1 ]] || bin="$(abspath "$bin")"
find_binary "$bin" crocinfer-pack
require_image

avail_kb="$(df -Pk "$out" | awk 'NR == 2 { print $4 }')"
if [[ "$avail_kb" =~ ^[0-9]+$ ]] && (( avail_kb < 60 * 1000 * 1000 )); then
  echo "$(basename "$0"): warning: only $((avail_kb / 1000 / 1000)) GB free in $out; the packs take about 60 GB" >&2
fi

# shellcheck disable=SC2086  # CROCINFER_DOCKER_ARGS is split into words on purpose
exec docker run --rm --init -u "$(id -u):$(id -g)" -e HOME=/tmp ${CROCINFER_DOCKER_ARGS:-} \
  "${BIN_MOUNT[@]}" -v "$model":/model:ro -v "$out":/packs \
  --entrypoint bash "$IMAGE" -c 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec "$@"' crocinfer-pack \
  "$BIN_IN_CONTAINER" --model /model --out /packs "${extra[@]}"

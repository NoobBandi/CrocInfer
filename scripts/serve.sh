#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/serve.sh: start the OpenAI-compatible server (crocinfer-serve) in the build image on both cards.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

usage() {
  cat <<'EOF'
Usage: scripts/serve.sh --model CKPT_DIR --packs PACK_DIR [options] [-- crocinfer-serve args...]

Starts crocinfer-serve inside the build image on two Arc Pro B70 cards (one for Qwen4 packs made with
--world 1). The model type comes from the checkpoint directory (config.json: Qwen4-35B-A3B;
params.json + tekken.json: NemoChonk Nano).

Required:
  --model DIR      the checkpoint directory (tokenizer and config files), mounted read-only
  --packs DIR      the directory with the three .b70pack files made by scripts/pack.sh, read-only

Options:
  --port N         port to listen on (default 8000)
  --host ADDR      address to bind (default 127.0.0.1; the server has no authentication)
  --capacity N     context length in tokens, a multiple of 64 (crocinfer-serve default 8192;
                   at most 262144 for Qwen4; NemoChonk Nano takes up to 1049600, of which two
                   B70s hold about 513024)
  --name NAME      container name (default crocinfer-serve)
  --bin DIR        build directory or install prefix (cmake --install) holding crocinfer-serve
                   (default: the repository's build/)
  --detach         run in the background; returns once GET /health answers
  --timeout SEC    with --detach: how long to wait for /health (default 900)
  -h, --help       show this help

Everything after "--" goes to crocinfer-serve unchanged (e.g. -- --spec 0 --served-model-name foo).

Environment:
  CARDS            Level Zero indices of the cards (default 0,1; one-card packs use the first)
  CROCINFER_IMAGE        build image (default crocinfer-dev:2026.1-26.35, see docker/build-image.sh)
  CROCINFER_PREBUILT=1   run the binaries inside CROCINFER_IMAGE (a release image) instead of --bin
  CROCINFER_DOCKER_ARGS  extra docker run arguments
  CROCINFER_API_KEY      when set, every /v1 request needs it (Authorization: Bearer or x-api-key)

In the foreground, Ctrl-C (or SIGTERM to this script) stops the server. Detached:
  docker logs -f NAME     follow the log
  docker rm -f NAME       stop and remove it
EOF
}

model="" packs="" port=8000 host=127.0.0.1 capacity="" name=crocinfer-serve bin="$REPO/build"
detach=0 timeout=900 extra=()
need() { [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value (see --help)"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) need "$@"; model="$2"; shift 2 ;;
    --packs) need "$@"; packs="$2"; shift 2 ;;
    --port) need "$@"; port="$2"; shift 2 ;;
    --host) need "$@"; host="$2"; shift 2 ;;
    --capacity) need "$@"; capacity="$2"; shift 2 ;;
    --name) need "$@"; name="$2"; shift 2 ;;
    --bin) need "$@"; bin="$2"; shift 2 ;;
    --detach|-d) detach=1; shift ;;
    --timeout) need "$@"; timeout="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; extra=("$@"); break ;;
    *) die "unknown option $1 (see --help; crocinfer-serve options go after --)" ;;
  esac
done
[[ -n "$model" && -n "$packs" ]] || { usage >&2; exit 2; }
[[ "$port" =~ ^[0-9]+$ ]] || die "--port: expected a number, got '$port'"
[[ -z "$capacity" || "$capacity" =~ ^[0-9]+$ ]] || die "--capacity: expected a number, got '$capacity'"
[[ "$timeout" =~ ^[0-9]+$ ]] || die "--timeout: expected seconds, got '$timeout'"

model="$(abspath "$model")"
packs="$(abspath "$packs")"
[[ "${CROCINFER_PREBUILT:-}" == 1 ]] || bin="$(abspath "$bin")"
find_binary "$bin" crocinfer-serve
require_image
gpu_docker_args 0,1
if docker container inspect "$name" >/dev/null 2>&1; then
  die "a container named $name already exists; remove it with: docker rm -f $name (or pick another --name)"
fi
if [[ $detach == 1 ]]; then command -v curl >/dev/null 2>&1 || die "--detach needs curl to poll /health"; fi

serve_args=(--packs /packs --model /model --host "$host" --port "$port")
[[ -n "$capacity" ]] && serve_args+=(--capacity "$capacity")
serve_args+=("${extra[@]}")

# --init: tini as PID 1 forwards SIGINT / SIGTERM to crocinfer-serve, which then shuts down cleanly.
# shellcheck disable=SC2086  # CROCINFER_DOCKER_ARGS is split into words on purpose
run=(docker run --init --name "$name" --network host --stop-timeout 30 "${GPU_ARGS[@]}"
     -u "$(id -u):$(id -g)" -e HOME=/tmp -e CROCINFER_API_KEY ${CROCINFER_DOCKER_ARGS:-}
     "${BIN_MOUNT[@]}" -v "$model":/model:ro -v "$packs":/packs:ro
     --entrypoint bash "$IMAGE" -c 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec "$@"' crocinfer-serve
     "$BIN_IN_CONTAINER" "${serve_args[@]}")

if [[ $detach == 0 ]]; then
  exec "${run[0]}" "${run[1]}" --rm "${run[@]:2}"
fi

"${run[0]}" "${run[1]}" -d "${run[@]:2}" >/dev/null
probe="$host"
[[ "$probe" == 0.0.0.0 || "$probe" == "::" ]] && probe=127.0.0.1
[[ "$probe" == *:* ]] && probe="[$probe]"
url="http://$probe:$port"
echo "started container $name; waiting up to ${timeout}s for $url/health (loading the packs takes a while)" >&2
start=$SECONDS
until curl -fsS -o /dev/null --max-time 2 "$url/health" 2>/dev/null; do
  if [[ "$(docker container inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" != true ]]; then
    echo "$(basename "$0"): $name exited before it was ready. Last log lines:" >&2
    docker logs --tail 30 "$name" >&2 || true
    echo "(remove it with: docker rm $name)" >&2
    exit 1
  fi
  if (( SECONDS - start >= timeout )); then
    die "$url/health did not answer within ${timeout}s; see docker logs $name"
  fi
  sleep 2
done
echo "ready: $url/v1 (docker logs -f $name; stop with docker rm -f $name)" >&2

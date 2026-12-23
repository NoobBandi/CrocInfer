# SPDX-License-Identifier: Apache-2.0
# Shared by scripts/run.sh, scripts/serve.sh and scripts/pack.sh (sourced, not run).

# docker/build-image.sh tags every default build with this stable tag (and a dated one).
CROCINFER_DEFAULT_IMAGE="crocinfer-dev:2026.1-26.35"
IMAGE="${CROCINFER_IMAGE:-$CROCINFER_DEFAULT_IMAGE}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The release image of this version (docker/build-release.sh).
CROCINFER_RELEASE_IMAGE="${CROCINFER_RELEASE_IMAGE:-ghcr.io/noobbandi/crocinfer:$(tr -d '[:space:]' < "$REPO/VERSION")}"

die() {
  echo "$(basename "$0"): $*" >&2
  exit 1
}

# Fails with build instructions instead of docker's pull error when the image is not present.
require_image() {
  command -v docker >/dev/null 2>&1 || die "docker not found; the build and the binaries run inside a Docker image"
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    {
      echo "$(basename "$0"): docker image $IMAGE not found."
      if [[ -z "${CROCINFER_IMAGE:-}" ]]; then
        echo "  Build it once with docker/build-image.sh (tags $CROCINFER_DEFAULT_IMAGE),"
        echo "  or point CROCINFER_IMAGE at another tag of it (docker image ls crocinfer-dev)."
      else
        echo "  CROCINFER_IMAGE=$CROCINFER_IMAGE: build or pull that tag, or unset CROCINFER_IMAGE to use $CROCINFER_DEFAULT_IMAGE"
        echo "  (docker/build-image.sh)."
      fi
    } >&2
    exit 1
  fi
}

# docker run options that give the container the GPUs: the DRI nodes, their groups (render and card
# nodes may have different owners), and an unlimited memlock limit for the host pack.
# CARDS selects the visible cards as Level Zero indices (default given as $1).
gpu_docker_args() {
  local cards="${CARDS:-$1}" gids="" f g
  [[ -d /dev/dri ]] || die "/dev/dri not found: no GPU driver loaded (the Intel xe kernel driver is needed)"
  for f in /dev/dri/renderD* /dev/dri/card*; do
    [[ -e "$f" ]] || continue
    g="$(stat -c %g "$f")"
    [[ " $gids " == *" $g "* ]] || gids="$gids $g"
  done
  [[ -n "$gids" ]] || die "no /dev/dri/renderD* or card* nodes found"
  GPU_ARGS=(--device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro
            -e "ONEAPI_DEVICE_SELECTOR=level_zero:$cards" -e SYCL_CACHE_PERSISTENT=0
            --ulimit memlock=-1:-1)
  for g in $gids; do GPU_ARGS+=(--group-add "$g"); done
}

# Finds binary $2 in DIR $1, either a build directory (DIR/NAME) or an install prefix (DIR/bin/NAME).
# Sets BIN_IN_CONTAINER to its path and BIN_MOUNT to the docker arguments that mount DIR at /engine.
# With CROCINFER_PREBUILT=1 the binaries come from the image itself (the release image,
# ghcr.io/noobbandi/crocinfer:VERSION, which ./crocinfer pulls when there is no local build) and DIR
# is not used.
find_binary() {
  local dir="$1" name="$2"
  if [[ "${CROCINFER_PREBUILT:-}" == 1 ]]; then
    BIN_IN_CONTAINER="/opt/crocinfer/bin/$name" BIN_MOUNT=()
    return
  fi
  [[ -d "$dir" ]] || die "$dir: no such directory (build first, see --help)"
  BIN_MOUNT=(-v "$(cd "$dir" && pwd)":/engine:ro)
  if [[ -x "$dir/bin/$name" ]]; then
    BIN_IN_CONTAINER="/engine/bin/$name"
  elif [[ -x "$dir/$name" ]]; then
    BIN_IN_CONTAINER="/engine/$name"
  else
    die "no $name in $dir or $dir/bin. Build it first:
  scripts/run.sh \"cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx && cmake --build build -j\""
  fi
}

abspath() {
  [[ -d "$1" ]] || die "$1: no such directory"
  (cd "$1" && pwd)
}

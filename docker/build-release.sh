#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the CrocInfer release image (docker/Dockerfile.release) from the committed tree.
#
#   docker/build-release.sh            -> ghcr.io/noobbandi/crocinfer:<VERSION>
#   docker/build-release.sh --push     ... and push it, with :latest
#   IMAGE=foo/crocinfer docker/build-release.sh   (another repository name)
#
# The context is `git archive HEAD`: uncommitted changes are refused, and nothing outside the
# repository's tracked files (local references, dumps, build trees) can end up in the image. The
# build stage needs the development image (docker/build-image.sh) to be present locally.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
image="${IMAGE:-ghcr.io/noobbandi/crocinfer}"
version="$(tr -d '[:space:]' < "$repo/VERSION")"
push=0
[[ "${1:-}" == --push ]] && push=1

cd "$repo"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "build-release: the working tree has uncommitted changes; commit them first" >&2
  exit 1
fi
dev_image="$(sed -n 's/^CROCINFER_DEFAULT_IMAGE="\(.*\)"/\1/p' scripts/common.sh)"
docker image inspect "$dev_image" >/dev/null 2>&1 || {
  echo "build-release: the development image $dev_image is missing; build it with docker/build-image.sh" >&2
  exit 1
}

echo ">> building ${image}:${version} from $(git rev-parse --short HEAD)"
git archive --format=tar HEAD | docker build -f docker/Dockerfile.release \
  --build-arg "DEV_IMAGE=$dev_image" --build-arg "VERSION=$version" \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  -t "${image}:${version}" -t "${image}:latest" -
docker image ls "$image"

if [[ $push == 1 ]]; then
  docker push "${image}:${version}"
  docker push "${image}:latest"
fi

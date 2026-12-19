#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the b70-engine development image.
#
#   docker/build-image.sh            -> b70-engine-dev:2026.1-26.35-<YYYYMMDD>
#   docker/build-image.sh mytag      -> b70-engine-dev:mytag
#   IMAGE=foo/bar docker/build-image.sh  (override the repository name)
#
# Extra arguments after the tag are passed to `docker build` unchanged
# (e.g. --no-cache, --pull).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${IMAGE:-b70-engine-dev}"
tag="${1:-2026.1-26.35-$(date +%Y%m%d)}"
shift || true

echo ">> building ${image}:${tag} from ${here}/Dockerfile"
docker build -t "${image}:${tag}" -f "${here}/Dockerfile" "$@" "${here}"

echo ">> toolchain in ${image}:${tag}"
docker run --rm "${image}:${tag}" bash -c '
  icpx --version | head -1
  echo "ocloc $(ocloc --version)"
  dpkg-query -W -f="\${Package} \${Version}\n" libze1 libze-intel-gpu1 intel-opencl-icd intel-igc-core-2
  cmake --version | head -1
  echo "ninja $(ninja --version)"
'
docker image ls "${image}:${tag}"

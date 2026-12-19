#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the b70-engine development image.
#
#   docker/build-image.sh            -> b70-engine-dev:2026.1-26.35-<YYYYMMDD>
#                                       and b70-engine-dev:2026.1-26.35 (the tag scripts/*.sh use)
#   docker/build-image.sh mytag      -> b70-engine-dev:mytag only
#   IMAGE=foo/bar docker/build-image.sh  (override the repository name)
#
# 2026.1-26.35 is the oneAPI DPC++ release and the GPU runtime (compute-runtime) series the
# Dockerfile pins. Extra arguments after the tag are passed to `docker build` unchanged
# (e.g. --no-cache, --pull).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${IMAGE:-b70-engine-dev}"
stable="2026.1-26.35"
if [[ $# -gt 0 ]]; then
  tag="$1"
  shift
  tags=(-t "${image}:${tag}")
else
  tag="${stable}-$(date +%Y%m%d)"
  tags=(-t "${image}:${tag}" -t "${image}:${stable}")
fi

echo ">> building ${image}:${tag} from ${here}/Dockerfile"
docker build "${tags[@]}" -f "${here}/Dockerfile" "$@" "${here}"

echo ">> toolchain in ${image}:${tag}"
docker run --rm "${image}:${tag}" bash -c '
  icpx --version | head -1
  echo "ocloc $(ocloc --version)"
  dpkg-query -W -f="\${Package} \${Version}\n" libze1 libze-intel-gpu1 intel-opencl-icd intel-igc-core-2
  cmake --version | head -1
  echo "ninja $(ninja --version)"
'
docker image ls "${image}"
if [[ "${image}:${tag}" != "b70-engine-dev:${stable}" && "${tags[*]}" != *"b70-engine-dev:${stable}"* ]]; then
  echo ">> scripts/run.sh, serve.sh and pack.sh default to b70-engine-dev:${stable};"
  echo "   use this image with: export B70_IMAGE=${image}:${tag}"
fi

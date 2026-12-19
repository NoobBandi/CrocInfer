# SPDX-License-Identifier: Apache-2.0
#
# b70-engine build image: Intel oneAPI DPC++ 2026.1 + Intel GPU user-space
# runtime 26.35.39758.10 for Arc Pro B70 (Battlemage G31, Xe2).
#
# Everything here comes from official public sources and is pinned:
#   - base image: Docker Hub intel/oneapi (official Intel image), by tag + digest
#   - GPU runtime: GitHub release .debs of intel/compute-runtime and
#     intel/intel-graphics-compiler, verified against the sha256 sums those
#     releases publish
#   - Level Zero loader: GitHub release .debs of oneapi-src/level-zero, verified
#     against the sha256 digests GitHub records for the release assets
#
# Why not the runtime the base ships: intel/oneapi:2026.1.0-devel-ubuntu26.04
# carries compute-runtime 26.18.38308.4 / IGC 2.34.4 (kobuk-team PPA), Level
# Zero loader 1.28.2, and no ocloc at all, so AOT (-fsycl-targets=spir64_gen)
# cannot work out of the box. Older ocloc (26.22.38646.x) is also known to
# crash compiling Battlemage int8 ESIMD kernels; 26.35.39758.10 works.
#
# Build with docker/build-image.sh.

# Official Intel image, oneAPI 2026.1.0 (DPC++ 2026.1.0.20260617), Ubuntu 26.04.
# Tag pushed 2026-07-06. Digest (manifest list, linux/amd64):
#   sha256:45de6b5bf2083179b420f01bd68781da218d6b72dcba7f1e35aa0c108526f819
ARG BASE_IMAGE=intel/oneapi:2026.1.0-devel-ubuntu26.04@sha256:45de6b5bf2083179b420f01bd68781da218d6b72dcba7f1e35aa0c108526f819
FROM ${BASE_IMAGE}

ARG NEO_VER=26.35.39758.10
ARG IGC_VER=2.41.5
ARG IGC_BUILD=22716
ARG GMM_VER=22.10.0
ARG L0_VER=1.32.0

LABEL org.opencontainers.image.title="b70-engine-dev" \
      org.opencontainers.image.description="Build image for b70-engine: oneAPI DPC++ 2026.1 + Intel GPU runtime 26.35 (Battlemage/Xe2)" \
      org.opencontainers.image.base.name="docker.io/intel/oneapi:2026.1.0-devel-ubuntu26.04" \
      org.opencontainers.image.base.digest="sha256:45de6b5bf2083179b420f01bd68781da218d6b72dcba7f1e35aa0c108526f819"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# 1) Drop the GPU runtime the base ships and the PPA it came from, so a later
#    apt-get can never silently swap our pinned packages back.
RUN rm -f /etc/apt/sources.list.d/kobuk-team-ubuntu-intel-graphics-*.sources \
 && dpkg --purge libze-dev libze-intel-gpu1 intel-opencl-icd libigdfcl2 libigc2 libze1 libigdgmm12 \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ninja-build ocl-icd-libopencl1 \
 && rm -rf /var/lib/apt/lists/*

# 2) Pinned GPU runtime + Level Zero loader from the official GitHub releases.
#    The Level Zero project publishes no Ubuntu 26.04 build of 1.32.0; the
#    u24.04 .deb only needs glibc >= 2.38 and libstdc++ >= 13, both satisfied.
WORKDIR /tmp/gpu-debs
RUN printf '%s\n' \
      "0a6e64a663ae65a0fa02d6912ae3b6b37cf85b90c21cc423fd9fef70aaf4f628  intel-igc-core-2_${IGC_VER}+${IGC_BUILD}_amd64.deb" \
      "779e1b9e88098eb25711e9a8f67c2752665bad22f134aa40ed5649f6e1b87058  intel-igc-opencl-2_${IGC_VER}+${IGC_BUILD}_amd64.deb" \
      "c64bff586edf2bd9b49f3e4c9c2be25e05c43466e4dafa2a2c3948d498c736b7  intel-ocloc_${NEO_VER}-0_amd64.deb" \
      "61712caaddeba3d38e4f79e2a0fb23fea25596ca2d72c3144c6eea2331ec4301  intel-opencl-icd_${NEO_VER}-0_amd64.deb" \
      "c19a641b953d55aebbf1d51bec364a84bf629f985e02fbbe6dc70224c0e88470  libze-intel-gpu1_${NEO_VER}-0_amd64.deb" \
      "6031a63d6e8a12ce61c14efc15f2c8e727061286e3820b8594e6d00615e04d54  libigdgmm12_${GMM_VER}_amd64.deb" \
      "3c846af24f84a89150f6a4c6adcb4ea4ebef74dc119fe44f4e269bfaa72c7ba6  libze1_${L0_VER}+u24.04_amd64.deb" \
      "4b783ed5fb937a55a7a0f3a8bc66af252f362e82476ebc0304da36173c9f2eb8  libze-dev_${L0_VER}+u24.04_amd64.deb" \
      > SHA256SUMS
RUN IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v${IGC_VER} \
 && NEO=https://github.com/intel/compute-runtime/releases/download/${NEO_VER} \
 && L0=https://github.com/oneapi-src/level-zero/releases/download/v${L0_VER} \
 && for url in \
      "${IGC}/intel-igc-core-2_${IGC_VER}%2B${IGC_BUILD}_amd64.deb" \
      "${IGC}/intel-igc-opencl-2_${IGC_VER}%2B${IGC_BUILD}_amd64.deb" \
      "${NEO}/intel-ocloc_${NEO_VER}-0_amd64.deb" \
      "${NEO}/intel-opencl-icd_${NEO_VER}-0_amd64.deb" \
      "${NEO}/libze-intel-gpu1_${NEO_VER}-0_amd64.deb" \
      "${NEO}/libigdgmm12_${GMM_VER}_amd64.deb" \
      "${L0}/libze1_${L0_VER}%2Bu24.04_amd64.deb" \
      "${L0}/libze-dev_${L0_VER}%2Bu24.04_amd64.deb" ; do \
      f="${url##*/}"; f="${f//%2B/+}"; \
      curl -fsSL --retry 3 -o "$f" "$url"; \
    done \
 && sha256sum -c SHA256SUMS \
 && dpkg -i ./*.deb \
 && apt-mark hold intel-igc-core-2 intel-igc-opencl-2 intel-ocloc intel-opencl-icd \
                  libze-intel-gpu1 libigdgmm12 libze1 libze-dev \
 && ldconfig \
 && cd / && rm -rf /tmp/gpu-debs \
 && ocloc --version | grep -q "${NEO_VER}"

WORKDIR /workspace
CMD ["/bin/bash"]

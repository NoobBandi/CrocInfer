# SPDX-License-Identifier: Apache-2.0
# Throwaway build image for Arcaine (github.com/SearchSavior/Arcaine).
# Base: our pinned B70 toolchain image; adds oneDNN built from source with
# SYCL CPU+GPU runtimes (as Arcaine's .devops/Dockerfile does) under /opt/onednn.
FROM b70-engine-dev:2026.1-26.35-20261205
ARG ONEDNN_VERSION=v3.13.3
# Base image ENV already exports the oneAPI paths; sourcing setvars.sh under set -e exits early.
RUN set -eux; \
    git clone --depth 1 --branch "${ONEDNN_VERSION}" https://github.com/uxlfoundation/oneDNN.git /tmp/oneDNN; \
    cmake -S /tmp/oneDNN -B /tmp/oneDNN/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
        -DDNNL_CPU_RUNTIME=SYCL -DDNNL_GPU_RUNTIME=SYCL \
        -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF \
        -DCMAKE_INSTALL_PREFIX=/opt/onednn; \
    cmake --build /tmp/oneDNN/build -j"$(nproc)"; \
    cmake --install /tmp/oneDNN/build; \
    git -C /tmp/oneDNN rev-parse HEAD > /opt/onednn/ONEDNN_COMMIT; \
    rm -rf /tmp/oneDNN
ENV CMAKE_PREFIX_PATH=/opt/onednn \
    ONEDNN_ROOT=/opt/onednn

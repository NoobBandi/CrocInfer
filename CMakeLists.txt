# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
file(STRINGS VERSION CROCINFER_VERSION LIMIT_COUNT 1)
project(crocinfer VERSION ${CROCINFER_VERSION} LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall)
include(GNUInstallDirs)
# Relocatable binaries: crocinfer-serve finds libcrocinfer_vision_attn.so through $ORIGIN, next to itself in the
# build tree and in ../lib of an install prefix (cmake --install build --prefix DIR), so either
# directory works wherever it is mounted. The oneAPI runtime comes from the image's LD_LIBRARY_PATH.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
file(RELATIVE_PATH CROCINFER_BIN_TO_LIB "/${CMAKE_INSTALL_BINDIR}" "/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_INSTALL_RPATH "$ORIGIN/${CROCINFER_BIN_TO_LIB}")
# SYCL targets link crocinfer_sycl: ahead-of-time compile for the GPUs in CROCINFER_AOT_DEVICES (ocloc names,
# comma separated). Default Battlemage G31 (Arc Pro B70), the only one tested; bmg-g21 (Arc Pro B60, Arc
# B580) adds a second binary per kernel and is UNTESTED. Host-only code (loader, packer, tokenizer) is
# built without -fsycl.
set(CROCINFER_AOT_DEVICES "bmg-g31" CACHE STRING "ocloc AOT targets, comma separated (bmg-g31; bmg-g21 untested)")
if(NOT CROCINFER_AOT_DEVICES MATCHES "^[a-z0-9-]+(,[a-z0-9-]+)*$")
  message(FATAL_ERROR "CROCINFER_AOT_DEVICES: expected ocloc device names such as bmg-g31,bmg-g21")
endif()
add_library(crocinfer_sycl INTERFACE)
target_compile_options(crocinfer_sycl INTERFACE -fsycl -fsycl-targets=spir64_gen)
target_link_options(crocinfer_sycl INTERFACE -fsycl -fsycl-targets=spir64_gen "SHELL:-Xs \"-device ${CROCINFER_AOT_DEVICES}\"")
if(CROCINFER_AOT_DEVICES MATCHES "bmg-g21")
  add_compile_definitions(CROCINFER_AOT_BMG_G21=1)
endif()
# gemv_mx8's XMX path calls DPAS from SIMT code (__spirv_SubgroupMatrixMultiplyAccumulateINTEL).
target_link_options(crocinfer_sycl INTERFACE "SHELL:-Xspirv-translator -spirv-ext=+SPV_INTEL_subgroup_matrix_multiply_accumulate")

add_library(crocinfer_kernels STATIC src/kernels/linear.cpp src/kernels/moe_decode.cpp src/kernels/gemv_small.cpp src/kernels/gdn.cpp src/kernels/gdn_chunk.cpp
            src/kernels/gemv_nk.cpp src/kernels/gemv_kn.cpp src/kernels/moe_glue.cpp src/kernels/lm_sample.cpp
            src/kernels/gemm.cpp src/kernels/moe_prefill.cpp src/kernels/vision.cpp src/kernels/pixtral.cpp
            src/kernels/moe_mxfp4.cpp src/kernels/gemv_mx8.cpp src/kernels/nano_glue.cpp src/kernels/gdp.cpp
            src/kernels/gdp_prefill.cpp src/kernels/nano_mqa.cpp src/kernels/nano_mqa_score.cpp
            src/kernels/moe_mxfp4_prefill.cpp)
target_include_directories(crocinfer_kernels PUBLIC include)
target_link_libraries(crocinfer_kernels PUBLIC crocinfer_sycl)

add_executable(test_moe_prefill tests/test_moe_prefill.cpp)
target_include_directories(test_moe_prefill PRIVATE tests)
target_link_libraries(test_moe_prefill crocinfer_kernels)
add_executable(test_gemm tests/test_gemm.cpp)
target_include_directories(test_gemm PRIVATE tests)
target_link_libraries(test_gemm crocinfer_kernels)
add_executable(test_gemv_mx8 tests/test_gemv_mx8.cpp)
target_link_libraries(test_gemv_mx8 crocinfer_kernels)
add_executable(test_moe_mxfp4 tests/test_moe_mxfp4.cpp)
target_link_libraries(test_moe_mxfp4 crocinfer_kernels)
add_executable(test_nano_mqa tests/test_nano_mqa.cpp)
target_include_directories(test_nano_mqa PRIVATE tests)
target_link_libraries(test_nano_mqa crocinfer_kernels)
add_executable(test_moe_mxfp4_prefill tests/test_moe_mxfp4_prefill.cpp)
target_link_libraries(test_moe_mxfp4_prefill crocinfer_kernels)
add_executable(test_moe_decode tests/test_moe_decode.cpp)
target_link_libraries(test_moe_decode crocinfer_kernels)

add_executable(test_gdn tests/test_gdn.cpp)
target_link_libraries(test_gdn crocinfer_kernels)
add_executable(test_gdp tests/test_gdp.cpp)
target_include_directories(test_gdp PRIVATE tests)
target_link_libraries(test_gdp crocinfer_kernels)
add_executable(test_moe_glue tests/test_moe_glue.cpp)
target_link_libraries(test_moe_glue crocinfer_kernels)
add_executable(test_lm_sample tests/test_lm_sample.cpp)
target_link_libraries(test_lm_sample crocinfer_kernels)

add_library(crocinfer_runtime STATIC src/runtime/persistent.cpp)
target_include_directories(crocinfer_runtime PUBLIC include)
target_link_libraries(crocinfer_runtime PUBLIC crocinfer_sycl)

add_executable(test_persistent tests/test_persistent.cpp)
target_link_libraries(test_persistent crocinfer_kernels crocinfer_runtime)

add_executable(test_gemv_small tests/test_gemv_small.cpp)
target_link_libraries(test_gemv_small crocinfer_kernels crocinfer_runtime)

# C ABI shared library for ctypes (vLLM plugin): build/libcrocinfer_gemv.so. Built from the sources
# (position independent) so the device code is linked into the .so itself; libsycl stays dynamic.
add_library(crocinfer_gemv_c SHARED src/capi/gemv_c.cpp src/kernels/gemv_small.cpp)
target_include_directories(crocinfer_gemv_c PRIVATE include)
target_link_libraries(crocinfer_gemv_c PRIVATE crocinfer_sycl)
set_target_properties(crocinfer_gemv_c PROPERTIES OUTPUT_NAME crocinfer_gemv POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
# Intel math / compiler runtime (libsvml, libimf, libirng, libintlc) linked in statically.
target_link_options(crocinfer_gemv_c PRIVATE -static-intel)

# ---- host side: model files and tokenizer (no SYCL) ------------------------------------------------
find_package(Threads REQUIRED)
add_library(crocinfer_io STATIC src/io/json.cpp src/io/crc32c.cpp src/io/safetensors.cpp src/io/pack_reader.cpp
            src/io/parallel_read.cpp)
target_include_directories(crocinfer_io PUBLIC src)
target_link_libraries(crocinfer_io PUBLIC Threads::Threads)

add_executable(crocinfer-pack src/tools/pack.cpp src/tools/pack_plan.cpp src/tools/nano_pack_plan.cpp)
target_link_libraries(crocinfer-pack crocinfer_io)
# icpx defaults to -fp-model=fast (division by reciprocal multiply): the --dense-fp8 scales and FP8
# bytes must be IEEE-exact to match torch's conversion bit for bit.
target_compile_options(crocinfer-pack PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

add_library(crocinfer_tokenizer STATIC src/tokenizer/pretokenize.cpp src/tokenizer/tokenizer.cpp
            src/tokenizer/chat_template.cpp src/tokenizer/chat_mistral.cpp)
target_link_libraries(crocinfer_tokenizer PUBLIC crocinfer_io)

# Image preprocessing for the vision tower (decode, smart_resize, antialiased bicubic, patchify): CPU only.
# Precise FP so the resize weights and the normalization round exactly as torch does.
add_library(crocinfer_imageprep STATIC src/vision/image_preprocess.cpp src/vision/mistral_preprocess.cpp
            src/vision/stb_image_impl.cpp)
target_include_directories(crocinfer_imageprep PUBLIC src PRIVATE third_party)
target_link_libraries(crocinfer_imageprep PUBLIC crocinfer_io)
target_compile_options(crocinfer_imageprep PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)
add_executable(test_image_preprocess tests/test_image_preprocess.cpp)
target_link_libraries(test_image_preprocess crocinfer_imageprep)
target_compile_options(test_image_preprocess PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

add_executable(crocinfer-tokenize src/tools/tokenize.cpp)
target_link_libraries(crocinfer-tokenize crocinfer_tokenizer)

add_executable(test_io tests/test_io.cpp)
target_link_libraries(test_io crocinfer_io)
target_compile_options(test_io PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

# Layer kernels (norms, hyper-connections, PLE, attention, QSA) with CPU-reference tests.
add_library(crocinfer_layers STATIC src/kernels/rmsnorm.cpp src/kernels/gemv_bf16.cpp src/kernels/hyper_connection.cpp src/kernels/attention.cpp src/kernels/attn_prefill.cpp src/kernels/qsa.cpp src/kernels/ple.cpp)
target_include_directories(crocinfer_layers PUBLIC include)
target_link_libraries(crocinfer_layers PUBLIC crocinfer_sycl crocinfer_kernels)  # ple prefill uses the GEMM
foreach(t rmsnorm hyper_connection attention attn_prefill qsa ple oracle_layers)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} crocinfer_layers)
endforeach()

# ---- two-card runtime: context, pack upload, host-USM all-reduce ------------------------------------
add_library(crocinfer_rt STATIC src/runtime/cluster.cpp)
target_link_libraries(crocinfer_rt PUBLIC crocinfer_io crocinfer_sycl)
add_executable(test_cluster tests/test_cluster.cpp)
target_link_libraries(test_cluster crocinfer_rt)

# BF16 KN GEMV vs gemv_small (FP8) vs row_gemv ([N, K]) on the real per-rank dense shapes.
add_executable(test_gemv_kn tests/test_gemv_kn.cpp)
target_link_libraries(test_gemv_kn crocinfer_kernels crocinfer_layers crocinfer_io)

# ---- Qwen4 model on two cards + driver ---------------------------------------------------------------
add_library(crocinfer_model STATIC src/model/qwen4.cpp src/model/hc_kn.cpp src/model/nano.cpp)
target_include_directories(crocinfer_model PUBLIC src)
target_link_libraries(crocinfer_model PUBLIC crocinfer_rt crocinfer_kernels crocinfer_layers)
# Vision attention: 256 registers per thread. The AOT build ignores the per-kernel grf_size property
# (every kernel compiles with 128), so this one kernel is a shared library of its own whose device code
# is compiled with the large register file (libcrocinfer_vision_attn.so, found through the $ORIGIN RPATH).
add_library(crocinfer_vision_attn SHARED src/kernels/vision_attn.cpp src/kernels/pixtral_attn.cpp)
target_include_directories(crocinfer_vision_attn PUBLIC include)
target_compile_options(crocinfer_vision_attn PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(crocinfer_vision_attn PRIVATE -fsycl -fsycl-targets=spir64_gen
                    "SHELL:-Xs \"-device ${CROCINFER_AOT_DEVICES} -options -ze-opt-large-register-file\"")
set_target_properties(crocinfer_vision_attn PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(crocinfer_vision STATIC src/model/qwen4_vision.cpp src/model/nano_vision.cpp)
target_include_directories(crocinfer_vision PUBLIC src)
target_link_libraries(crocinfer_vision PUBLIC crocinfer_kernels crocinfer_io crocinfer_vision_attn)
add_executable(test_vision tests/test_vision.cpp)
target_include_directories(test_vision PRIVATE tests)
target_link_libraries(test_vision crocinfer_vision)
add_executable(test_nano_vision tests/test_nano_vision.cpp)
target_include_directories(test_nano_vision PRIVATE tests)
target_link_libraries(test_nano_vision crocinfer_vision crocinfer_imageprep)
add_executable(crocinfer-nano-check src/tools/nano_check.cpp)
target_include_directories(crocinfer-nano-check PRIVATE tests)
target_link_libraries(crocinfer-nano-check crocinfer_model)
add_executable(crocinfer-run src/tools/run.cpp src/tools/run_nano.cpp)
target_include_directories(crocinfer-run PRIVATE tests)
target_link_libraries(crocinfer-run crocinfer_model crocinfer_tokenizer)
add_library(crocinfer_server STATIC src/server/http.cpp src/server/text_stream.cpp src/server/tool_parser.cpp
            src/server/mistral_parser.cpp src/server/api_adapters.cpp)
target_include_directories(crocinfer_server PUBLIC src)
target_link_libraries(crocinfer_server PUBLIC crocinfer_tokenizer crocinfer_io)
add_executable(crocinfer-serve src/server/serve.cpp)
target_compile_definitions(crocinfer-serve PRIVATE CROCINFER_VERSION="${PROJECT_VERSION}")
target_link_libraries(crocinfer-serve crocinfer_model crocinfer_server crocinfer_tokenizer crocinfer_imageprep crocinfer_vision)
add_executable(test_tool_parser tests/test_tool_parser.cpp)
target_link_libraries(test_tool_parser crocinfer_server)
add_executable(test_api_adapters tests/test_api_adapters.cpp)
target_link_libraries(test_api_adapters crocinfer_server)
add_executable(test_mistral_parser tests/test_mistral_parser.cpp)
target_link_libraries(test_mistral_parser crocinfer_server)
add_executable(probe_graph2 tests/probe_graph2.cpp)
target_include_directories(probe_graph2 PRIVATE src)
target_link_libraries(probe_graph2 crocinfer_rt)

# Research probes for EXL3-style mul1 trellis weights (docs/research/exl3-trellis.md): a DPAS GEMV
# microbenchmark (one card) and a host-only requantization-error check on Nano's MXFP4 experts.
add_executable(probe_trellis_gemv probes/trellis_gemv.cpp)
target_link_libraries(probe_trellis_gemv crocinfer_sycl)
add_executable(probe_trellis_quality probes/trellis_quality.cpp)
target_include_directories(probe_trellis_quality PRIVATE src)
target_link_libraries(probe_trellis_quality crocinfer_io)
find_package(OpenMP)  # optional: without it the probe runs on one thread
if(OpenMP_CXX_FOUND)
  target_link_libraries(probe_trellis_quality OpenMP::OpenMP_CXX)
endif()

# ---- tests (CTest labels cpu / gpu / gpu2 / slow / needs-ref) and the CROCINFER_CPU_ONLY build ----------------
include(cmake/tests.cmake)
# Ninja: the icpx -fsycl link reports its temporary device objects (/tmp/icpx-*) as link inputs, so the
# linker's dependency file would make every SYCL executable relink on every build.
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)

# ---- install: the user-facing tools and the shared library they load ----------------------------------
if(NOT CROCINFER_CPU_ONLY)  # the CPU-only build has no SYCL targets
  install(TARGETS crocinfer-serve crocinfer-pack crocinfer-run crocinfer-tokenize crocinfer-nano-check RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(TARGETS crocinfer_vision_attn LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

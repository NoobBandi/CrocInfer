# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
project(b70_engine LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall)
include(GNUInstallDirs)
# Relocatable binaries: b70-serve finds libb70_vision_attn.so through $ORIGIN, next to itself in the
# build tree and in ../lib of an install prefix (cmake --install build --prefix DIR), so either
# directory works wherever it is mounted. The oneAPI runtime comes from the image's LD_LIBRARY_PATH.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
file(RELATIVE_PATH B70_BIN_TO_LIB "/${CMAKE_INSTALL_BINDIR}" "/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_INSTALL_RPATH "$ORIGIN/${B70_BIN_TO_LIB}")
# SYCL targets link b70_sycl: ahead-of-time compile for Battlemage G31 (Arc Pro B70) only. Host-only
# code (loader, packer, tokenizer) is built without -fsycl.
add_library(b70_sycl INTERFACE)
target_compile_options(b70_sycl INTERFACE -fsycl -fsycl-targets=spir64_gen)
target_link_options(b70_sycl INTERFACE -fsycl -fsycl-targets=spir64_gen "SHELL:-Xs \"-device bmg-g31\"")
# gemv_mx8's XMX path calls DPAS from SIMT code (__spirv_SubgroupMatrixMultiplyAccumulateINTEL).
target_link_options(b70_sycl INTERFACE "SHELL:-Xspirv-translator -spirv-ext=+SPV_INTEL_subgroup_matrix_multiply_accumulate")

add_library(b70_kernels STATIC src/kernels/linear.cpp src/kernels/moe_decode.cpp src/kernels/gemv_small.cpp src/kernels/gdn.cpp src/kernels/gdn_chunk.cpp
            src/kernels/gemv_nk.cpp src/kernels/gemv_kn.cpp src/kernels/moe_glue.cpp src/kernels/lm_sample.cpp
            src/kernels/gemm.cpp src/kernels/moe_prefill.cpp src/kernels/vision.cpp
            src/kernels/moe_mxfp4.cpp src/kernels/gemv_mx8.cpp src/kernels/nano_glue.cpp src/kernels/gdp.cpp
            src/kernels/gdp_prefill.cpp src/kernels/nano_mqa.cpp src/kernels/nano_mqa_score.cpp
            src/kernels/moe_mxfp4_prefill.cpp)
target_include_directories(b70_kernels PUBLIC include)
target_link_libraries(b70_kernels PUBLIC b70_sycl)

add_executable(test_moe_prefill tests/test_moe_prefill.cpp)
target_include_directories(test_moe_prefill PRIVATE tests)
target_link_libraries(test_moe_prefill b70_kernels)
add_executable(test_gemm tests/test_gemm.cpp)
target_include_directories(test_gemm PRIVATE tests)
target_link_libraries(test_gemm b70_kernels)
add_executable(test_gemv_mx8 tests/test_gemv_mx8.cpp)
target_link_libraries(test_gemv_mx8 b70_kernels)
add_executable(test_moe_mxfp4 tests/test_moe_mxfp4.cpp)
target_link_libraries(test_moe_mxfp4 b70_kernels)
add_executable(test_nano_mqa tests/test_nano_mqa.cpp)
target_include_directories(test_nano_mqa PRIVATE tests)
target_link_libraries(test_nano_mqa b70_kernels)
add_executable(test_moe_mxfp4_prefill tests/test_moe_mxfp4_prefill.cpp)
target_link_libraries(test_moe_mxfp4_prefill b70_kernels)
add_executable(test_moe_decode tests/test_moe_decode.cpp)
target_link_libraries(test_moe_decode b70_kernels)

add_executable(test_gdn tests/test_gdn.cpp)
target_link_libraries(test_gdn b70_kernels)
add_executable(test_gdp tests/test_gdp.cpp)
target_include_directories(test_gdp PRIVATE tests)
target_link_libraries(test_gdp b70_kernels)
add_executable(test_moe_glue tests/test_moe_glue.cpp)
target_link_libraries(test_moe_glue b70_kernels)
add_executable(test_lm_sample tests/test_lm_sample.cpp)
target_link_libraries(test_lm_sample b70_kernels)

add_library(b70_runtime STATIC src/runtime/persistent.cpp)
target_include_directories(b70_runtime PUBLIC include)
target_link_libraries(b70_runtime PUBLIC b70_sycl)

add_executable(test_persistent tests/test_persistent.cpp)
target_link_libraries(test_persistent b70_kernels b70_runtime)

add_executable(test_gemv_small tests/test_gemv_small.cpp)
target_link_libraries(test_gemv_small b70_kernels b70_runtime)

# C ABI shared library for ctypes (vLLM plugin): build/libb70_gemv.so. Built from the sources
# (position independent) so the device code is linked into the .so itself; libsycl stays dynamic.
add_library(b70_gemv_c SHARED src/capi/gemv_c.cpp src/kernels/gemv_small.cpp)
target_include_directories(b70_gemv_c PRIVATE include)
target_link_libraries(b70_gemv_c PRIVATE b70_sycl)
set_target_properties(b70_gemv_c PROPERTIES OUTPUT_NAME b70_gemv POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
# Intel math / compiler runtime (libsvml, libimf, libirng, libintlc) linked in statically.
target_link_options(b70_gemv_c PRIVATE -static-intel)

# ---- host side: model files and tokenizer (no SYCL) ------------------------------------------------
find_package(Threads REQUIRED)
add_library(b70_io STATIC src/io/json.cpp src/io/crc32c.cpp src/io/safetensors.cpp src/io/pack_reader.cpp)
target_include_directories(b70_io PUBLIC src)
target_link_libraries(b70_io PUBLIC Threads::Threads)

add_executable(b70-pack src/tools/pack.cpp src/tools/pack_plan.cpp src/tools/nano_pack_plan.cpp)
target_link_libraries(b70-pack b70_io)
# icpx defaults to -fp-model=fast (division by reciprocal multiply): the --dense-fp8 scales and FP8
# bytes must be IEEE-exact to match torch's conversion bit for bit.
target_compile_options(b70-pack PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

add_library(b70_tokenizer STATIC src/tokenizer/pretokenize.cpp src/tokenizer/tokenizer.cpp
            src/tokenizer/chat_template.cpp src/tokenizer/chat_mistral.cpp)
target_link_libraries(b70_tokenizer PUBLIC b70_io)

# Image preprocessing for the vision tower (decode, smart_resize, antialiased bicubic, patchify): CPU only.
# Precise FP so the resize weights and the normalization round exactly as torch does.
add_library(b70_imageprep STATIC src/vision/image_preprocess.cpp src/vision/stb_image_impl.cpp)
target_include_directories(b70_imageprep PUBLIC src PRIVATE third_party)
target_link_libraries(b70_imageprep PUBLIC b70_io)
target_compile_options(b70_imageprep PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)
add_executable(test_image_preprocess tests/test_image_preprocess.cpp)
target_link_libraries(test_image_preprocess b70_imageprep)
target_compile_options(test_image_preprocess PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

add_executable(b70-tokenize src/tools/tokenize.cpp)
target_link_libraries(b70-tokenize b70_tokenizer)

add_executable(test_io tests/test_io.cpp)
target_link_libraries(test_io b70_io)
target_compile_options(test_io PRIVATE $<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise>)

# Layer kernels (norms, hyper-connections, PLE, attention, QSA) with CPU-reference tests.
add_library(b70_layers STATIC src/kernels/rmsnorm.cpp src/kernels/gemv_bf16.cpp src/kernels/hyper_connection.cpp src/kernels/attention.cpp src/kernels/attn_prefill.cpp src/kernels/qsa.cpp src/kernels/ple.cpp)
target_include_directories(b70_layers PUBLIC include)
target_link_libraries(b70_layers PUBLIC b70_sycl b70_kernels)  # ple prefill uses the GEMM
foreach(t rmsnorm hyper_connection attention attn_prefill qsa ple oracle_layers)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} b70_layers)
endforeach()

# ---- two-card runtime: context, pack upload, host-USM all-reduce ------------------------------------
add_library(b70_rt STATIC src/runtime/cluster.cpp)
target_link_libraries(b70_rt PUBLIC b70_io b70_sycl)
add_executable(test_cluster tests/test_cluster.cpp)
target_link_libraries(test_cluster b70_rt)

# BF16 KN GEMV vs gemv_small (FP8) vs row_gemv ([N, K]) on the real per-rank dense shapes.
add_executable(test_gemv_kn tests/test_gemv_kn.cpp)
target_link_libraries(test_gemv_kn b70_kernels b70_layers b70_io)

# ---- Qwen4 model on two cards + driver ---------------------------------------------------------------
add_library(b70_model STATIC src/model/qwen4.cpp src/model/hc_kn.cpp src/model/nano.cpp)
target_include_directories(b70_model PUBLIC src)
target_link_libraries(b70_model PUBLIC b70_rt b70_kernels b70_layers)
# Vision attention: 256 registers per thread. The AOT build ignores the per-kernel grf_size property
# (every kernel compiles with 128), so this one kernel is a shared library of its own whose device code
# is compiled with the large register file (libb70_vision_attn.so, found through the $ORIGIN RPATH).
add_library(b70_vision_attn SHARED src/kernels/vision_attn.cpp)
target_include_directories(b70_vision_attn PUBLIC include)
target_compile_options(b70_vision_attn PRIVATE -fsycl -fsycl-targets=spir64_gen)
target_link_options(b70_vision_attn PRIVATE -fsycl -fsycl-targets=spir64_gen
                    "SHELL:-Xs \"-device bmg-g31 -options -ze-opt-large-register-file\"")
set_target_properties(b70_vision_attn PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(b70_vision STATIC src/model/qwen4_vision.cpp)
target_include_directories(b70_vision PUBLIC src)
target_link_libraries(b70_vision PUBLIC b70_kernels b70_io b70_vision_attn)
add_executable(test_vision tests/test_vision.cpp)
target_include_directories(test_vision PRIVATE tests)
target_link_libraries(test_vision b70_vision)
add_executable(b70-nano-check src/tools/nano_check.cpp)
target_include_directories(b70-nano-check PRIVATE tests)
target_link_libraries(b70-nano-check b70_model)
add_executable(b70-run src/tools/run.cpp src/tools/run_nano.cpp)
target_include_directories(b70-run PRIVATE tests)
target_link_libraries(b70-run b70_model b70_tokenizer)
add_library(b70_server STATIC src/server/http.cpp src/server/text_stream.cpp src/server/tool_parser.cpp
            src/server/mistral_parser.cpp)
target_include_directories(b70_server PUBLIC src)
target_link_libraries(b70_server PUBLIC b70_tokenizer b70_io)
add_executable(b70-serve src/server/serve.cpp)
target_link_libraries(b70-serve b70_model b70_server b70_tokenizer b70_imageprep b70_vision)
add_executable(test_tool_parser tests/test_tool_parser.cpp)
target_link_libraries(test_tool_parser b70_server)
add_executable(test_mistral_parser tests/test_mistral_parser.cpp)
target_link_libraries(test_mistral_parser b70_server)
add_executable(probe_graph2 tests/probe_graph2.cpp)
target_include_directories(probe_graph2 PRIVATE src)
target_link_libraries(probe_graph2 b70_rt)

# ---- tests (CTest labels cpu / gpu / gpu2 / slow / needs-ref) and the B70_CPU_ONLY build ----------------
include(cmake/tests.cmake)
# Ninja: the icpx -fsycl link reports its temporary device objects (/tmp/icpx-*) as link inputs, so the
# linker's dependency file would make every SYCL executable relink on every build.
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)

# ---- install: the user-facing tools and the shared library they load ----------------------------------
if(NOT B70_CPU_ONLY)  # the CPU-only build has no SYCL targets
  install(TARGETS b70-serve b70-pack b70-run b70-tokenize b70-nano-check RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(TARGETS b70_vision_attn LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

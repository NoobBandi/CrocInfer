# SPDX-License-Identifier: Apache-2.0
# CTest registration of tests/ and the CPU-only build. Included at the end of CMakeLists.txt, once every
# target exists.
#
# Labels (ctest -L takes a regular expression: use -L '^gpu$', since plain "gpu" also matches gpu2):
#   cpu         no GPU, no SYCL runtime: parsers, pack I/O, image preprocessing
#   gpu         one B70 (scripts/run.sh with CARDS=1): each kernel against its CPU reference
#   gpu2        both B70s (CARDS=0,1): the two-card runtime
#   slow        takes much longer than the rest (tens of seconds); ctest -LE slow leaves it out
#   needs-ref   reads local reference data named by an environment variable (below); when the variable
#               is unset or its path is missing the test is reported as skipped (exit code 77)
#
# Reference data (never committed; how to make each is in ref/oracle/README.md and ref/nano/README.md):
#   CROCINFER_QWEN4_MODEL         Qwen/Qwen4-35B-A3B-FP8 checkpoint directory
#   CROCINFER_QWEN4_DUMPS         Qwen4 oracle dumps (ref/oracle/run.sh output: en/, zh/, code/)
#   CROCINFER_QWEN4_ORACLE        Qwen4 kernel cases (tests/oracle/export_cases.py --out)
#   CROCINFER_QWEN4_VISION_DUMPS  Qwen4 vision tower dumps (ref/oracle/run_vision.sh output)
#   CROCINFER_QWEN4_PACKS         Qwen4 packs written with crocinfer-pack --dense-fp8
#   CROCINFER_QWEN4_BF16_PACKS    Qwen4 packs written without --dense-fp8
#   CROCINFER_NANO_MODEL          mistralai/NemoChonk-Nano-95B-A7B-Preview checkpoint directory (tekken.json)
#   CROCINFER_NANO_DUMPS          Nano reference dumps (ref/nano/run.sh output: en/, zh/, code/, long/; the
#                                 vision encoder's in/ and vision/ from SCRIPT=vision_ref.py, with --fp32 too)
#   CROCINFER_NANO_FP8_DUMPS      the same made with ref/nano --emulate-fp8 (the served FP8 KV and indexer)
#   CROCINFER_NANO_KNORM          Nano indexer k_norm weights of the MQA blocks as B<nn>.k_norm.{weight,bias}.npy
#
# Not in CTest: the Python checkers tests/*_check.py compare the C++ side with the models' own Python code
# and need a checkpoint plus a vLLM / transformers image (each file's docstring says how to run it):
#   tokenizer_check.py, tool_parser_check.py, mistral_parser_check.py, image_preprocess_check.py,
#   pack_check.py; tests/oracle/export_cases.py writes the CROCINFER_QWEN4_ORACLE cases.
#
# CPU-only build (CI; any C++20 compiler, no oneAPI):
#   cmake -S . -B build-cpu -G Ninja -DCROCINFER_CPU_ONLY=ON && cmake --build build-cpu && ctest --test-dir build-cpu -L cpu
# Every target that compiles SYCL code is left out of the default build; the rest are built as usual.

option(CROCINFER_CPU_ONLY "Build only the targets that need no SYCL compiler, and register only their tests" OFF)

enable_testing()

# True when the target, or anything it links, compiles or links with -fsycl.
function(crocinfer_uses_sycl tgt out)
  get_property(memo GLOBAL PROPERTY CROCINFER_USES_SYCL_${tgt} SET)
  if(memo)
    get_property(r GLOBAL PROPERTY CROCINFER_USES_SYCL_${tgt})
    set(${out} ${r} PARENT_SCOPE)
    return()
  endif()
  set(r FALSE)
  get_target_property(imported ${tgt} IMPORTED)
  if(NOT imported)
    set(deps "")
    foreach(p COMPILE_OPTIONS INTERFACE_COMPILE_OPTIONS LINK_OPTIONS INTERFACE_LINK_OPTIONS LINK_LIBRARIES
              INTERFACE_LINK_LIBRARIES)
      get_target_property(v ${tgt} ${p})
      if(NOT v)
        continue()
      endif()
      if(p MATCHES "LINK_LIBRARIES$")
        list(APPEND deps ${v})
      elseif("${v}" MATCHES "-fsycl")
        set(r TRUE)
      endif()
    endforeach()
    foreach(d IN LISTS deps)
      if(NOT r AND TARGET ${d})
        crocinfer_uses_sycl(${d} r)
      endif()
    endforeach()
  endif()
  set_property(GLOBAL PROPERTY CROCINFER_USES_SYCL_${tgt} ${r})
  set(${out} ${r} PARENT_SCOPE)
endfunction()

if(CROCINFER_CPU_ONLY)
  get_property(all_targets DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
  set(host_targets "")
  foreach(t IN LISTS all_targets)
    crocinfer_uses_sycl(${t} sycl)
    if(sycl)
      set_target_properties(${t} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    else()
      list(APPEND host_targets ${t})
      # The same IEEE rounding the -fp-model=precise of the icpx build asks for (no FMA contraction).
      target_compile_options(${t} PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
    endif()
  endforeach()
  list(JOIN host_targets " " host_list)
  message(STATUS "CROCINFER_CPU_ONLY: building ${host_list}")
elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(WARNING "The kernels need the oneAPI DPC++ compiler (icpx) of the pinned image (scripts/run.sh). "
                  "For the targets that need no SYCL, configure with -DCROCINFER_CPU_ONLY=ON.")
endif()

# crocinfer_test(NAME TARGET tgt [ARGS ...] LABELS ... [NEEDS VAR,...] [ENV NAME=VALUE ...] [TIMEOUT s]
#          [PASS_REGEX re])
# NEEDS: run through tests/needs.sh, which skips the test (77) unless every VAR names an existing path
# and substitutes @VAR@ in ARGS and ENV.
function(crocinfer_test name)
  cmake_parse_arguments(T "" "TARGET;TIMEOUT;NEEDS;PASS_REGEX" "ARGS;LABELS;ENV" ${ARGN})
  if(NOT TARGET ${T_TARGET})
    message(FATAL_ERROR "crocinfer_test(${name}): no target ${T_TARGET}")
  endif()
  get_target_property(excluded ${T_TARGET} EXCLUDE_FROM_ALL)
  if(excluded)
    return()  # CROCINFER_CPU_ONLY and a SYCL target
  endif()
  set(labels ${T_LABELS})
  if(T_NEEDS)
    list(APPEND labels needs-ref)
    add_test(NAME ${name} COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/needs.sh ${T_NEEDS} ${T_ENV} --
                                  $<TARGET_FILE:${T_TARGET}> ${T_ARGS})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  else()
    add_test(NAME ${name} COMMAND ${T_TARGET} ${T_ARGS})
  endif()
  if(NOT T_TIMEOUT)
    set(T_TIMEOUT 300)
  endif()
  set_tests_properties(${name} PROPERTIES LABELS "${labels}" TIMEOUT ${T_TIMEOUT})
  if(T_PASS_REGEX)
    set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${T_PASS_REGEX}")
  endif()
  if(NOT "cpu" IN_LIST labels)
    # One GPU job at a time, also under ctest -j: the tests time kernels and size buffers for a whole card.
    set_tests_properties(${name} PROPERTIES RESOURCE_LOCK crocinfer_gpu)
  endif()
endfunction()

# ---- cpu --------------------------------------------------------------------------------------------
crocinfer_test(test_io TARGET test_io LABELS cpu)
crocinfer_test(test_image_preprocess TARGET test_image_preprocess LABELS cpu)
# test_tool_parser is the driver of tests/tool_parser_check.py (which compares it with the checkpoint's
# qwen4_detector.py); here it runs on two fixed cases whose expected output is the detector's.
if(TARGET test_tool_parser)
  get_target_property(excluded test_tool_parser EXCLUDE_FROM_ALL)
  if(NOT excluded)
    add_test(NAME test_tool_parser
             COMMAND sh -c "out=$(\"$0\" \"$1\") && printf '%s\\n' \"$out\" | diff -u \"$2\" -"
                     $<TARGET_FILE:test_tool_parser>
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/tool_parser_smoke.jsonl
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/tool_parser_smoke.expected)
    set_tests_properties(test_tool_parser PROPERTIES LABELS cpu TIMEOUT 60)
  endif()
endif()
# Built-in self checks; the parser needs the Nano tokenizer (tekken.json) of the checkpoint.
crocinfer_test(test_api_adapters TARGET test_api_adapters LABELS cpu)
crocinfer_test(test_mistral_parser TARGET test_mistral_parser LABELS cpu NEEDS CROCINFER_NANO_MODEL ARGS @CROCINFER_NANO_MODEL@)

# ---- gpu: kernels against CPU references (random inputs at the models' shapes) ------------------------
# Each runs its default mode (or the mode named "check" / "unit"), checks first and then its timings.
crocinfer_test(test_rmsnorm TARGET test_rmsnorm LABELS gpu)
crocinfer_test(test_hyper_connection TARGET test_hyper_connection LABELS gpu)
crocinfer_test(test_attention TARGET test_attention LABELS gpu)
crocinfer_test(test_attn_prefill TARGET test_attn_prefill LABELS gpu)
crocinfer_test(test_qsa TARGET test_qsa LABELS gpu)
crocinfer_test(test_ple TARGET test_ple LABELS gpu)
crocinfer_test(test_gemm TARGET test_gemm LABELS gpu ARGS check)
crocinfer_test(test_gemv_small TARGET test_gemv_small LABELS gpu ARGS check)
crocinfer_test(test_gemv_kn TARGET test_gemv_kn LABELS gpu ARGS check)
crocinfer_test(test_gemv_mx8 TARGET test_gemv_mx8 LABELS gpu)
crocinfer_test(test_moe_decode TARGET test_moe_decode LABELS gpu)
crocinfer_test(test_moe_prefill TARGET test_moe_prefill LABELS gpu)
crocinfer_test(test_moe_glue TARGET test_moe_glue LABELS gpu ARGS check)
crocinfer_test(test_moe_mxfp4 TARGET test_moe_mxfp4 LABELS gpu)
crocinfer_test(test_moe_mxfp4_swiglu TARGET test_moe_mxfp4 ARGS 4 50 qwen4 LABELS gpu)
crocinfer_test(test_moe_mxfp4_prefill TARGET test_moe_mxfp4_prefill LABELS gpu)
crocinfer_test(test_gdn TARGET test_gdn LABELS gpu ARGS check)
crocinfer_test(test_gdp TARGET test_gdp LABELS gpu ARGS check)
crocinfer_test(test_nano_mqa TARGET test_nano_mqa LABELS gpu slow ARGS --no-timing)  # ~40 s: caches up to 256K
crocinfer_test(test_lm_sample TARGET test_lm_sample LABELS gpu ARGS check)
crocinfer_test(test_vision TARGET test_vision LABELS gpu ARGS unit)
crocinfer_test(test_nano_vision TARGET test_nano_vision LABELS gpu ARGS unit)
crocinfer_test(test_persistent TARGET test_persistent LABELS gpu ARGS chain)

# ---- gpu2: both cards ---------------------------------------------------------------------------------
crocinfer_test(test_cluster TARGET test_cluster LABELS gpu2)
# Probe: two recorded graphs that meet in the all-reduce; prints "ok" when the all-reduce checks out.
crocinfer_test(probe_graph2 TARGET probe_graph2 LABELS gpu2 PASS_REGEX "(^|\n)ok\n")

# ---- needs-ref: against the Hugging Face / mistral_common references and real weights ----------------
crocinfer_test(test_gdn_oracle TARGET test_gdn LABELS gpu NEEDS CROCINFER_QWEN4_ORACLE ARGS oracle @CROCINFER_QWEN4_ORACLE@)
crocinfer_test(test_moe_glue_oracle TARGET test_moe_glue LABELS gpu NEEDS CROCINFER_QWEN4_ORACLE ARGS oracle @CROCINFER_QWEN4_ORACLE@)
crocinfer_test(test_lm_sample_oracle TARGET test_lm_sample LABELS gpu NEEDS CROCINFER_QWEN4_ORACLE ARGS oracle @CROCINFER_QWEN4_ORACLE@)
crocinfer_test(test_oracle_layers TARGET test_oracle_layers LABELS gpu NEEDS CROCINFER_QWEN4_DUMPS,CROCINFER_QWEN4_MODEL
         ENV CROCINFER_DUMPS=@CROCINFER_QWEN4_DUMPS@/en CROCINFER_MODEL=@CROCINFER_QWEN4_MODEL@ TIMEOUT 1800)
crocinfer_test(test_vision_oracle TARGET test_vision LABELS gpu NEEDS CROCINFER_QWEN4_MODEL,CROCINFER_QWEN4_VISION_DUMPS
         ARGS oracle @CROCINFER_QWEN4_MODEL@ @CROCINFER_QWEN4_VISION_DUMPS@ TIMEOUT 1800)
crocinfer_test(test_gemv_kn_pack TARGET test_gemv_kn LABELS gpu NEEDS CROCINFER_QWEN4_BF16_PACKS,CROCINFER_QWEN4_PACKS
         ARGS pack @CROCINFER_QWEN4_BF16_PACKS@/qwen4-35b-a3b.rank0.b70pack @CROCINFER_QWEN4_PACKS@/qwen4-35b-a3b.rank0.b70pack)
crocinfer_test(test_gdp_dumps TARGET test_gdp LABELS gpu NEEDS CROCINFER_NANO_DUMPS,CROCINFER_NANO_MODEL
         ARGS dumps @CROCINFER_NANO_DUMPS@ @CROCINFER_NANO_MODEL@ TIMEOUT 1800)
crocinfer_test(test_nano_vision_dumps TARGET test_nano_vision LABELS gpu NEEDS CROCINFER_NANO_MODEL,CROCINFER_NANO_DUMPS
         ARGS oracle @CROCINFER_NANO_MODEL@ @CROCINFER_NANO_DUMPS@ chart shapes)
crocinfer_test(test_nano_mqa_dumps TARGET test_nano_mqa LABELS gpu NEEDS CROCINFER_NANO_FP8_DUMPS,CROCINFER_NANO_KNORM
         ARGS --dumps @CROCINFER_NANO_FP8_DUMPS@/en --knorm @CROCINFER_NANO_KNORM@)
crocinfer_test(test_cluster_packs TARGET test_cluster LABELS gpu2 NEEDS CROCINFER_QWEN4_PACKS ARGS --packs @CROCINFER_QWEN4_PACKS@)

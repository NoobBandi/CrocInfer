// SPDX-License-Identifier: Apache-2.0
// One projection y[M, N] = x[M, K] (bf16) @ W[K, N] for a KN weight as the pack stores it: FP8 e4m3
// with a per-output-column fp32 scale (the dense-FP8 pack) or BF16.
//   M = 1..8 (decode): gemv_small (FP8) or gemv_kn (BF16), tile configuration from each kernel's
//     tuned choose(), resolved once per M when the Linear is described;
//   M > 8 (prefill): the DPAS GEMM (gemm.h) when the shape and pointers allow it and the scratch
//     has a GEMM workspace; N < 16 (HC inject, N = 4) a per-row reduction; else the decode kernels
//     on 8-row slices.
// All paths are deterministic and graph-safe.
//
// Core-layer contract: raw device pointers and a sycl::queue; no allocation inside.
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <string>

#include "crocinfer/gemv_kn.h"
#include "crocinfer/gemv_small.h"

namespace crocinfer {

enum class LinOut : int { Bf16 = 0, F32 = 1, F32Round = 2 };  // F32Round: bf16-rounded values in fp32

struct Linear {
  int K = 0, N = 0;
  const void* w = nullptr;        // [K, N] row major: uint8_t e4m3 when scale != nullptr, else bf16
  const float* scale = nullptr;   // [N] per output column (FP8 only)
  bool fp8() const { return scale != nullptr; }
  // Per M = 1..8: resolved tile configurations (set by linear_prepare).
  gemv_small::Config cs[9];
  gemv_kn::Config ck[9];
};

// Shared scratch (one per queue; calls that run one after another may share it).
struct LinScratch {
  float* part = nullptr;
  size_t part_floats = 0;
  uint32_t* counters = nullptr;  // zeroed once
  size_t counter_words = 0;
  void* gemm_ws = nullptr;       // M > 8 only: gemm::workspace_bytes(M, K) for the largest call
  size_t gemm_ws_bytes = 0;
};

// Resolves the configurations and checks every M; returns "" or the reason it is unsupported.
std::string linear_prepare(Linear& l);
// Scratch this Linear needs at its largest M (8).
size_t linear_part_floats(const Linear& l);
size_t linear_counter_words(const Linear& l);

sycl::event linear(sycl::queue& q, const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode,
                   const LinScratch& s);

}  // namespace crocinfer

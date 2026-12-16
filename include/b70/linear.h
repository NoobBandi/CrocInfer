// SPDX-License-Identifier: Apache-2.0
// One decode projection y[M, N] = x[M, K] (bf16) @ W[K, N] for a KN weight as the pack stores it:
// FP8 e4m3 with a per-output-column fp32 scale (the dense-FP8 pack) runs on gemv_small, BF16 on
// gemv_kn. Both are deterministic and graph-safe; the tile configuration comes from each kernel's
// tuned choose() and is resolved once per M when the Linear is described.
//
// Core-layer contract: raw device pointers and a sycl::queue; no allocation inside.
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <string>

#include "b70/gemv_kn.h"
#include "b70/gemv_small.h"

namespace b70 {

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
};

// Resolves the configurations and checks every M; returns "" or the reason it is unsupported.
std::string linear_prepare(Linear& l);
// Scratch this Linear needs at its largest M (8).
size_t linear_part_floats(const Linear& l);
size_t linear_counter_words(const Linear& l);

sycl::event linear(sycl::queue& q, const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode,
                   const LinScratch& s);

}  // namespace b70

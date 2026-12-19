// SPDX-License-Identifier: Apache-2.0
// Qwen4-Exp hyper-connection GatedResidual (hc_count 4, hidden 2048, low rank 256), BF16 weights,
// M = 1..8 tokens, run replicated on both cards. HF math (Qwen4ExpTextGatedResidual), with every
// bf16 tensor op rounded where the reference rounds:
//   normed = hc_norm(h)                         grouped zero-centred RMSNorm, 4 groups of 2048
//   a      = silu(down(normed) / 4)             down [256, 8192]
//   s      = sigmoid(up(a))                     up   [8192, 256]
//   mixed  = mean_s(s[s, :] * normed[s, :])     -> [2048], the mixer input
//   inj    = 2 * sigmoid(inject(normed) / 4)    inject [4, 8192] (absent in the final mixer)
// and after the mixer (attention / linear attention / MoE) produced y [2048]:
//   combine: h'[s, :] = h[s, :] + y * inj[s]
//
// Kernels: hc_norm is rmsnorm (or fused into the previous combine: hc_combine_norm), then
// row_gemv (down + inject rows, silu / sigmoid epilogue, last-arriver slice sum), then hc_up_mix.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace crocinfer {

constexpr int kHcCount = 4;
constexpr int kHcHidden = 2048;
constexpr int kHcWidth = kHcCount * kHcHidden;  // 8192
constexpr int kHcRank = 256;

struct HcWeights {
  const uint16_t* norm_w = nullptr;  // hc_norm.weight [8192]
  const uint16_t* down = nullptr;    // input_mix_weight_down [256, 8192]
  const uint16_t* up = nullptr;      // input_mix_weight_up [8192, 256]
  const uint16_t* inject = nullptr;  // block_inject_weight [4, 8192]; nullptr for the final mixer
};

// Scratch per call; may be shared by calls that run one after another on an in-order queue.
struct HcScratch {
  uint16_t* normed = nullptr;  // [8, 8192] bf16
  uint16_t* act = nullptr;     // [8, 256] bf16
  float* part = nullptr;       // hc_part_floats()
  uint32_t* counters = nullptr;  // hc_counter_words(), zeroed once
};
size_t hc_part_floats();
size_t hc_counter_words();

// mixed [M, 2048] bf16 and inj [M, 4] fp32 (bf16 values; untouched when w.inject is null) from
// `normed` = hc_norm(h) already in scratch.normed.
sycl::event hc_mix(sycl::queue& q, int M, const HcWeights& w, HcScratch& s, uint16_t* mixed, float* inj,
                   std::vector<sycl::event>* ev = nullptr);

// Whole GatedResidual from the hyper-connection stream h [M, 8192]: norm into scratch, then hc_mix.
sycl::event hc_forward(sycl::queue& q, int M, const HcWeights& w, const uint16_t* h, HcScratch& s, uint16_t* mixed,
                       float* inj, std::vector<sycl::event>* ev = nullptr);

// out[m, s*2048 + j] = bf16(h[m, s*2048 + j] + bf16(y[m, j] * inj[m, s])); out may alias h.
sycl::event hc_combine(sycl::queue& q, int M, const uint16_t* h, const uint16_t* y, const float* inj, uint16_t* out);

// hc_combine fused with the next GatedResidual's hc_norm: writes the new stream `out` (may alias h)
// and normed = hc_norm(out) with weight next_norm_w.
sycl::event hc_combine_norm(sycl::queue& q, int M, const uint16_t* h, const uint16_t* y, const float* inj,
                            uint16_t* out, const uint16_t* next_norm_w, uint16_t* normed, float eps = 1e-6f);

}  // namespace crocinfer

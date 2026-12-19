// SPDX-License-Identifier: Apache-2.0
// Hyper-connection GatedResidual on KN weights (BF16 or the dense-FP8 pack), same math and bf16
// rounding points as include/crocinfer/hyper_connection.h:
//   normed = hc_norm(h)                               rmsnorm, 4 groups of 2048, (1 + w)
//   dn     = normed @ down        [8192 -> 256]       linear (fp32 out)
//   ij     = normed @ inject      [8192 -> 4]         linear, BF16 skinny (fp32 out)
//   act    = bf16(silu(bf16(bf16(dn) / 4))),  inj = bf16(2 * bf16(sigmoid(bf16(bf16(ij) / 4))))
//   u      = bf16(act @ up)       [256 -> 8192]       linear (bf16 out)
//   mixed  = bf16(sum_s bf16(bf16(sigmoid(u[s])) * normed[s]) / 4)
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <vector>

#include "crocinfer/linear.h"

namespace crocinfer::model {

struct HcKn {
  const uint16_t* norm_w = nullptr;  // [8192]
  Linear down, up, inject;           // inject.w == nullptr for the final mixer
};

struct HcKnScratch {
  uint16_t* normed = nullptr;  // [8][8192]
  float* dn = nullptr;         // [8][256 + 4]: down | inject outputs
  uint16_t* act = nullptr;     // [8][256]
  uint16_t* u = nullptr;       // [8][8192]
};

// `normed` already holds hc_norm(h) (from hc_kn_norm or a fused combine).
// ev (optional) receives one event per launch, in order: [norm,] down, inject (if any), act, up, mix.
sycl::event hc_kn_mix(sycl::queue& q, int M, const HcKn& w, const HcKnScratch& s, const LinScratch& ls, uint16_t* mixed,
                      float* inj, std::vector<sycl::event>* ev = nullptr);
sycl::event hc_kn_forward(sycl::queue& q, int M, const HcKn& w, const uint16_t* h, const HcKnScratch& s,
                          const LinScratch& ls, uint16_t* mixed, float* inj, std::vector<sycl::event>* ev = nullptr);

}  // namespace crocinfer::model

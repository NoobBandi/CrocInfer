// SPDX-License-Identifier: Apache-2.0
// Zero-centred RMSNorm of Qwen4-Exp (Qwen3_5RMSNorm / Qwen4ExpTextRMSNorm):
//   y = bf16( (x * rsqrt(mean(x^2) + eps)) * (1 + w) )      (fp32 math, one rounding)
// The weight is stored zero-centred (the init zeroes it), so gamma = 1 + w.
// One kernel covers the three uses:
//   plain       group = n              (e.g. a 2048 hidden norm)
//   grouped     group = 2048, n = 8192 (hc_norm / PLE norms over the 4 hyper-connection streams, w_len = n)
//   per head    group = head_dim       (q_norm / k_norm with head_dim 256, indexer norms with 128,
//                                       w_len = head_dim: one weight shared by every head)
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer {

struct RmsNormDesc {
  int rows = 1;                  // tokens
  int n = 0;                     // elements per row, n % group == 0
  int group = 0;                 // power of two in [128, 8192]
  const uint16_t* x = nullptr;   // [rows, ldx] bf16
  int ldx = 0;
  uint16_t* out = nullptr;       // [rows, ldo] bf16; may alias x (same ld)
  int ldo = 0;
  const uint16_t* w = nullptr;   // bf16, index k % w_len (w_len == n or w_len == group)
  int w_len = 0;
  float eps = 1e-6f;
};

// Empty string when supported, else the reason.
const char* rmsnorm_check(const RmsNormDesc& d);
sycl::event rmsnorm(sycl::queue& q, const RmsNormDesc& d);

}  // namespace crocinfer

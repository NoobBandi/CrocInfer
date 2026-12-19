// SPDX-License-Identifier: Apache-2.0
// Pieces shared by the GDP decode and prefill kernels (include/crocinfer/gdp.h): channel offsets of a
// head, the conv tap layout and the scalar activations, so that both paths do the same arithmetic.
// Private to src/kernels.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "crocinfer/gdp.h"
#include "kcommon.h"

namespace crocinfer::gdp {

constexpr int kDk = kGdpDk;   // 128
constexpr int kDv = kGdpDv;   // 64
constexpr int kN = kGdpSteps; // 3
constexpr int kHeadCh = kDk + kN * kDk + kN * kDv;  // 704 conv channels per head

// First conv channel of head h's q, k_j and v_j vectors (H heads on the rank).
inline int q_ch(int H, int h) { return h * kDk; }
inline int k_ch(int H, int h, int j) { return H * kDk + (h * kN + j) * kDk; }
inline int v_ch(int H, int h, int j) { return H * (kDk + kN * kDk) + (h * kN + j) * kDv; }

// x * sigmoid(x) with the hardware exp / reciprocal (a few ulp, fp32 sums follow)
inline float silu(float x) { return x * sycl::native::recip(1.0f + sycl::native::exp(-x)); }
inline float sigmoid(float x) { return sycl::native::recip(1.0f + sycl::native::exp(-x)); }
// g = -exp(A_log) * softplus(a + dt_bias), F.softplus with threshold 20
inline float log_decay(float a, float A_log, float dt_bias) {
  const float x = a + dt_bias;
  const float sp = x > 20.f ? x : sycl::log1p(sycl::exp(x));
  return -sycl::exp(A_log) * sp;
}

// conv of 8 channels for one output row: taps wr (8 channels x 4 taps, 4 x 16 bytes: [C][4] rows of
// 8 consecutive channels), rows x0 (oldest) .. x3 (current), each 8 bf16; silu applied.
inline void conv8(const sycl::uint4* wr, const sycl::uint4& x0, const sycl::uint4& x1, const sycl::uint4& x2,
                  const sycl::uint4& x3, float* y) {
  float a[8], b[8], c[8], d[8];
  kc::unpack8(x0, a);
  kc::unpack8(x1, b);
  kc::unpack8(x2, c);
  kc::unpack8(x3, d);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint32_t w01 = wr[e / 2][(e % 2) * 2], w23 = wr[e / 2][(e % 2) * 2 + 1];
    const float v = kc::bf16_lo(w01) * a[e] + kc::bf16_hi(w01) * b[e] + kc::bf16_lo(w23) * c[e] + kc::bf16_hi(w23) * d[e];
    y[e] = silu(v);
  }
}

// float -> bf16 bits without a branch (round to nearest even; NaN kept quiet)
inline uint32_t bf16_bits(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint32_t nan = (u >> 16) | 0x40u;
  return (u & 0x7FFFFFFFu) > 0x7F800000u ? nan : r;
}
inline uint32_t pack2(float lo, float hi) { return bf16_bits(lo) | (bf16_bits(hi) << 16); }

}  // namespace crocinfer::gdp

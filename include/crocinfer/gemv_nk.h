// SPDX-License-Identifier: Apache-2.0
// Decode GEMV on BF16 weights in their checkpoint layout (no repacking):
//   y[m, n] = sum_k x[m, k] * W[n, k]      x [M, K] bf16, W [N, K] bf16 row major (nn.Linear weight)
// for M = 1..8 token rows. Used for the BF16 projections of Qwen4-35B-A3B-FP8 that the glue
// kernels own: router (+ shared expert gate / up, concatenated into one W), shared expert down,
// lm_head (124160 rows per rank).
//
// Work split: a work-group of 128 lanes (8 sub-groups) covers RS * 8 / KSW rows; the KSW
// sub-groups of a row group split K, and lane l of a sub-group reads the 16-byte chunks
// l, l + 16, ... of its K slice, so a sub-group reads 256 contiguous bytes per load. Lanes keep fp32
// sums for their RS rows x M tokens, reduced through SLM. fp32 accumulation, one rounding at the end
// (like F.linear in bf16 with fp32 accumulation).
//
// Epilogue: y = acc (optionally rounded to bf16, as the reference's bf16 linear output), then times
// row_scale[m] when given; stored as fp32 or bf16.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer {

struct GemvBf16 {
  int M = 1, K = 2048, N = 0;      // K % (128 * KSW) == 0
  const uint16_t* x = nullptr;     // [M][ldx] bf16
  int ldx = 0;
  const uint16_t* w = nullptr;     // [N][K] bf16
  void* y = nullptr;               // [M][ldy] fp32 or bf16
  int ldy = 0;
  bool y_bf16 = false;
  bool round_bf16 = true;          // round the sum to bf16 before scaling / storing as fp32
  const float* row_scale = nullptr;  // optional [M]: y[m, :] *= row_scale[m]
};

struct GemvBf16Config {
  int rs = 4;   // rows per sub-group: 1, 2 or 4
  int ksw = 1;  // sub-groups splitting K: 1, 2, 4 or 8
};

GemvBf16Config gemv_bf16_choose(const GemvBf16& d);
bool gemv_bf16_supported(const GemvBf16& d, const GemvBf16Config& c);
sycl::event gemv_bf16(sycl::queue& q, const GemvBf16& d, const GemvBf16Config& c);
inline sycl::event gemv_bf16(sycl::queue& q, const GemvBf16& d) { return gemv_bf16(q, d, gemv_bf16_choose(d)); }

}  // namespace crocinfer

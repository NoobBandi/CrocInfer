// SPDX-License-Identifier: Apache-2.0
// Decode GEMV on MXFP8 weights (OCP MX: e4m3 values, one E8M0 scale per 32 consecutive inputs of a
// row), the NemoChonk Nano projections that the checkpoint ships with qscale_weight:
//   y[m, n] = sum_k x[m, k] * e4m3(W[n, k]) * 2^(S[n, k / 32] - 127)
// x [M, K] bf16, W [N, K] e4m3 row major, S [N, K/32] u8, M = 1..8 token rows, fp32 accumulation.
//
// Same work split as gemv_nk (BF16): a work-group of 128 lanes covers RS * 8 / KSW rows; lane l of a
// sub-group reads the 16-byte chunks l, l + 16, ... of its K slice (a sub-group reads 256 contiguous
// bytes per load) with the scale byte of each chunk's block; lanes keep fp32 sums for their RS rows x
// M tokens, reduced through SLM in a fixed order (deterministic).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace b70 {

struct GemvMx8 {
  int M = 1, K = 0, N = 0;          // K % (256 * KSW) == 0
  const uint16_t* x = nullptr;      // [M][ldx] bf16
  int ldx = 0;
  const uint8_t* w = nullptr;       // [N][K] e4m3
  const uint8_t* s = nullptr;       // [N][K / 32] E8M0
  void* y = nullptr;                // [M][ldy] fp32 or bf16
  int ldy = 0;
  bool y_bf16 = false;
  bool round_bf16 = false;          // fp32 output: store the bf16-rounded sum
  const float* add = nullptr;       // optional fp32 [M][ldy] added before the store (residual)
  // Nano clamped ReLU^2 epilogue, the rounding points of moe_mxfp4: a = bf16(sum),
  // y = bf16(relu(bf16(c * tanh(a / c)))^2) with c = act_clamp. 0: none.
  float act_clamp = 0.f;
};

struct GemvMx8Config {
  int rs = 2;   // rows per sub-group: 1, 2 or 4
  int ksw = 1;  // sub-groups splitting K: 1, 2 or 4
};

GemvMx8Config gemv_mx8_choose(const GemvMx8& d);
bool gemv_mx8_supported(const GemvMx8& d, const GemvMx8Config& c);
sycl::event gemv_mx8(sycl::queue& q, const GemvMx8& d, const GemvMx8Config& c);
inline sycl::event gemv_mx8(sycl::queue& q, const GemvMx8& d) { return gemv_mx8(q, d, gemv_mx8_choose(d)); }

// Prefill helper: W [N][K] e4m3 + S [N][K/32] E8M0 -> out [K][ldo] bf16 = W^T (the gemm KN layout),
// columns n of the output. Exact: e4m3 times a power of two always fits bf16 (3 of its 7 mantissa
// bits; the exponent range is fp32's). N % 64 == 0, K % 64 == 0, ldo % 8 == 0, 16-byte aligned rows.
sycl::event mx8_to_kn_bf16(sycl::queue& q, const uint8_t* w, const uint8_t* s, int N, int K, uint16_t* out, int ldo);

// Load-time quantiser: columns [0, N) of a bf16 KN matrix in [K][ldi] -> W [N][K] e4m3 + S [N][K/32]
// E8M0, per 32 inputs of a row the scale 2^ceil(log2(amax / 448)) (no value saturates), the values
// rounded to nearest even. K % 32 == 0. `in` must not overlap w or s.
sycl::event kn_bf16_to_mx8(sycl::queue& q, const uint16_t* in, int ldi, int K, int N, uint8_t* w, uint8_t* s);

}  // namespace b70

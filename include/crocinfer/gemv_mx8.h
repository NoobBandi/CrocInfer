// SPDX-License-Identifier: Apache-2.0
// Decode GEMV on MXFP8 weights (OCP MX: e4m3 values, one E8M0 scale per 32 consecutive inputs of a
// row), the NemoChonk Nano projections that the checkpoint ships with qscale_weight:
//   y[m, n] = sum_k x[m, k] * e4m3(W[n, k]) * 2^(S[n, k / 32] - 127)
// x [M, K] bf16, W [N, K] e4m3 row major, S [N, K/32] u8, M = 1..8 token rows, fp32 accumulation.
//
// Same work split as gemv_nk (BF16): a work-group of 128 lanes covers RS * 8 / KSW rows; lane l of a
// sub-group reads the 16-byte chunks l, l + 16, ... of its K slice (a sub-group reads 256 contiguous
// bytes per load) with the scale byte of each chunk's block; lanes keep fp32 sums for their RS rows x
// M tokens, reduced through SLM in a fixed order (deterministic). At bandwidth for M = 1, compute
// bound beyond.
//
// XMX path (GemvMx8Config::xmx, chosen for M >= 2): DPAS bf16 8 x M x 16 per 32 inputs and 16 rows.
// W arrives through transposed 2D block loads (lane = row, 32 e4m3 = one scale block), each byte
// decodes exactly to bf16 (e4m3 * 2^-8 via fp16), a block's 32 products sum in fp32 and add to the
// accumulator times 2^(S - 127 + 8). Same products as the SIMT path; only the fp32 summation order
// differs (the epilogue rounding points are the same). A work-group of sgs sub-groups splits K, summed
// through SLM in sub-group order: deterministic, no scratch, no atomics. Needs w and x 64-byte
// aligned, s 4-byte aligned, ldx % 8 == 0, K % (kt * sgs) == 0, and the link option
// -spirv-ext=+SPV_INTEL_subgroup_matrix_multiply_accumulate (set on crocinfer_sycl in CMakeLists.txt).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer {

struct GemvMx8 {
  int M = 1, K = 0, N = 0;          // SIMT path: K % (256 * KSW) == 0; XMX path: K % (kt * sgs) == 0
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
  // SIMT path (xmx == false)
  int rs = 2;   // rows per sub-group: 1, 2 or 4
  int ksw = 1;  // sub-groups splitting K: 1, 2 or 4
  // XMX path (xmx == true)
  bool xmx = false;
  int nb = 1;   // 16-row blocks of W per sub-group: 1 or 2
  int kt = 128; // inputs per sub-group step: 32, 64 or 128
  int sgs = 4;  // sub-groups per work-group, splitting K: K % (kt * sgs) == 0, 1 .. 32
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

}  // namespace crocinfer

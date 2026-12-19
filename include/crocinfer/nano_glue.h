// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano block glue (docs/NANO_ARCH.md sections 3, 4 and 7), M = 1..8 token rows, run
// replicated on both ranks.
//
// Wide residual: 3 fp32 streams per token, S [M][3][3072] (the reference keeps them in fp32; the
// served model in bf16). Logits and norm weights are the checkpoint's bf16 vectors.
//   init : S[s] = emb                                      (all three streams)
//   write: S[s] = S[s] * (1 - 0.1 * sigmoid(-b[s])) + u * 2 * sigmoid(a[s])
//   read : out = bf16( RMSNorm_w( sum_s sigmoid(r[s]) * S[s] ) ), eps 1e-5, plain weight (x * w)
// nano_residual does an optional init or write, then up to two reads of the updated streams, in one
// work-group per token.
//
// Router (latent MoE): y [M][ldy] fp32 from the replicated router GEMV, gate logits in columns
// 0..E-1 and the latent (routed_expert_down_proj) in E..E+L-1:
//   s = sigmoid(logit), key = s + bias, top-k of key (ties: lower expert id),
//   w = s / sum_topk(s) * scale; lat = bf16(latent)
//
// RMSNorm: out = bf16(RMSNorm_w(x)) of fp32 or bf16 rows, plain weight, optionally storing only the
// column slice [col0, col0 + ncols) (a rank's K half of a row-split projection's input). With a bias:
// LayerNorm, out = bf16((x - mean) * rsqrt(var + eps) * w + bias) (the indexer's q_input_norm).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer {

constexpr int kNanoD = 3072;
constexpr int kNanoStreams = 3;

struct NanoRead {
  const uint16_t* logit = nullptr;   // [3] bf16 read_logit
  const uint16_t* norm_w = nullptr;  // [3072] bf16
  uint16_t* out = nullptr;           // [M][ldo] bf16
  int ldo = kNanoD;
};

struct NanoResidual {
  int M = 1;
  float* S = nullptr;                      // [M][3][3072] fp32
  const uint16_t* emb = nullptr;           // init: [M][3072] bf16 embedding rows (excludes u)
  const float* u = nullptr;                // write: [M][ldu] fp32 update
  int ldu = kNanoD;
  const uint16_t* write_logit = nullptr;   // [3] bf16
  const uint16_t* retain_logit = nullptr;  // [3] bf16
  NanoRead read[2];
  int nreads = 0;                          // 0..2
  float eps = 1e-5f;
};
sycl::event nano_residual(sycl::queue& q, const NanoResidual& d);

struct NanoRoute {
  int M = 1, E = 512, L = 768, topk = 10;  // topk <= 16, E <= 1024
  const float* y = nullptr;                // [M][ldy] fp32
  int ldy = 0;
  const float* bias = nullptr;             // [E] fp32 router_biases
  float scale = 3.16f;
  float* topk_w = nullptr;                 // [M][topk]
  int32_t* topk_ids = nullptr;             // [M][topk], descending key
  uint16_t* lat = nullptr;                 // [M][L] bf16
  float* scores_out = nullptr;             // optional [M][E] sigmoid scores (tests)
};
sycl::event nano_route(sycl::queue& q, const NanoRoute& d);

struct NanoNorm {
  int M = 1, n = kNanoD;                   // n % 4 == 0, n <= 8192
  const float* xf = nullptr;               // [M][ldx] fp32, or
  const uint16_t* xb = nullptr;            // [M][ldx] bf16
  const float* xf2 = nullptr;              // optional fp32 [M][ldx] added to xf (x = xf + xf2)
  float* sum_out = nullptr;                // optional fp32 [M][ldx]: x (the sum) stored
  int ldx = 0;
  const uint16_t* w = nullptr;             // [n] bf16
  const uint16_t* bias = nullptr;          // [n] bf16: LayerNorm instead of RMSNorm
  uint16_t* out = nullptr;                 // [M][ldo] bf16: columns col0 .. col0 + ncols of the normed row
  int ldo = 0, col0 = 0, ncols = 0;        // ncols 0: all n
  float eps = 1e-5f;
};
sycl::event nano_rmsnorm(sycl::queue& q, const NanoNorm& d);

// Prefill elementwise helpers (n % 8 == 0, 16-byte aligned):
//   nano_relu2_bf16: x = bf16(relu(bf16(16 * tanh(x / 16)))^2) in place on bf16 values (the clamped
//                    ReLU^2 of a bf16 projection output; gemv_mx8's epilogue rounding points)
//   nano_add_f32   : out = a + b
sycl::event nano_relu2_bf16(sycl::queue& q, size_t n, uint16_t* x, float clamp = 16.0f);
sycl::event nano_add_f32(sycl::queue& q, size_t n, const float* a, const float* b, float* out);
// Load time: bf16 [N][K] row major -> MXFP8 (e4m3 [N][K], E8M0 [N][K/32]; per 32 inputs the scale
// 2^ceil(log2(amax / 448)), RNE), the layout of gemv_mx8.
sycl::event nano_nk_bf16_to_mx8(sycl::queue& q, const uint16_t* in, int N, int K, uint8_t* w, uint8_t* s);

}  // namespace crocinfer

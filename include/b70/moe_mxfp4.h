// SPDX-License-Identifier: Apache-2.0
// Decode-sized MXFP4 latent MoE experts (NemoChonk / Mistral 5): y = sum_t w_t * W2[e_t] act(W1[e_t] x)
// for a few tokens, with
//   W1[e]: [I, K] and W2[e]: [K, I] in MXFP4 (OCP: E2M1 values, two per byte with the first element
//          in the low nibble, one E8M0 scale byte per 32 consecutive elements of a row),
//   act(a) = relu(bf16(c * tanh(bf16(a) / c)))^2 rounded to bf16 (the reference's clamped ReLU^2 and
//          its rounding points; c = 16 for Nano).
// K is the expert latent size (768) and I the expert hidden size held by this card (4096 split by
// tensor parallelism: each card holds the same rows of W1 and the same columns of W2 of every expert,
// so the cards' outputs add up). Rows are stored as in the checkpoint: W1[e] row n is K/2 bytes, W2[e]
// row j is I/2 bytes, scales [E, rows, cols/32].
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation; scratch from the
// caller.
#pragma once

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace b70 {

struct MoeMxfp4Shape {
  int M;     // tokens (1..8)
  int K;     // latent size (input of W1, output of W2)
  int I;     // expert hidden size on this card
  int E;     // experts
  int topk;  // experts per token
  float clamp = 16.0f;
};

struct MoeMxfp4Args {
  float* out;              // [M, K] fp32: sum over the token's experts of w_t * y_t (this card's part)
  const uint16_t* x;       // [M, K] bf16
  const uint8_t* w1;       // [E, I, K/2]
  const uint8_t* s1;       // [E, I, K/32] E8M0
  const uint8_t* w2;       // [E, K, I/2]
  const uint8_t* s2;       // [E, K, I/32] E8M0
  const float* topk_w;     // [M, topk]
  const int32_t* topk_ids; // [M, topk]
  float* workspace;        // moe_mxfp4_workspace_bytes()
};

size_t moe_mxfp4_workspace_bytes(const MoeMxfp4Shape& s);
bool moe_mxfp4_supported(const MoeMxfp4Shape& s);

// Three kernels on q (in-order queue): up + act, down, sum over the experts. Returns the last event.
sycl::event moe_mxfp4_decode(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a);

}  // namespace b70

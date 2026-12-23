// SPDX-License-Identifier: Apache-2.0
// MXFP4 MoE experts: y = sum_t w_t * W2[e_t] act(W1[e_t] x), for NemoChonk / Mistral 5's latent MoE
// (clamped ReLU^2) and, with MoeMxfp4Shape::swiglu, for SwiGLU experts (Qwen4 requantized from FP8:
// W1[e] holds 2I rows, the gate rows then the up rows, act = bf16(silu(g) * u) as moe_decode rounds
// it). Decode-sized calls first, prefill further down. With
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
#include <vector>

namespace crocinfer {

struct MoeMxfp4Shape {
  int M;     // tokens (decode: 1..8, prefill: any >= 1)
  int K;     // latent size (input of W1, output of W2)
  int I;     // expert hidden size on this card
  int E;     // experts
  int topk;  // experts per token
  float clamp = 16.0f;
  bool swiglu = false;  // W1[e] is [2I, K]: rows [0, I) gate, [I, 2I) up; act = silu(gate) * up
};

struct MoeMxfp4Args {
  float* out;              // [M, K] fp32: sum over the token's experts of w_t * y_t (this card's part); may be
                           // nullptr with out_bf16
  const uint16_t* x;       // [M, K] bf16
  const uint8_t* w1;       // [E, I, K/2] ([E, 2I, K/2] with swiglu)
  const uint8_t* s1;       // [E, I, K/32] E8M0 ([E, 2I, K/32])
  const uint8_t* w2;       // [E, K, I/2]
  const uint8_t* s2;       // [E, K, I/32] E8M0
  const float* topk_w;     // [M, topk]
  const int32_t* topk_ids; // [M, topk]
  float* workspace;        // moe_mxfp4_workspace_bytes() / moe_mxfp4_prefill_workspace_bytes()
  // Optional bf16 output in place of `out`: out_bf16[m] = bf16(sum + add[m] * add_scale[m]) (add and
  // add_scale optional; moe_decode's gated shared expert).
  uint16_t* out_bf16 = nullptr;
  const float* add = nullptr;        // [M, K] fp32
  const float* add_scale = nullptr;  // [M]
};

size_t moe_mxfp4_workspace_bytes(const MoeMxfp4Shape& s);
bool moe_mxfp4_supported(const MoeMxfp4Shape& s);

// Three kernels on q (in-order queue): up + act, down, sum over the experts. Returns the last event.
sycl::event moe_mxfp4_decode(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a,
                             std::vector<sycl::event>* ev = nullptr);  // ev: each launch (profiling)

// ---- prefill: any M >= 1 ---------------------------------------------------------------------------
// Same weights, inputs, output and rounding points as moe_mxfp4_decode (the activation is a table built
// with decode's expression, so it is bit identical), but the (token, slot) rows are grouped by expert
// and both projections run on DPAS (bf16 x bf16 -> fp32: E2M1 times its E8M0 scale is decoded exactly
// into bf16, x and h are bf16 already), so every expert's weights are read once per pass instead of
// once per token. Only the fp32 summation order inside the two dot products differs from decode; the
// per-token sum over the experts runs in slot order exactly as decode's. Deterministic, and a row's
// result does not depend on the other rows (M, chunking and routing of other tokens do not change it).
//
// Tokens are processed in passes of at most `chunk` tokens (0: kMoeMxfp4PrefillChunk); every pass
// reads the touched experts' weights once. The workspace scales with min(M, chunk): 7 KB per
// (token, slot) row (h, and the per-slot outputs sharing memory with the grouped x), 147 MB at the
// default chunk, 294 MB at chunk 4096 (one pass up to M = 4096: 4.0 instead of 5.4 ms there). Pass the
// same chunk to both calls; a workspace sized for some M serves every smaller M.
// Shape: K and I multiples of 256, E <= 4096, 1 <= topk <= E. Pointers: weights, x, out and workspace
// 64-byte aligned.
constexpr int kMoeMxfp4PrefillChunk = 2048;
bool moe_mxfp4_prefill_supported(const MoeMxfp4Shape& s);
size_t moe_mxfp4_prefill_workspace_bytes(const MoeMxfp4Shape& s, int chunk = 0);
// Kernels on q (in-order queue): activation table, then per pass hist, scan, scatter (the plan), gather,
// up, down, sum.
// Returns the last event; ev (optional) receives every launch's event.
sycl::event moe_mxfp4_prefill(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a, int chunk = 0,
                              std::vector<sycl::event>* ev = nullptr);

}  // namespace crocinfer

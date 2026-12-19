// SPDX-License-Identifier: Apache-2.0
// MoE block glue around moe_decode for one rank (Qwen3NextSparseMoeBlock / Qwen4 at TP = 2):
//
//   router  : logits = bf16(x @ Wr^T)            Wr [E][K] bf16, replicated on both ranks
//             p = softmax(logits) in fp32, top-k (ties: lower expert id), w = p / sum(top-k p)
//             (norm_topk_prob), w rounded to bf16; handed to moe_decode as fp32 + int32 ids
//   shared  : a = bf16(bf16(silu(bf16(x @ Wg^T))) * bf16(x @ Wu^T))    this rank's Is rows of gate / up
//             gate = bf16(sigmoid(bf16(x @ wsg)))                     shared_expert_gate, replicated
//             shared[m, :] = gate[m] * (a @ Wd^T)  fp32 partial       this rank's Is columns of down
//   The caller passes `shared` to moe_decode (MoeDecodeArgs::add), whose sum kernel adds it to the
//   routed experts, so the rank's MoE output is one bf16 row-parallel partial for the all-reduce.
//
// Weights in load-time layout (the loader concatenates; nothing is transposed):
//   wcat  [E + 2 * Is + 1][K] bf16 = mlp.gate.weight | shared gate_proj rows of the rank |
//                                    shared up_proj rows of the rank | shared_expert_gate.weight
//   wdown [H][Is] bf16             = shared down_proj columns of the rank, made contiguous
//
// Kernels: gemv_bf16 over wcat, a route kernel (one work-group per token), gemv_bf16 over wdown
// with the gate as a per-token row scale.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace crocinfer {

struct MoeGlueShape {
  int M = 1;      // tokens 1..8
  int K = 2048;   // hidden size
  int E = 256;    // routed experts (the router is replicated: all E logits on every rank)
  int topk = 8;   // 1..8
  int Is = 256;   // shared expert intermediate on this rank
  int H = 2048;   // output hidden size (shared down rows)
};

struct MoeGlueArgs {
  const uint16_t* x;  int ldx;  // [M][ldx] bf16 MoE block input
  const uint16_t* wcat;         // [E + 2 * Is + 1][K] bf16
  const uint16_t* wdown;        // [H][Is] bf16
  float* topk_w;                // [M][topk] out (bf16-rounded values)
  int32_t* topk_ids;            // [M][topk] out, descending weight
  float* shared;                // [M][H] fp32 out: gated shared expert partial
  void* workspace;              // moe_glue_workspace_bytes()
  float* logits_out = nullptr;  // optional [M][E]: the bf16-rounded router logits (tests)
  float* sgate_out = nullptr;   // optional [M]: the bf16-rounded sigmoid gate (tests)
};

size_t moe_glue_workspace_bytes(const MoeGlueShape& s);
bool moe_glue_supported(const MoeGlueShape& s);
// Enqueues three kernels on q (in-order queue expected). Returns the last event.
sycl::event moe_glue(sycl::queue& q, const MoeGlueShape& s, const MoeGlueArgs& a,
                     sycl::event* ev_parts = nullptr /* optional [3] per-kernel events */);

// The route kernel alone, for callers that produce the GEMV outputs themselves (e.g. on KN / FP8
// weights): y [M][ldy] fp32 holds bf16-rounded values, router logits in columns 0 .. E-1, the shared
// gate / up projections at off_gate / off_up (Is each) and the shared_expert_gate logit at
// off_sgate. Writes topk_w / topk_ids, act [M][Is] bf16 = bf16(bf16(silu(gate)) * up) and
// sgate [M] = bf16(sigmoid(logit)). The shared down projection and the gate product are the
// caller's (moe_decode's add / add_scale do the latter).
struct MoeRouteArgs {
  const float* y;
  int ldy, off_gate, off_up, off_sgate;
  float* topk_w;
  int32_t* topk_ids;
  uint16_t* act;
  float* sgate;
  float* logits_out = nullptr;
};
sycl::event moe_route(sycl::queue& q, const MoeGlueShape& s, const MoeRouteArgs& a);
}  // namespace crocinfer

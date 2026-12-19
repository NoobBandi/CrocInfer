// SPDX-License-Identifier: Apache-2.0
// Decode-sized block-FP8 MoE (a few tokens), ported from the Triton kernels in qwen4-xpu.
//
// Core-layer contract (every kernel in this repo follows it): raw device pointers, shapes and a
// sycl::queue; no allocation, no framework types. Scratch memory comes from the caller.
#pragma once

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace crocinfer {

struct MoeDecodeShape {
  int M;     // tokens (1..8)
  int K;     // hidden size (input of gate/up)
  int N2;    // 2 * intermediate per card (gate | up)
  int H;     // hidden size (output of down)
  int E;     // experts held by this card
  int topk;  // experts per token
};

struct MoeDecodeArgs {
  uint16_t* out;          // [M, H] bf16
  const void* x;          // [M, K] bf16, or fp8 e4m3 when x_scale != nullptr
  const float* x_scale;   // [M, K/128] or nullptr
  const uint8_t* w13;     // [E, K, N2] fp8 e4m3
  const float* s13;       // [E, K/128, N2/128]
  const uint8_t* w2;      // [E, N2/2, H] fp8 e4m3
  const float* s2;        // [E, N2/256, H/128]
  const float* topk_w;    // [M, topk]
  const int32_t* topk_ids;// [M, topk]
  float* workspace;       // moe_decode_workspace_bytes()
  const float* add = nullptr;  // optional [M, H] fp32 added before the bf16 store (gated shared expert)
  const float* add_scale = nullptr;  // optional [M]: add row m is multiplied by add_scale[m] first
};

// Bytes of scratch moe_decode needs for this shape.
size_t moe_decode_workspace_bytes(const MoeDecodeShape& s);

// True when the shape is one the kernels support (sizes multiples of their tiles).
bool moe_decode_supported(const MoeDecodeShape& s);

// Enqueues the three kernels on q (in-order queue expected). Returns the last event.
sycl::event moe_decode(sycl::queue& q, const MoeDecodeShape& s, const MoeDecodeArgs& a,
                       sycl::event* ev_parts = nullptr /* optional [3] per-kernel events */);

// Expert-deduplicated variant for verify batches (M = 2..8; 8 tokens x top-8 hit ~30 distinct
// experts): a plan kernel lists the distinct experts, then each distinct expert's weights are read
// once and multiplied with every token routed to it. Same arguments and results (bit-identical) as
// moe_decode; four kernels (plan, gate_up, down, sum). M * topk <= 64.
size_t moe_decode_dedup_workspace_bytes(const MoeDecodeShape& s);
sycl::event moe_decode_dedup(sycl::queue& q, const MoeDecodeShape& s, const MoeDecodeArgs& a,
                             sycl::event* ev_parts = nullptr /* optional [4] */);

}  // namespace crocinfer

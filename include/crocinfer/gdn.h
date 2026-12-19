// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet mixer core for one rank (Qwen3.5 / Qwen4 linear attention), everything between
// the in_proj GEMVs and out_proj, in one kernel:
//
//   conv   : causal depthwise conv1d (k = 4, no bias) over the in_proj_qkv channels with a rolling
//            state of the last 3 inputs, then silu (bf16 like the reference)
//   q, k   : l2-normalised per key head (eps 1e-6 inside the rsqrt), q also / sqrt(128)
//   beta   : sigmoid(b) (bf16), g = -exp(A_log) * softplus(a + dt_bias) (fp32)
//   rule   : S_t = exp(g_t) S_{t-1} + k_t d_t^T,  d_t = beta_t (v_t - exp(g_t) S_{t-1}^T k_t),
//            o_t = S_t^T q_t, fp32 state; value head h reads key head h / (Hv / Hk)
//            (repeat_interleave in the reference)
//   norm   : y = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z))  per value head
//            (o rounded to bf16 first, output_gate_type "sigmoid")
//
// Per rank at TP = 2 for Qwen4-35B-A3B: Hk = 8 key heads, Hv = 16 value heads, head dims 128,
// conv channels 4096 = q (Hk*128) | k (Hk*128) | v (Hv*128), i.e. the rank's rows of each of the
// three parts of in_proj_qkv, in that order.
//
// Work split: one work-group per (key head, column slice of VC = 128 / NS value columns), covering
// those columns of both value heads that read the key head. The group keeps its 2 x 128 x VC slice
// of the state in registers for the whole call and walks the T tokens in chunks of 8: per chunk it
// forms S^T k_t and S^T q_t for all tokens in one pass, solves the small per-column triangular
// recurrence for d_t and o_t (WY form with the chunk's Gram matrices k_i.k_t, k_i.q_t and
// cumulative decays), then advances the state token by token. Decode (T <= 8) is a single chunk:
// the state is read once and written once.
// One cross-group step per key head, by last-arriver counter (no spinning): the last of its NS
// groups writes the key head's new q / k conv state (all groups have read the old one by then)
// and applies the gated RMSNorm of both value heads.
//
// State layout (ours): state[h][v][k] fp32, i.e. the reference's [h][k][v] transposed.
// Conv state layout: conv_state[j][c] bf16, j = 0 oldest of the last 3 inputs.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace crocinfer {

struct GdnShape {
  int T;        // tokens in this call (1..8 decode / verify; any count for prefill)
  int Hk = 8;   // key heads on this rank
  int Hv = 16;  // value heads on this rank (2 * Hk)
  int NS = 8;   // work-groups per key head: 2, 4, 8 or 16 (VC = 128 / NS columns of each value head)
  float eps = 1e-6f;  // gated RMSNorm epsilon (config rms_norm_eps)
};

struct GdnArgs {
  const uint16_t* qkv;  int ld_qkv;  // [T][ld] bf16: in_proj_qkv output, channels q | k | v
  const uint16_t* z;    int ld_z;    // [T][ld] bf16: in_proj_z output, Hv*128
  const uint16_t* a;    int ld_a;    // [T][ld] bf16: in_proj_a output, Hv
  const uint16_t* b;    int ld_b;    // [T][ld] bf16: in_proj_b output, Hv
  const uint16_t* conv_w;     // [C][4] bf16 (conv1d.weight squeezed, this rank's channels)
  const uint16_t* A_log;      // [Hv] bf16
  const uint16_t* dt_bias;    // [Hv] bf16
  const uint16_t* norm_w;     // [128] bf16
  uint16_t* conv_state;       // [3][C] bf16, read and updated in place
  float* state;               // [Hv][128 v][128 k] fp32, read and updated in place
  uint16_t* out;  int ld_out; // [T][ld] bf16: out_proj input, Hv*128
  // Optional (T <= 8, speculative verify): the state and conv state after every token t, so the
  // runtime can roll back to any accepted prefix without recomputation.
  float* state_all = nullptr;          // [T][Hv][128][128]
  uint16_t* conv_state_all = nullptr;  // [T][3][C]
  // gdn_workspace_bytes(): counters first (gdn_counter_bytes(), zero them once after allocation;
  // they reset themselves), then per-token head outputs and norm partials (grows with T: 8.2 KiB
  // per token at Hv = 16). A workspace sized for the largest T serves every smaller call.
  void* workspace;
  uint64_t* debug_ts = nullptr;  // instrumentation: [Hk * NS][16] phase clocks of each work-group
};

int gdn_channels(const GdnShape& s);  // C = 2 * Hk * 128 + Hv * 128
bool gdn_supported(const GdnShape& s);
size_t gdn_workspace_bytes(const GdnShape& s);
size_t gdn_counter_bytes(const GdnShape& s);  // leading part of the workspace to zero once

sycl::event gdn_forward(sycl::queue& q, const GdnShape& s, const GdnArgs& a);

// Decode path for T = 1..8 (decode and speculative verify), same math as gdn_forward with the
// recurrence stepped token by token (at T = 1 the two differ only in rounding order), in three
// kernels with far more parallelism for the state pass:
//   prep  : one work-group per key head (512 lanes = its q | k | 2 x v channels), tokens in order:
//           conv + silu, rolling conv state, l2 factors, k.q, g, beta -> workspace
//   state : LPC lanes per state column (Hv * 128 columns), each lane 128 / LPC k values in
//           registers for all T tokens: S^T k, S^T q (sub-group sums), d, o, the update; the state
//           is read once and written once
//   norm  : one work-group per (token, value head): gated RMSNorm of o -> out
// state_all / conv_state_all (optional) receive the states after tokens 0 .. T-2 only (after the
// last token the live state is the snapshot). `workspace` must hold gdn_decode_workspace_bytes(s)
// (grows with T); s.NS is ignored.
size_t gdn_decode_workspace_bytes(const GdnShape& s);
sycl::event gdn_decode(sycl::queue& q, const GdnShape& s, const GdnArgs& a, int lpc = 8);

}  // namespace crocinfer

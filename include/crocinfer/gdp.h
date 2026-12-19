// SPDX-License-Identifier: Apache-2.0
// Gated DeltaProduct mixer core of NemoChonk-Nano / Mistral 5 Nano (docs/NANO_ARCH.md section 5) for
// one tensor-parallel rank: everything between the input GEMV (qkv | gate | a | bl) and wo.
//
//   conv : causal depthwise conv1d (k = 4, no bias) over the rank's q | k | v channels with a rolling
//          state of the last 3 pre-conv rows, then silu
//   q, k : l2-normalised per head (q) and per head and Householder step (k), eps 1e-6 inside the
//          sqrt; q also * 128^-0.5
//   g    : -exp(A_log) * softplus(a + dt_bias) (softplus threshold 20), beta_j = sigmoid(bl_j)
//   rule : per token, S = e^g S, then for j = 0, 1, 2: S += beta_j (v_j - S k_j) k_j^T; o = S q
//   norm : z = o * silu(gate); y = z * rsqrt(mean_64(z^2) + eps) * o_norm       (per head of 64)
// fp32 throughout (the reference keeps fp32 activations); only y is rounded, to bf16.
//
// Shapes: dk = 128, dv = 64, 3 Householder steps, H heads on this rank (12 at TP = 2 of Nano's 24;
// any H >= 1 works, e.g. 24 for the whole layer on one card).
//
// Layouts (rank-local; at TP = 2 rank r owns heads 12 r .. 12 r + 11 of every part):
//   qkv    [T][ld_qkv] bf16, C = 704 H channels: q (H x 128) | k (H x 3 x 128) | v (H x 3 x 64), each
//          part head-major, i.e. the rank's rows of wq | wk | wv in checkpoint order
//   gate   [T][ld_gate] bf16, H x 64 (wo_gate rows)
//   a      [T][ld_a] bf16, H (w_decay rows)
//   bl     [T][ld_bl] bf16, H x 3, head-major then step (w_beta rows)
//   conv_w [C][4] bf16, oldest tap first: [q_conv1d; k_conv1d; v_conv1d] rows of the rank's channels
//   A_log, dt_bias [H] bf16; o_norm [H x 64] bf16
//   state      [H][64 v][128 k] fp32 (vLLM's / the reference's layout), read and updated in place
//   conv_state [3][C] bf16, the last 3 pre-conv rows, oldest first, read and updated in place
//   y      [T][ld_y] bf16, H x 64 (wo input)
// qkv, gate, y and their leading dimensions must allow 16-byte accesses: pointers 16-byte aligned,
// ld multiples of 8 elements. a, bl and the weights have no alignment requirement beyond 2 bytes
// (conv_w: 16 bytes).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue (in order or not: every kernel
// of a call depends on the previous one); no allocation inside; scratch from the caller.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace crocinfer {

constexpr int kGdpDk = 128;
constexpr int kGdpDv = 64;
constexpr int kGdpSteps = 3;

struct GdpShape {
  int T;            // tokens in this call
  int H = 12;       // heads on this rank
  float eps = 1e-5f;  // gated RMSNorm epsilon (norm_eps)
};

struct GdpArgs {
  const uint16_t* qkv;  int ld_qkv;
  const uint16_t* gate; int ld_gate;
  const uint16_t* a;    int ld_a;
  const uint16_t* bl;   int ld_bl;
  const uint16_t* conv_w;
  const uint16_t* A_log;
  const uint16_t* dt_bias;
  const uint16_t* o_norm;
  float* state;          // [H][64][128] fp32, in place
  uint16_t* conv_state;  // [3][C] bf16, in place
  uint16_t* y;  int ld_y;
  // Decode only (T <= 8, speculative verify), optional: the state and conv state after token t for
  // t = 0 .. T-2 (after the last token the live state is the snapshot), so the runtime can roll back
  // to any accepted prefix. Room for at least T - 1 entries.
  float* state_all = nullptr;          // [T-1][H][64][128]
  uint16_t* conv_state_all = nullptr;  // [T-1][3][C]
  void* workspace = nullptr;           // prefill only: gdp_prefill_workspace_bytes()
};

inline int gdp_channels(int H) { return H * (kGdpDk + kGdpSteps * kGdpDk + kGdpSteps * kGdpDv); }

// Decode / verify, T = 1..8: one kernel, one work-group per head that holds the head's state in
// registers (read once, written once), steps the tokens in order (the three Householder steps of a
// token in WY form: one reduction per token) and applies the gated norm. No workspace.
constexpr int kGdpMaxDecodeT = 8;
bool gdp_decode_supported(const GdpShape& s);
sycl::event gdp_decode(sycl::queue& q, const GdpShape& s, const GdpArgs& a);

// Prefill, any T >= 1, continuing from the incoming state and conv state: the chunked WY / UT form
// over the 3T expanded steps (16-token chunks of 48 steps) in passes of up to 1024 tokens, three
// kernels per pass (intra-chunk, state scan, gated norm). state_all / conv_state_all are ignored.
// The workspace size does not grow past T = 1024.
size_t gdp_prefill_workspace_bytes(const GdpShape& s);
sycl::event gdp_prefill(sycl::queue& q, const GdpShape& s, const GdpArgs& a);

}  // namespace crocinfer

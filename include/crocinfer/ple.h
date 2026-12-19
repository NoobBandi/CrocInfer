// SPDX-License-Identifier: Apache-2.0
// Per-Layer Embedding of Qwen4-Exp (Qwen4ExpTextPLELayer, only decoder layer index 1 in the 35B-A3B
// checkpoint), decode path for M = 1..8 tokens of one sequence (prefill: chunks of 8 in order).
// HF math, bf16 rounding at every tensor op:
//   n-gram ids: history = [last 2 token ids | new ids]; shifted_s(p) = history[p - s], replaced by
//     eos when an eos lies in history[p - s + 1 .. p - 1] (segment-aware); for n-gram order n (2, 3)
//     mixed = XOR_{s < n} shifted_s * mult[s] (uint64), id = mixed % prime_h + offset_h for its 8
//     heads (primes: the (g+1)-th prime >= ngram_vocab_size_base for global head g)
//   emb  = concat_h table[id_h] (FP8 e4m3 rows of 128, one global scale)  -> [2048]
//   key  = key_proj(emb) [8192], value = value_proj(emb) [2048]
//   kn = norm_key(key), qn = norm_query(h) (grouped RMSNorms over 4 x 2048)
//   g_s = sum_j(kn_s * qn_s) / sqrt(2048); g = sign(g) sqrt(max(|g|, 1e-6)); gv_s = sigmoid(g_s) value
//   out  = gv + silu(conv1d_k4_dil3(norm_conv(gv)))     depthwise, causal, state = last 9 inputs
//   h'   = h + out
// The FP8 table is ~20.5 GB. ple_forward's gather kernel reads it from wherever the pointer lives
// (host USM over PCIe in the tests); the engine instead gathers on the host (ple_gather_host) and
// runs ple_apply, because a host-USM allocation of that size bound into the GPU VMs stalled decode
// steps for 10-14 s now and then.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace crocinfer {

constexpr int kPleHeads = 16;    // (ngram_size - 1) * heads_per_ngram
constexpr int kPleHeadDim = 128; // ple_embed_dim / heads
constexpr int kPleDim = 2048;
constexpr int kPleConvState = 9; // (kernel 4 - 1) * dilation 3

struct PleHashParams {
  uint64_t mult[3] = {};
  uint64_t mod[kPleHeads] = {};   // prime per head
  uint64_t off[kPleHeads] = {};   // row offset per head
  int32_t eos = 0;
  int64_t rows = 0;               // padded table rows
};

// Same derivation as HF (_build_layer_multipliers, _find_nth_prime_after, padding to the divisor).
PleHashParams ple_hash_params(int64_t vocab_size, int64_t ngram_vocab_size_base, int64_t divisor, int64_t seed,
                              int ple_layer_index, int32_t eos_token_id);
// Host reference of the n-gram ids for tokens with the 2-token context ctx (used by tests).
void ple_ngram_ids_host(const PleHashParams& p, const int32_t ctx[2], const int32_t* tokens, int M, int64_t* ids);

// Host-side hash + gather (the table stays in ordinary host memory, never mapped into the GPU):
// n-gram ids of tokens [M] (any M) after the context ctx, rows dequantised exactly as ple_forward's gather
// (bf16(e4m3 * scale)) into emb [M][2048]; ctx advances to the last two of [ctx | tokens]. Upload
// emb to PleScratch::emb and run ple_apply.
void ple_gather_host(const PleHashParams& p, const uint8_t* table, float scale, int32_t ctx[2], const int32_t* tokens,
                     int M, uint16_t* emb);

struct PleWeights {
  const uint8_t* table = nullptr;     // [rows][128] e4m3, host USM (or device); nullptr: ids only
                                      // (ple_forward then stops after the hash, for checks)
  float scale = 1.0f;                 // weight_scale
  const uint16_t* key_proj = nullptr;   // [8192, 2048]
  const uint16_t* value_proj = nullptr; // [2048, 2048]
  const uint16_t* norm_key = nullptr;   // [8192]
  const uint16_t* norm_query = nullptr; // [8192]
  const uint16_t* norm_conv = nullptr;  // [8192]
  const uint16_t* conv_w = nullptr;     // [8192, 1, 4]
};

struct PleState {
  int32_t* ctx = nullptr;   // [2] previous two token ids; start of a sequence: {eos, eos}
  uint16_t* conv = nullptr; // [9][8192] bf16 previous norm_conv inputs; start: zeros
};

struct PleScratch {
  int32_t* ids = nullptr;      // [8][16] n-gram row ids (out, for checks)
  int32_t* ctx_next = nullptr; // [2]
  uint16_t* emb = nullptr;     // [8][2048]
  uint16_t* kv = nullptr;      // [8][8192 + 2048] key | value
  uint16_t* gv = nullptr;      // [8][8192]
  uint16_t* gvn = nullptr;     // [8][8192]
  float* part = nullptr;       // ple_part_floats()
  uint32_t* counters = nullptr;// ple_counter_words(), zeroed once
};
size_t ple_part_floats();
size_t ple_counter_words();

// h [M, 8192] (the hyper-connection stream entering the layer) is updated in place; tokens [M] device.
// With w.table == nullptr only the hash runs (s.ids, s.ctx_next) and nothing else is touched.
sycl::event ple_forward(sycl::queue& q, int M, const int32_t* tokens, uint16_t* h, const PleWeights& w,
                        const PleHashParams& hp, PleState& st, PleScratch& s, float eps = 1e-6f,
                        std::vector<sycl::event>* ev = nullptr);

// Everything after the gather, from the embedding already in s.emb [M, 2048] (ple_forward = hash +
// gather + ple_apply). commit_ctx copies s.ctx_next (written by the hash) into st.ctx at the end.
sycl::event ple_apply(sycl::queue& q, int M, uint16_t* h, const PleWeights& w, PleState& st, PleScratch& s,
                      bool commit_ctx, float eps = 1e-6f, std::vector<sycl::event>* ev = nullptr);

// Prefill: ple_apply for M > 9 tokens at once, with emb / kv / gv / gvn of s sized for M rows. The
// key | value projections run as one bf16 DPAS GEMM on kv_kn [2048][8192 + 2048], a KN copy of
// key_proj | value_proj that ple_kv_kn writes once; the gate is ple_apply's; the conv runs on every
// token in parallel (same sums, same order). The device context (st.ctx) is not touched.
sycl::event ple_kv_kn(sycl::queue& q, const PleWeights& w, uint16_t* kv_kn);
std::string ple_prefill_check(int M, const uint16_t* kv_kn, const PleScratch& s);  // "" or the reason
sycl::event ple_apply_prefill(sycl::queue& q, int M, uint16_t* h, const PleWeights& w, const uint16_t* kv_kn,
                              PleState& st, const PleScratch& s, float eps = 1e-6f,
                              std::vector<sycl::event>* ev = nullptr);

}  // namespace crocinfer

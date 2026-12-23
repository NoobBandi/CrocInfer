// SPDX-License-Identifier: Apache-2.0
// Full (gated) attention of Qwen4-Exp for one KV head: 8 query heads sharing it, head 256, single
// sequence (one call per KV head: one per rank at TP = 2, two on one card; ldo places each head
// group's output in the o_proj input row). HF math (Qwen3_5Attention + Qwen4ExpTextAttention):
//   q_proj output per head is [q (256) | gate (256)]; q = q_norm(q), k = k_norm(k_proj) (zero-centred
//   RMSNorm over the head), partial RoPE on the first 64 dims (rotate_half / NeoX pairing i <-> i+32),
//   out = softmax(q k^T / 16) v over the visible (or QSA-selected) keys, then out * sigmoid(gate) -> o_proj.
// RoPE: Qwen4 uses interleaved mrope [11, 11, 10] with theta 1e7; for text all three position ids
// are equal and the interleave picks the same frequency index from each section, so it reduces to
// plain RoPE over 32 frequencies (checked against HF: equal tensors). cos / sin are bf16 (HF casts
// them to the activation dtype) and the rotation rounds every product and the sum to bf16.
//
// KV cache layout (per layer, per rank): K and V are two separate bf16 arrays [capacity][256], row t
// = token position t (K after k_norm and RoPE, V raw). Positions come from a device array pos[M], so
// every kernel here can be replayed in a graph while the sequence grows.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace crocinfer {

constexpr int kHeadDim = 256;
constexpr int kRopeDim = 64;   // 25% of 256; the indexer ropes the first 64 of its 128 too
constexpr int kQPerKv = 8;     // query heads per KV head (one rank)

// Host-built table [positions][64] bf16: cos of the 32 frequencies, then their sin. Frequencies as HF:
// inv_freq = 1 / theta^(2i/64) in fp32, freq = float(pos) * inv_freq in fp32, cos/sin rounded to bf16.
std::vector<uint16_t> rope_table_bf16(int positions, double theta = 1e7);
// Rows of the same table for multimodal positions (Qwen4's interleaved M-RoPE, mrope_section
// [11, 11, 10]): row i takes frequency j from the h position when j % 3 == 1 (j < 33), from w when
// j % 3 == 2 (j < 30), else from t. thw[i] = {t, h, w}; a text position p is {p, p, p} and gives the
// row rope_table_bf16 has for p.
std::vector<uint16_t> rope_rows_bf16(const int32_t (*thw)[3], int count, double theta = 1e7);

struct AttnPrepDesc {
  int M = 1;
  const int32_t* pos = nullptr;   // [M] device, token positions
  const uint16_t* qg = nullptr;   // [M, ldqg] bf16: q_proj output, per head [q 256 | gate 256]
  int ldqg = 0;                   // >= 8 * 512
  const uint16_t* k = nullptr;    // [M, ldk] bf16 k_proj output (one kv head)
  int ldk = 0;
  const uint16_t* v = nullptr;    // [M, ldv] bf16 v_proj output
  int ldv = 0;
  const uint16_t* q_norm_w = nullptr;  // [256]
  const uint16_t* k_norm_w = nullptr;  // [256]
  const uint16_t* rope = nullptr;      // rope_table_bf16 on the device
  uint16_t* q_out = nullptr;      // [M, 8, 256] bf16 normed + roped queries
  uint16_t* k_cache = nullptr;    // [capacity, 256]
  uint16_t* v_cache = nullptr;    // [capacity, 256]
  float eps = 1e-6f;
};
sycl::event attn_prep(sycl::queue& q, const AttnPrepDesc& d);

// QSA selection for every query (see qsa.h): count[m] complete blocks of 4 tokens in blocks[m, :],
// plus the incomplete tail [4 * ((pos[m] + 1) / 4), pos[m]] that is always attended.
struct AttnSelection {
  const int32_t* blocks = nullptr;  // [M, ld]
  const int32_t* count = nullptr;   // [M]
  int ld = 0;
};

struct AttnDesc {
  int M = 1;
  const int32_t* pos = nullptr;       // [M] device
  const uint16_t* q = nullptr;        // [M, 8, 256] from attn_prep
  const uint16_t* gate = nullptr;     // gate of head h of token m at gate[m * ldg + h * 512] (the qg buffer + 256)
  int ldg = 0;
  const uint16_t* k_cache = nullptr;
  const uint16_t* v_cache = nullptr;
  const AttnSelection* sel = nullptr; // nullptr: dense causal attention over [0, pos[m]]
  uint16_t* out = nullptr;            // [M, ldo] bf16, gated: input of o_proj (8 * 256 per row)
  int ldo = 0;                        // out row stride in elements; 0: 8 * 256 (dense rows)
  int parts = 32;                     // key-range splits per query (split-K); >= 1
  float* scratch = nullptr;           // attn_scratch_floats(M, parts)
  uint32_t* counters = nullptr;       // attn_counter_words(M), zeroed once (self-resetting)
  // Round the probabilities to bf16 before P V while the softmax sum stays fp32, as the oracle's
  // torch CPU flash attention does for bf16 inputs (per tile max here, so not bit-identical).
  // false: fp32 probabilities throughout.
  bool bf16_probs = true;
};
size_t attn_scratch_floats(int M, int parts);
size_t attn_counter_words(int M);
// One kernel: split-K attention; the last work-group of each query merges the parts and applies
// the output gate. ev (optional) gets the event.
sycl::event attention(sycl::queue& q, const AttnDesc& d, std::vector<sycl::event>* ev = nullptr);

// Prefill: the rows of one chunk at consecutive positions pos0 .. pos0 + M - 1, their K / V already
// in the cache (attn_prep). Same math as attention() on DPAS, one thread per row. Rows with more
// than 512 complete blocks of 4 keys attend to the blocks set in their QSA bitmap (qsa_prefill) and
// the tail; the others attend causally to every key.
struct AttnPrefillDesc {
  int M = 0;
  int pos0 = 0;
  const uint16_t* q = nullptr;        // [M, 8, 256] from attn_prep (64-byte aligned)
  const uint16_t* gate = nullptr;     // as AttnDesc
  int ldg = 0;
  const uint16_t* k_cache = nullptr;  // 64-byte aligned
  const uint16_t* v_cache = nullptr;
  const uint32_t* bitmap = nullptr;   // qsa_prefill's bitmaps; needed once pos0 + M > 2051
  int bitmap_ld = 0;                  // words per row: qsa_bitmap_ld(capacity)
  uint16_t* out = nullptr;            // [M, ldo], 8 * 256 per row
  int ldo = 0;                        // as AttnDesc
};
const char* attention_prefill_check(const AttnPrefillDesc& d);
sycl::event attention_prefill(sycl::queue& q, const AttnPrefillDesc& d);

}  // namespace crocinfer

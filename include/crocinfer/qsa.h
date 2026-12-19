// SPDX-License-Identifier: Apache-2.0
// QSA token indexer of Qwen4-Exp (Qwen4ExpTextQSAIndexer) for decode: M = 1..8 query tokens of one
// sequence, replicated on both ranks (deterministic, so both pick the same tokens). HF math:
//   index_qk_proj(h) -> q [4 heads x 128] | raw key [128]
//   q = rope(q_layernorm(q)) at the token position (first 64 dims, same RoPE as the attention)
//   raw keys are cached; for every complete block of 4 tokens:
//     pooled = rope(k_layernorm(bf16(mean_fp32(raw keys of the block)))) at the block's first position
//   score[b] = sum_h relu(q_h . pooled[b]) / sqrt(128)                       (fp32)
//   query at position p sees nb = (p + 1) / 4 complete blocks; it selects top min(512, nb) blocks
//   plus the incomplete tail [4 nb, p]. With nb <= 512 (p < 2051) every block is selected.
//
// Engine design:
// - pooled block keys are kept in a cache and computed once, by the score kernel of the step in
//   which the block completes (from the raw-key cache that qsa_prep just appended to);
// - top-k runs on the device: a radix select over the fp32 score bits (scores are >= 0, so the bits
//   order like the values) in three histogram passes (11, 11, 10 bits; per-work-group SLM
//   histograms, global merge, the last arriving work-group picks the digit), then one work-group
//   per query writes the selected block ids in increasing order. Ties at the threshold go to the
//   lowest block ids (torch.topk leaves the tie order unspecified). No host synchronisation; all
//   lengths come from pos[] on the device and the launch geometry is fixed, so a graph can replay it.
// - the selection feeds crocinfer::attention through AttnSelection {blocks, count}.
//
// Layouts: raw keys bf16 [capacity][128] (row = position); pooled bf16 [capacity / 4][128]
// (row = block). capacity <= 262144 (65536 blocks).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace crocinfer {

constexpr int kQsaHeads = 4;
constexpr int kQsaDim = 128;
constexpr int kQsaRatio = 4;
constexpr int kQsaTopBlocks = 512;  // indexer_budget 2048 / compress ratio 4
constexpr int kQsaMaxCapacity = 262144;

struct QsaScratch {
  uint16_t* q = nullptr;         // [8][4][128] bf16
  float* scores = nullptr;       // [8][capacity / 4]
  uint32_t* hist = nullptr;      // qsa_hist_words(): zero once (self-cleaning)
  int32_t* state = nullptr;      // [8][4]
  uint32_t* counters = nullptr;  // qsa_counter_words(): zero once (self-resetting)
};
size_t qsa_hist_words();
size_t qsa_counter_words();

struct QsaDesc {
  int M = 1;                      // 1..8, positions consecutive and increasing
  const int32_t* pos = nullptr;   // [M] device
  const uint16_t* qk = nullptr;   // [M, ldqk] bf16 index_qk_proj output: 4 x 128 q, then the 128 key
  int ldqk = 0;
  const uint16_t* q_norm_w = nullptr;  // q_layernorm [128]
  const uint16_t* k_norm_w = nullptr;  // k_layernorm [128]
  const uint16_t* rope = nullptr;      // rope_table_bf16 (attention.h) on the device
  uint16_t* keys = nullptr;       // raw key cache [capacity][128]
  uint16_t* pooled = nullptr;     // pooled block-key cache [capacity / 4][128]
  int capacity = 0;
  QsaScratch s;
  int32_t* sel_blocks = nullptr;  // [M, sel_ld] out: selected block ids, increasing
  int sel_ld = kQsaTopBlocks;
  int32_t* sel_count = nullptr;   // [M] out
  float eps = 1e-6f;
  bool force_scores = false;      // checks only: score every visible block even when nb <= 512
};

const char* qsa_check(const QsaDesc& d);
// prep, score (+ pooling of the blocks completed in this step), 3 histogram passes, select.
sycl::event qsa_select(sycl::queue& q, const QsaDesc& d, std::vector<sycl::event>* ev = nullptr);

// Prefill: the rows of one chunk at consecutive positions pos0 .. pos0 + M - 1 (any M). Same math as
// qsa_select, batched: prep of every row, the pooled keys of the blocks the chunk completes, and for
// every row with more than 512 visible blocks its top-512 as a bitmap: bit b % 32 of word
// bitmap[m * qsa_bitmap_ld(capacity) + b / 32] is set iff block b is selected (words 0 .. pos / 128 of the
// row are written; bits of blocks past the row's complete blocks are zero). Rows with at most 512
// visible blocks select everything and have no bitmap (attention_prefill attends causally). Scores
// are formed kQsaPrefillRows rows at a time.
constexpr int kQsaPrefillRows = 128;
struct QsaPrefillDesc {
  int M = 0;
  int pos0 = 0;                   // host copy of the first position
  const int32_t* pos = nullptr;   // [M] device: pos0 + m
  const uint16_t* qk = nullptr;   // [M, ldqk] index_qk_proj output
  int ldqk = 0;
  const uint16_t* q_norm_w = nullptr;
  const uint16_t* k_norm_w = nullptr;
  const uint16_t* rope = nullptr;
  uint16_t* keys = nullptr;       // raw key cache [capacity][128]
  uint16_t* pooled = nullptr;     // pooled block-key cache [capacity / 4][128]
  int capacity = 0;
  uint16_t* q = nullptr;          // scratch [M][4][128]
  float* scores = nullptr;        // scratch qsa_prefill_score_floats(capacity)
  uint32_t* bitmap = nullptr;     // out qsa_bitmap_words(M, capacity)
  bool select = true;             // false: only the caches (raw keys, pooled blocks)
  float eps = 1e-6f;
};
inline int qsa_bitmap_ld(int capacity) { return (capacity + 127) / 128; }  // words per row
size_t qsa_bitmap_words(int M, int capacity);
size_t qsa_prefill_score_floats(int capacity);
const char* qsa_prefill_check(const QsaPrefillDesc& d);
sycl::event qsa_prefill(sycl::queue& q, const QsaPrefillDesc& d);

}  // namespace crocinfer

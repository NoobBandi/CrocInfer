// SPDX-License-Identifier: Apache-2.0
// Token selection after the vocab-split lm_head (TP = 2: each rank holds 124160 of the 248320
// rows and computes its logits with gemv_bf16, rounded to bf16 like the reference's bf16 linear).
//
//   lm_candidates (per rank)  logits -> one small record per token: the rank's top kLmCand
//                             (value, global id) pairs sorted descending (ties: lower id first),
//                             the rank's max logit and, only when top-k is disabled, sum
//                             exp((logit - max) / temperature) over all its vocab. Greedy: top 1.
//   (runtime)                 exchange the records between the ranks (kLmRecordWords words / token)
//   lm_sample (both ranks)    merges the two records and picks the token. Both ranks compute the
//                             same token from the same records and seed.
//
// Sampling follows the HF generate order for Qwen4 (generation_config: temperature 1.0, top_k 20,
// top_p 0.95): scores = logits / temperature; top-k keeps every score >= the k-th largest (ties at
// the boundary stay); softmax over what is left; top-p keeps a token while the probability mass
// strictly before it (descending order) is < top_p (the reference's ascending cumsum <= 1 - top_p
// removal, at least one token kept); renormalise and draw. The draw is u = hash(seed, step, token row)
// in [0, 1) against the cumulative probabilities in descending order: deterministic, but of course
// not the same random stream as torch.multinomial.
//
// Exact as long as the kept set lies inside the 2 x kLmCand candidates. flags bit 0 (approximate)
// is set when it may not: top_k disabled (<= 0) or > kLmCand with candidate mass < top_p, or a tie
// at the k-th value reaching the end of a rank's candidate list.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace crocinfer {

constexpr int kLmCand = 64;
constexpr int kLmRecordWords = 4 + 2 * kLmCand;  // max, sumexp, count, flags, values[C], ids[C]

// One row's sampling settings in device memory (batched decode: every row is another sequence with
// its own request settings). 32 bytes.
struct LmRowParams {
  float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
  int32_t top_k = 20;
  uint32_t seed_lo = 0, seed_hi = 0;
  uint32_t step = 0;  // the sequence's decode step counter
  uint32_t pad = 0;
};

struct LmSampleParams {
  float temperature = 1.0f;  // <= 0: greedy (argmax, ties to the lower id)
  int top_k = 20;            // <= 0: disabled
  float top_p = 0.95f;       // >= 1: disabled
  // min_p (vLLM order: before top-k / top-p): keep tokens with p >= min_p * p_max. 0: disabled.
  // With min_p the kept set is renormalised over the candidates (exact while a rank's last
  // candidate falls below the threshold; else flags bit 0).
  float min_p = 0.0f;
  uint64_t seed = 0;
  uint64_t step = 0;         // decode step counter (part of the RNG counter)
  // Optional device word added to `step` when the kernel runs (a captured SYCL graph keeps the
  // scalars it was recorded with, so the per-step value has to come from memory).
  const uint32_t* step_dev = nullptr;
  // Optional device words [2] (low, high) XORed into `seed` when the kernel runs, for the same reason.
  const uint32_t* seed_dev = nullptr;
  // Speculative verify (sampling only): rows m < n_draft carry a draft token draft[m] (device). The
  // row keeps it with probability p(draft) and otherwise samples p without it, so its token is still
  // distributed as p and equals the draft exactly when the draft is accepted.
  const int32_t* draft = nullptr;
  int n_draft = 0;
  // Optional per-row settings [M] (device): row m then samples with rows[m] (temperature, top_k,
  // top_p, min_p, seed, step) and its random draw does not depend on m, so a sequence draws the same
  // numbers in any row of a batch. The scalar settings must still cover every row: temperature > 0
  // when any row samples (the candidate lists are built), top_k <= 0 when any row has top-k disabled
  // (the full-vocab sums are kept). Not with draft.
  const LmRowParams* rows = nullptr;
  bool greedy() const { return temperature <= 0.0f; }
};

struct LmCandArgs {
  int M = 1;                 // token rows 1..8
  int N = 124160;            // vocab rows on this rank (<= lm_candidates_max_n())
  const float* logits;       // [M][ld] bf16-rounded fp32 logits (gemv_bf16 with round_bf16)
  int ld;
  int id_base;               // global id of this rank's first row (rank * N)
  uint32_t* record;          // [M][kLmRecordWords] out
  void* workspace;           // lm_candidates_workspace_bytes(M, N)
};

int lm_candidates_max_n();
bool lm_candidates_supported(const LmCandArgs& a);  // N % 4 == 0, kLmCand <= N <= max, ld % 4 == 0, M 1..8
size_t lm_candidates_workspace_bytes(int M, int N);
sycl::event lm_candidates(sycl::queue& q, const LmCandArgs& a, const LmSampleParams& p,
                          sycl::event* ev_parts = nullptr /* optional [2] */);

// rec_a, rec_b: [M][kLmRecordWords] of the two ranks (either order). token / flags: [M].
sycl::event lm_sample(sycl::queue& q, int M, const uint32_t* rec_a, const uint32_t* rec_b, const LmSampleParams& p,
                      int32_t* token, uint32_t* flags);

}  // namespace crocinfer

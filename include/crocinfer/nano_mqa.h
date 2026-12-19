// SPDX-License-Identifier: Apache-2.0
// Sparse MQA with the DSA (lightning) indexer of NemoChonk-Nano (Mistral 5 Nano) for one rank at
// TP = 2 (docs/NANO_ARCH.md section 6). The rank owns 8 of the 16 query heads; the KV head and the
// whole indexer are replicated, and every kernel is deterministic, so both ranks select the same
// positions bit for bit. No positional encoding (NoPE).
//
// Per token row t at position p = pos0 + t (inputs bf16, from the model's GEMVs):
//   K / V cache row  <- fp8(k), fp8(v)                       (or bf16 for the MTP layer)
//   indexer key row  <- fp8(bf16(LayerNorm(ki_pre; k_norm, eps 1e-6)))
//   q8_h, sq_h       <- fp8(qi_h) per indexer head h (4 x 128)
//   wi_h             <- float(wi_raw_h) * 128^-0.5 * 4^-0.5
//   score[t, s]      = sum_h (wi_h * sq_h) * relu(sk_s * (q8_h . k8_s))       s <= p, fp32
//   I(t)             = the 2048 positions with the largest score (all of 0..p when p < 2048);
//                      ties at the boundary go to the LOWER position
//   o_h              = softmax_{s in I(t)}(q_h . k_s / 16) v_s                  fp32, out bf16
// fp8 = e4m3 (RNE, saturating) with one scale per 128 values, scale = 2^ceil(log2(amax / 448))
// (the smallest power of two with 448 * scale >= amax; 0 for an all-zero group).
//
// The rows of a call are written to the caches BEFORE attention (a position can select itself);
// rows at positions >= pos0 are simply overwritten, so a speculative rollback just rewrites.
//
// Cache layouts (per layer, row = position, capacity rows):
//   KV fp8  : 528-byte rows [K e4m3 x256 | V e4m3 x256 | fp32 scales K0 K1 V0 V1] (one scale per
//             128 values: K0 = dims 0-127, K1 = 128-255), vLLM's fp8_ds_mla row.
//   KV bf16 : 1024-byte rows [K bf16 x256 | V bf16 x256] (MTP layer: mtp.dsa.fp8_kv_cache false).
//   indexer : keys e4m3 [capacity][128] (128-byte rows) and scales fp32 [capacity] in a separate
//             array (132 B per position, split so that key rows stay 16-byte aligned).
// Buffers must be 64-byte aligned; capacity is a multiple of 64 and at most kNanoMaxCapacity.
//
// Decode / verify (nano_mqa_decode, T = 1..8 rows at device positions pos[t] = pos[0] + t): fixed
// launch geometry and all lengths read on the device, so a graph can replay it while the sequence
// grows. Kernels: append, indexer scores (ESIMD, DPAS fp16: e4m3 keys decode exactly to fp16), three
// radix passes over the order-preserving score keys (11 / 11 / 10 bits, per-chunk SLM histograms
// merged with integer atomics, the last arriving work-group picks the digit), the bitmaps of the
// positions above / at the threshold, the ordered selection list (ties to the lowest positions),
// split-K attention over the list and the merge of its parts. Rows with p < 2048 skip the indexer
// scores (dense causal).
//
// Prefill (nano_mqa_prefill, any T at host position pos0, continuing after earlier chunks): append of
// every row, then blocks of `rows_per_pass` rows: scores against every visible key and the same top-k
// (the lists of all rows are kept); then attention over all rows, one work-group per row.
//
// Core-layer contract: raw device pointers, shapes and an IN-ORDER sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace crocinfer {

constexpr int kNanoQHeads = 8;    // query heads per rank
constexpr int kNanoHeadDim = 256;
constexpr int kNanoIdxHeads = 4;
constexpr int kNanoIdxDim = 128;
constexpr int kNanoTopK = 2048;
constexpr int kNanoKvRowFp8 = 528;
constexpr int kNanoKvRowBf16 = 1024;
constexpr int kNanoMaxCapacity = 1048576 + 1024;  // the model's 1M positions plus room for drafts
constexpr int kNanoMaxDecodeRows = 8;

enum class NanoKvFormat { Fp8, Bf16 };

struct NanoMqaCache {          // one layer
  uint8_t* kv = nullptr;       // [capacity][kNanoKvRowFp8 or kNanoKvRowBf16]
  uint8_t* ik = nullptr;       // [capacity][128] e4m3 indexer keys
  float* iks = nullptr;        // [capacity] indexer key scales
  int capacity = 0;
  NanoKvFormat kv_format = NanoKvFormat::Fp8;
};

struct NanoMqaInputs {         // T rows, bf16; row strides in elements (multiples of 8)
  const uint16_t* q = nullptr;   int ldq = 0;   // [T][8 x 256]
  const uint16_t* k = nullptr;   int ldk = 0;   // [T][256]
  const uint16_t* v = nullptr;   int ldv = 0;   // [T][256]
  const uint16_t* qi = nullptr;  int ldqi = 0;  // [T][4 x 128] (LayerNorm + wq_b already applied)
  const uint16_t* ki = nullptr;  int ldki = 0;  // [T][128] x @ indexer.wk (before k_norm); null: the
                                                //   caller already wrote these rows' indexer keys
  const uint16_t* wi = nullptr;  int ldwi = 0;  // [T][4] x @ weights_proj (unscaled; ldwi >= 4)
  const uint16_t* k_norm_w = nullptr;           // [128]
  const uint16_t* k_norm_b = nullptr;           // [128]
  float eps = 1e-6f;
};

// Scratch: one device buffer of nano_mqa_*_scratch_bytes(), 64-byte aligned, ZEROED ONCE before the
// first call (its histograms and counters are self-cleaning). It may be shared by all layers of a
// sequence (calls are serialised on the queue), but decode and prefill need their own sizes.
size_t nano_mqa_decode_scratch_bytes(int capacity, int parts = 32);
size_t nano_mqa_prefill_scratch_bytes(int capacity, int max_rows, int rows_per_pass = 128);

// The selection of the last call: row t's selected positions (increasing) are list[t * kNanoTopK ..],
// count[t] of them (rows of p < 2048: 0 .. p). Prefill keeps the lists of every row of the chunk.
struct NanoMqaSelection {
  const int32_t* list = nullptr;
  const int32_t* count = nullptr;
};
NanoMqaSelection nano_mqa_decode_selection(const void* scratch, int capacity, int parts = 32);
NanoMqaSelection nano_mqa_prefill_selection(const void* scratch, int capacity, int max_rows, int rows_per_pass = 128);
// The indexer scores of the last decode call (checks): row t at scores[t * ld + s].
const float* nano_mqa_decode_scores(const void* scratch, int capacity, int* ld);

struct NanoMqaDecode {
  int T = 1;                      // 1..8
  const int32_t* pos = nullptr;   // [T] device, pos[t] = pos[0] + t
  NanoMqaInputs in;
  NanoMqaCache cache;
  void* scratch = nullptr;        // nano_mqa_decode_scratch_bytes(capacity, parts)
  int parts = 32;                 // split-K parts of the attention per row
  uint16_t* out = nullptr;        // [T][ldo] bf16: 8 heads x 256 (input of wo)
  int ldo = kNanoQHeads * kNanoHeadDim;
};
const char* nano_mqa_decode_check(const NanoMqaDecode& d);
// ev (optional) receives the event of every kernel, in order.
sycl::event nano_mqa_decode(sycl::queue& q, const NanoMqaDecode& d, std::vector<sycl::event>* ev = nullptr);

struct NanoMqaPrefill {
  int T = 0;                      // rows of this chunk, 1 .. max_rows of the scratch
  int pos0 = 0;                   // host: position of row 0; positions < pos0 are already cached
  NanoMqaInputs in;
  NanoMqaCache cache;
  void* scratch = nullptr;        // nano_mqa_prefill_scratch_bytes(capacity, max_rows, rows_per_pass)
  int max_rows = 8192;            // as given to nano_mqa_prefill_scratch_bytes
  int rows_per_pass = 128;        // as given to nano_mqa_prefill_scratch_bytes (multiple of 8)
  uint16_t* out = nullptr;        // [T][ldo]
  int ldo = kNanoQHeads * kNanoHeadDim;
};
const char* nano_mqa_prefill_check(const NanoMqaPrefill& d);
sycl::event nano_mqa_prefill(sycl::queue& q, const NanoMqaPrefill& d, std::vector<sycl::event>* ev = nullptr);

// Where the pieces live inside a scratch buffer (checks and profiling).
struct NanoMqaScratchView {
  uint32_t* q_op = nullptr;   // [T/4 round up][8 k-steps][128] fp16 pairs (DPAS B operand)
  float* w_eff = nullptr;     // [T][4]
  int32_t* params = nullptr;  // [16]: [0] first position, [1] rows
  float* scores = nullptr;    // [rows][ld]
  int ld = 0;
  uint32_t* hist = nullptr;   // [rows][2048]
  int32_t* state = nullptr;   // [rows][4]
  uint32_t* counters = nullptr;
  uint32_t* gt = nullptr;     // [rows][ldw]
  uint32_t* eq = nullptr;
  int ldw = 0;
  int32_t* ccnt = nullptr;    // [rows][32][2] set bits of gt / eq per chunk
  int32_t* list = nullptr;    // [rows][2048]
  int32_t* count = nullptr;   // [rows]
  float* attn = nullptr;      // split-K partials
  uint32_t* attn_ctr = nullptr;
  int rows = 0;               // rows of scores / hist / lists
};
NanoMqaScratchView nano_mqa_decode_view(void* scratch, int capacity, int parts = 32);
NanoMqaScratchView nano_mqa_prefill_view(void* scratch, int capacity, int max_rows, int rows_per_pass = 128);

}  // namespace crocinfer

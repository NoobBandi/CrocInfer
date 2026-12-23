// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (Qwen4Exp text model) forward on two B70s, tensor parallel 2, one process, or on one
// card (packs made with --world 1; MXFP4 experts to fit): the card then holds both halves of every
// split below, runs both KV heads and both vocab halves, and has nothing to all-reduce.
//
// One step() runs M = 1..8 consecutive tokens of one sequence through all 40 layers on both ranks and
// returns the greedy (or sampled) next token for every row. prefill() runs a prompt in chunks of
// hundreds of rows (GEMMs, the chunked GDN kernel) and fills the same caches and states without
// sampling.
//
// Per layer and rank (see docs/PACK.md for the split):
//   [layer 1 only] PLE: h += ple(h, tokens)                                   replicated
//   attn GatedResidual: h -> mixed, inj                                        replicated
//   GDN layer : x @ [qkv|z|a|b] (one GEMV) -> gdn core -> out_proj partial    this rank's heads
//   attn layer: x @ [q+gate|k|v|indexer qk] -> QSA select, attn prep, attention -> o_proj partial
//   all-reduce (fp32 partials -> bf16), combine into h
//   mlp GatedResidual: h -> mixed, inj
//   MoE: router + shared expert (glue) + routed experts (moe_decode) -> bf16 partial
//   all-reduce, combine into h
// final mixer -> lm_head (vocab half per rank) -> candidates -> exchange -> sample.
//
// Both queues are fed from one thread. Projections read the pack's KN weights (FP8 with per-column
// scales on gemv_small, BF16 on gemv_kn); a step is recorded once per (M, step mode, temperature,
// top-k, top-p) as one SYCL graph per rank and replayed (the seed and the step number are device words
// of the input block; the 64 most recently used graphs are kept). The ranks rendezvous on the device:
// all-reduces and the sampling barrier spin on host-USM flags, so neither graph waits on the other's
// events. One thread at a time may drive the engine.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "crocinfer/lm_sample.h"
#include "runtime/cluster.h"

namespace crocinfer::model {

struct Qwen4Dims {
  static constexpr int kLayers = 40;
  static constexpr int kHidden = 2048;
  static constexpr int kStream = 8192;  // hc_count 4 x hidden
  static constexpr int kVocab = 248320;
  static constexpr int kVocabRank = 124160;  // a vocab half: one rank's lm_head rows at TP = 2
  static constexpr int kMaxM = 8;
  static constexpr int kPleLayer = 1;
  static constexpr int32_t kEos = 248044;  // <|endoftext|>, the PLE padding token
  static bool is_attention(int layer) { return layer % 4 == 3; }
};

struct Qwen4Options {
  int capacity = 8192;      // max sequence length (KV / indexer caches)
  int prefill_chunk = 1024; // rows per prefill micro-batch, two in flight (buffers: ~0.3 MB per row and card)
  int image_tokens = 16384; // image feature buffer per card ([tokens][2048] bf16, 4 KB a token)
  bool profile = false;
};

// Called after every layer with rank 0's stream h [M, 8192] bf16 (device pointer) of the M rows from
// position pos0, for checks. Prefill may interleave the layers of two row ranges (each range's
// layers come in order, and per layer the ranges in position order).
using LayerHook = std::function<void(int layer, int pos0, int M, const uint16_t* h_dev, sycl::queue& q)>;
// Called for intermediate bf16 tensors of rank 0 (name in {"attn_mixed", "mixer_out", "mlp_mixed", "moe_out",
// "final_mixed"}), M rows of `width` elements from position pos0, for checks.
using ProbeHook =
    std::function<void(int layer, const char* name, int pos0, int M, int width, const uint16_t* dev, sycl::queue& q)>;

class Qwen4 {
 public:
  Qwen4(rt::Cluster& cl, const std::string& pack_dir, const Qwen4Options& opt = {});
  ~Qwen4();

  void reset();  // start a new sequence (clears every state and cache position)
  int cards() const { return static_cast<int>(ranks_.size()); }
  int position() const { return pos_; }

  // Prefix snapshot: save_prefix() copies the sequence state at position() (GDN recurrent and conv
  // states, the PLE conv window and token context; about 31 MB per card) to device memory, and
  // restore_prefix() returns the sequence to it. The KV, indexer-key and pooled-block caches are
  // positional: everything below the snapshot's position stays valid as long as later steps only
  // write at or above it, which steps from a restored position do. One snapshot; returns false
  // from restore_prefix() when there is none.
  void save_prefix();
  bool restore_prefix();
  int prefix_position() const { return snap_pos_; }

  // Runs tokens[0..M) at positions position() .. position()+M-1, then advances position().
  // out_tokens[M]: the selected next token after each row. When out_top is non-null it receives
  // each row's merged greedy candidates (rank records), for checks.
  void step(const int32_t* tokens, int M, const LmSampleParams& sp, int32_t* out_tokens);

  // Runs tokens[0..n) at positions position() .. position()+n-1 through every layer (and the MTP
  // layer's cache writes when set_mtp(true)), leaving every cache and state as the same tokens
  // through step() would, up to rounding, and advances position(). Chunks of
  // Qwen4Options::prefill_chunk rows; projections on the DPAS GEMM, the routed experts grouped by
  // expert (moe_prefill), GDN on the chunked kernel, attention, QSA and PLE on 8-row slices in order. No logits: step() the next
  // token for its distribution. `next` is the token after tokens[n-1] (the MTP layer pairs every
  // row with the token that follows it). Hooks and probes see each chunk's rows; eager only.
  void prefill(const int32_t* tokens, int n, int32_t next);

  // Images. An image takes gh x gw consecutive slots (its merged patch grid, row-major) holding the
  // image pad token; its features replace those slots' token embeddings. Rotary positions follow
  // Qwen4's get_rope_index (M-RoPE): text slots count up by one, the slots of an image take
  // (t, h, w) = (p, p + row, p + col) and move p on by max(gh, gw); slots past the prompt continue
  // from there. set_image_layout() sets the positions of every slot for the sequence's images
  // (sorted by slot; empty for text only) and rewrites the rotary tables of both cards from the first
  // slot whose position changes (none when nothing changed). Call it before running the slots.
  struct ImageSpan {
    int slot = 0, gh = 0, gw = 0;
  };
  void set_image_layout(const std::vector<ImageSpan>& spans);
  // The feature buffer of card r: [Qwen4Options::image_tokens][2048] bf16, device memory. Encoders
  // write it; set_image_features() then names which rows go to which slots: feature row `row` + i
  // replaces the embedding of slot `slot` + i (i < count) in later prefill() calls, the main stream's
  // and the MTP layer's (which embeds the token after each row). step() rejects image slots.
  uint16_t* image_buffer(int r);
  void image_buffer_upload(int r, const void* host, size_t bytes);  // host -> buffer (checks)
  struct ImageFeatures {
    int slot = 0, count = 0, row = 0;
  };
  void set_image_features(std::vector<ImageFeatures> f) { img_feat_ = std::move(f); }

  // Run the MTP layer after every step() (teacher-forced on the step's rows), so its caches cover
  // the prompt and spec_generate() can start drafting right after the prefill.
  void set_mtp(bool on) { mtp_ = on; }
  struct SpecConfig {
    int max_draft = 7;         // drafts per cycle, 0..7
    float first_prob = 0.0f;   // the first draft needs at least this MTP probability
    // Later drafts: a draft step runs only while the product of the MTP probabilities so far is at
    // least run_cum (a step costs about a tenth of a verify step), and its draft is kept when the
    // product including it is at least min_cum (each kept draft adds a verify row).
    // (lang-bench sweep 2026-12-17: 0.95 / 0.4 best; 0.9 / 0.6 costs en 3 %, code 3 %)
    float run_cum = 0.95f;
    float min_cum = 0.4f;
  };
  struct SpecStats {
    int cycles = 0, drafted = 0, accepted = 0, draft_steps = 0;
  };
  // Speculative decoding with the MTP layer: `first` is the token the last step() returned (the
  // prompt must have gone through step() with set_mtp(true)). Appends n tokens to out: each cycle
  // verifies [last token | drafts] in one step of 1 + k rows, keeps the longest prefix of drafts the
  // main model agrees with plus its own next token, rolls the GDN and PLE states back to that row
  // (snapshots taken during the verify step) and drafts again from the accepted row. Greedy by
  // default; with sampling parameters each verify row keeps its draft with the probability the
  // sampling distribution gives it and otherwise samples that distribution without the draft, so the
  // output is distributed exactly as plain sampling (not the same tokens for a given seed).
  SpecStats spec_generate(int32_t first, int n, const SpecConfig& cfg, std::vector<int32_t>& out,
                          const LmSampleParams* sp = nullptr);
  // The same loop one cycle at a time (for streaming): spec_start() after the prompt, then each
  // spec_cycle() verifies the pending drafts and appends the 1 .. 1+k tokens it settles to out.
  void spec_start(int32_t first, const SpecConfig& cfg, const LmSampleParams* sp = nullptr);
  void spec_cycle(std::vector<int32_t>& out);
  const SpecStats& spec_stats() const { return spec_st_; }

  // MTP draft layer (mtp.layers.0, KV and indexer caches of its own). Rows [0, M) at positions
  // pos0 .. pos0+M-1: row m reads the main model's final stream at that position (hid [M][8192] bf16,
  // host) and the token that followed it (tokens[m]); out_tokens[m] = its greedy draft for position
  // pos0+m+2. Eager, for checks; the speculative loop runs the same layer inside its graphs.
  void mtp_step(const uint16_t* hid, const int32_t* tokens, int pos0, int M, int32_t* out_tokens);
  // Rank 0's final stream of the last step's rows (after the last layer, before the final mixer:
  // the MTP layer's input), [M][8192] bf16 to host.
  void last_hidden(uint16_t* host, int M);

  // Last step's lm candidate records [vocab half][M][kLmRecordWords] (host USM, valid after step()).
  const uint32_t* records(int half) const { return rec_[half]; }

  // Scoring (teacher-forced NLL): when set, the next step() also writes log p(targets[m] | rows <= m)
  // for every row into logprob_out[m] (full-vocabulary log-softmax over the bf16-rounded logits).
  void set_scoring(const int32_t* targets, float* logprob_out) {
    score_tgt_ = targets;
    score_out_ = logprob_out;
  }

  void set_layer_hook(LayerHook h) { hook_ = std::move(h); }
  void set_probe_hook(ProbeHook h) { probe_ = std::move(h); }
  // prefill micro-batches: paired (two in flight) and the rows per micro-batch below which a pass
  // stays whole (also CROCINFER_PF_PAIR / CROCINFER_PF_MIN_SPLIT)
  void set_prefill_pairing(bool pair, int min_split) { pf_pair_ = pair, pf_min_split_ = min_split < 1 ? 1 : min_split; }
  // Checks only: replaces the router's choice for a layer. `logits` [M][256] are this step's router
  // logits (bf16-rounded, as fp32). Fill ids/weights [M][8] and return true to use them.
  using RouteOverride = std::function<bool(int layer, int M, const float* logits, int32_t* ids, float* weights)>;
  void set_route_override(RouteOverride f) { route_ = std::move(f); }
  double load_seconds() const { return load_s_; }

  // Replay each step as one recorded SYCL graph per rank (default on). Steps with scoring, probes,
  // hooks or a route override always run eagerly.
  void set_use_graphs(bool on) { use_graphs_ = on; }
  // Profiling (needs a Cluster built with profiling; forces eager steps): per-call device time in
  // ms of the steps since the last take_profile(), in submission order.
  void set_profile(bool on) { profile_ = on; }
  std::vector<std::pair<std::string, double>> take_profile(int rank);
  // Graph-replayed timing of each section alone (us per call), rank 0 with layer 0 / 3 weights.
  std::vector<std::pair<std::string, double>> bench_sections(int M, int reps = 40);
  int graphs_recorded() const { return static_cast<int>(graphs_.size()); }

 private:
  struct Rank;
  rt::Cluster& cl_;
  Qwen4Options opt_;
  std::unique_ptr<rt::Weights> host_;
  std::vector<std::unique_ptr<Rank>> ranks_;
  std::unique_ptr<rt::AllReduce> ar_;
  uint32_t* rec_[2] = {};       // host USM candidate records
  int32_t* tok_host_ = nullptr;  // host USM [2][8] sampled tokens
  // PLE: the host hashes and gathers the n-gram rows of each step's tokens out of the mapped table
  // and uploads the embedding with the tokens (no GPU access to the 20 GB table).
  const uint8_t* ple_table_ = nullptr;
  int32_t ple_ctx_[2] = {};
  static constexpr int kInWords = 32;  // tokens [8] | positions [8] | step | seed [2] | pad
  int32_t* in_host_ = nullptr;         // host USM: kInWords words, then PLE emb [8][2048] bf16
  float* score_host_ = nullptr;  // host USM [2][8][3]: max, sumexp, target logit (or -inf)
  const int32_t* score_tgt_ = nullptr;
  float* score_out_ = nullptr;
  int pos_ = 0;
  uint64_t step_no_ = 0;
  std::vector<int32_t> rope_thw_;          // [capacity][3]: the positions the rotary tables hold
  std::vector<ImageFeatures> img_feat_;
  LayerHook hook_;
  ProbeHook probe_;
  RouteOverride route_;
  double load_s_ = 0;
  bool use_graphs_ = true;
  bool mtp_ = false;
  uint32_t* rec_draft_[2] = {};  // host USM: MTP draft candidate records (with probabilities)
  int last_rows_ = 0;            // rows of the last step
  int verify_rows_ = 0;          // while recording a verify step's head: rows that carry a draft
  int snap_pos_ = -1;
  int32_t snap_ctx_[2] = {0, 0};
  SpecConfig spec_cfg_;
  LmSampleParams spec_sp_;
  SpecStats spec_st_;
  int32_t spec_b_ = 0;               // last settled token, not yet run through the model
  std::vector<int32_t> spec_d_;      // drafts after it
  void make_drafts(int sel);
  bool profile_ = false;
  struct Mark {
    const char* name;
    sycl::event gate, last;
  };
  std::vector<Mark> prof_[2];

  struct GraphKey;
  struct StepGraph;
  std::vector<std::unique_ptr<StepGraph>> graphs_;
  // mode 0: plain; 1: + MTP layer teacher-forced on the rows; 2: speculative verify (rows 1.. are
  // drafts: GDN / PLE snapshots, device-side accept and roll-back, then the MTP layer).
  void run_step(const int32_t* tokens, int M, const LmSampleParams& sp, int mode, int32_t* out_tokens);
  void submit_step(int M, const LmSampleParams& sp, int mode);
  void draft_step(int32_t tok, int pos, int sel, int32_t* draft, float* prob);
  void read_draft(int row, int32_t* draft, float* prob) const;
  std::unique_ptr<StepGraph> draft_graph_;
  void sub_attention(Rank* R, int l, int M, const int32_t* pos);
  void attn_rows(Rank* R, int l, int M, const int32_t* pos, const uint16_t* proj, uint16_t* core);
  void sub_moe(Rank* R, int l, int M);
  void mixer_out(Rank* R, int l, int M, int site);
  const uint16_t* moe_sum(Rank* R, int M, int site);
  void sub_head(int M, const LmSampleParams& sp, int site, bool score, bool draft);
  void submit_mtp(int M, int site, int src_kind);
  // prefill: all-reduces on the copy engines (sites: micro-batch x {mixer, MoE}), or as chunk-sized
  // kernels whose sites are used in a ring (end_step after every call)
  std::unique_ptr<rt::CopyExchange> pcx_;
  std::unique_ptr<rt::AllReduce> par_;
  int par_calls_[2] = {0, 0};
  bool pf_pair_ = true;
  int pf_min_split_ = 160;
  int32_t* pf_in_host_[2] = {};     // host USM per micro-batch [tokens C | positions C | next tokens C]
  uint16_t* pf_emb_host_[2] = {};   // host USM per micro-batch PLE emb [C][2048]
  void prefill_pass(const int32_t* tokens, int na, int nb, int32_t next);
  // Image features over rows of dst (ld elements a row, the 2048 features repeated across it) for the
  // n rows from slot s0; row m takes slot s0 + m + shift (shift 1: the MTP layer's next token).
  void embed_images(Rank* R, uint16_t* dst, int ld, int s0, int n, int shift);
  sycl::event pf_allreduce(Rank* R, const void* in, bool bf16_in, int n);
  void pf_send(Rank* R, int b, bool moe);
  void pf_post(Rank* R, int b, bool moe);
  void pf_reduce(Rank* R, int l, int b, bool moe);
  const uint16_t* pf_moe_y(Rank* R, int b) const;
  void pf_attention(Rank* R, int l, int b, bool core);
  void pf_mixer(Rank* R, int l, int b);
  void pf_moe(Rank* R, int l, int b);
};

}  // namespace crocinfer::model

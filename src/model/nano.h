// SPDX-License-Identifier: Apache-2.0
// NemoChonk-Nano-95B-A7B (Mistral 5 Nano) forward on two B70s, tensor parallel 2, one process
// (docs/NANO_ARCH.md, packs from tools/nano_pack_plan.h).
//
// One step() runs M = 1..8 consecutive tokens through the 40 blocks on both ranks. Per block and rank:
//   residual reads: x_mix (attention reader) and, for MoE blocks, x_sc (shortcut reader)   replicated
//   MoE blocks: router + latent down_proj (one BF16 GEMV), top-10, routed MXFP4 experts on this
//     rank's half of the expert hidden -> latent partial [768]
//   mixer: GDP (this rank's 12 heads) or sparse MQA (8 query heads) -> wo partial [3072]
//   all-reduce [mixer partial | latent partial] (one exchange: the routed experts read the streams
//     before the mixer)
//   write the mixer output, read x_ffn
//   MoE: RMSNorm(latent) -> this rank's K half of up_proj, + shared expert (MXFP8) partial
//   dense: MXFP8 w1 (hidden half) -> clamped ReLU^2 -> w2 partial
//   all-reduce, write the FFN output, fused with the next block's reads
// readout + norm -> lm_head (vocabulary half per rank).
//
// MTP head (mtp_step): z = [RMSNorm(embed(x)) | RMSNorm(h)] @ mtp_linear (K halves: rank 0 the
// embedding half, rank 1 the hidden half), sparse MQA + latent MoE as in a block but on plain
// residuals, draft = argmax(lm_head(RMSNorm(m + r))). Sites after the trunk's; its own step.
//
// Decode steps and MTP calls replay one SYCL graph per shape and sampling setting; prefill() runs
// chunks of up to NanoOptions::prefill_chunk rows on the DPAS GEMM, the grouped MXFP4 MoE and the
// chunked GDP / sparse MQA kernels. Speculative decoding (spec_start / spec_cycle) drafts with the
// MTP layer and rolls the GDP states back to the accepted prefix; save_prefix / restore_prefix keep
// one prefix snapshot per slot. set_core() lets a check supply a mixer core (the wo input) in place of the
// engine's, and set_probe() reads intermediate tensors; both force eager calls.
//
// Slots (NanoOptions::slots): every slot is a sequence of its own with its caches, recurrent states,
// position and prefix snapshot. The single-sequence calls act on the selected slot (select());
// step_batch() runs one decode row of each of up to 8 slots in one step, with per-row sampling
// settings. Rows of a batch give the same tokens as the same rows run alone.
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

struct NanoDims {
  static constexpr int kBlocks = 40;
  static constexpr int kD = 3072;
  static constexpr int kLatent = 768;
  static constexpr int kVocab = 262144;
  static constexpr int kVocabRank = 131072;
  static constexpr int kMaxM = 8;
  static constexpr int kExperts = 512;
  static constexpr int kTopk = 10;
  static constexpr int32_t kEos = 2;
  static constexpr int kMtpBlock = 40;
};

struct NanoOptions {
  int capacity = 8192;       // per slot: a multiple of 64, at most kNanoMaxCapacity (1M + 1024)
  int slots = 1;             // sequences held at once (1..8)
  int prefill_chunk = 1024;
  // Quantise the GDP in_proj (bf16 in the checkpoint, 57 MB per block and rank, a third of a decode
  // step's bytes) to MXFP8 at load time, all but its decay / beta columns.
  bool fp8_in_proj = true;
  // MTP drafts read an MXFP8 copy of lm_head (+415 MB per card; the drafts are only proposals, the
  // verify step's head stays bf16, so the output is unchanged).
  bool fp8_draft_head = true;  // rows per prefill pass (activation buffers scale with it)
};

// Probe: rank 0's tensor `name` (the reference dump names: mixer_in, shortcut_in, mixer_out,
// streams_mid, ffn_in, ffn_out, streams_out, router.topk_ids, router.topk_weights, moe.latent_in,
// moe.routed_latent, final.hidden; MTP: x, hidden_out, router.*, moe.*) of block `block` (-1 for
// final.*, kMtpBlock for the MTP head), M rows of `width` elements (fp32, bf16 or int32 as `dtype`
// says: 'f', 'b', 'i'), device pointer on q.
using NanoProbe = std::function<void(int block, const char* name, int M, int width, char dtype, const void* dev,
                                     sycl::queue& q)>;
// Core override: write rank r's mixer core output for block `block` (kMtpBlock: the MTP attention),
// the wo input of this rank: GDP [M][768] (gated-norm output of its 12 heads), MQA [M][2048] (its 8
// query heads), bf16, from the mixer input x [M][3072] bf16, on q. Return false to run the engine's
// own kernels.
using NanoCore = std::function<bool(int block, int r, int M, const uint16_t* x, uint16_t* core, sycl::queue& q)>;

class Nano {
 public:
  Nano(rt::Cluster& cl, const std::string& pack_dir, const NanoOptions& opt = {});
  ~Nano();

  // The slot the single-sequence calls below act on (0 .. slots - 1; 0 after loading).
  void select(int slot);
  int slot() const { return cur_; }
  int slots() const { return static_cast<int>(seqs_.size()); }

  // One decode step of B = 1..8 different slots: row m runs tokens[m] at the position of slot
  // slots[m] and advances it; out[m] gets its next token, sampled with sp[m] (each slot counts its
  // own sampler steps, so a row draws the same numbers as when its slot runs alone). No MTP rows:
  // a slot that drafts again afterwards first needs a step() of its own (spec_start needs the
  // final hidden of its last step).
  void step_batch(const int* slots, const int32_t* tokens, int B, int32_t* out, const LmSampleParams* sp);

  void reset();  // the selected slot
  int position() const { return s_->pos; }

  // Prefix snapshot: save_prefix() copies the sequence state at position() (the GDP recurrent and
  // conv states, ~14 MB per card) on the devices; restore_prefix() returns to it. The KV and indexer
  // caches are positional, so everything below the snapshot stays valid while later steps only write
  // at or above it. One snapshot; restore_prefix() is false when there is none.
  void save_prefix();
  bool restore_prefix();
  int prefix_position() const { return s_->snap_pos; }

  // Runs tokens[0..M) at positions position() .. position()+M-1 and advances position(). Writes the
  // next token of every row to out_tokens (may be null): sampled on the device with sp (null:
  // greedy), or, when logits is non-null, the host argmax of the fp32 logits [M][262144] it receives.
  void step(const int32_t* tokens, int M, int32_t* out_tokens, float* logits = nullptr,
            const LmSampleParams* sp = nullptr);

  // Runs tokens[0..n) at positions position() .. through every block in chunks of
  // NanoOptions::prefill_chunk rows (GEMMs, the chunked GDP kernel), leaving the states and caches as
  // step() would, and advances position(). No logits: step() the next token for its distribution.
  // With set_mtp(true) the MTP layer's cache rows of these positions are written too (teacher-forced:
  // row i pairs the final hidden of i with token i + 1; `next` is the token after tokens[n - 1]).
  void prefill(const int32_t* tokens, int n, int32_t next = -1);

  // Speculative decoding with the MTP layer (depth up to 3, the checkpoint's mtp.depth). The prompt
  // must have gone through prefill() with set_mtp(true) and its last token through step(); `first`
  // is the token that step returned. spec_cycle() appends the cycle's tokens (1 .. drafts + 1) to
  // out: drafts from the MTP chain, one verify step of the target over [pending, drafts], the
  // longest agreeing prefix plus the target's own next token. Sampling (sp non-null, temperature > 0)
  // is exact speculative sampling (lm_sample's draft rows); greedy otherwise.
  void set_mtp(bool on) { s_->mtp = on; }
  // SYCL graphs for decode steps and MTP drafts (default on; probes, core hooks and host logits run
  // eagerly).
  void set_graphs(bool on) { use_graphs_ = on; }
  struct SpecConfig {
    int drafts = 2;  // 0..3 (2 is the fastest eager setting)
  };
  struct SpecStats {
    int cycles = 0, drafted = 0, accepted = 0;
    int depth_tried[3] = {}, depth_ok[3] = {};  // per draft depth: cycles that reached it, accepted
    double t_draft = 0, t_verify = 0, t_refill = 0;  // host seconds: MTP drafts, verify steps, MTP refill
  };
  void spec_start(int32_t first, const SpecConfig& cfg, const LmSampleParams* sp = nullptr);
  void spec_cycle(std::vector<int32_t>& out);
  const SpecStats& spec_stats() const { return spec_stats_; }

  // One MTP application to M rows at MTP positions pos0 .. pos0 + M - 1 (its own attention cache):
  // tokens[m] with the hidden of row src_row + m of `in`:
  //   Target: the last step()'s / prefill chunk's final hidden, Draft: the last mtp_step()'s output
  //   hidden, Host: host_hidden [M][3072] bf16 (checks).
  // Writes the draft (greedy argmax) of every row when drafts is non-null and, when logits is
  // non-null, the fp32 logits; with neither, the head is skipped (teacher-forced cache rows).
  enum class MtpIn { Target, Draft, Host };
  void mtp_step(const int32_t* tokens, int M, int pos0, MtpIn in, int src_row, int32_t* drafts,
                const uint16_t* host_hidden = nullptr, float* logits = nullptr);

  // Input rows that replace the token table's at absolute positions [pos, pos + count) (image
  // features: the embeddings of an image's [IMG] tokens), host [count][3072] bf16 rows kept alive by
  // the caller until the spans are replaced. Every path that embeds a token uses them: prefill and
  // step rows at their own position, MTP rows for the token after theirs.
  struct EmbedSpan {
    int pos = 0, count = 0;
    const uint16_t* rows = nullptr;
  };
  void set_embed_spans(std::vector<EmbedSpan> s) { s_->spans = std::move(s); }

  // Device buffers of card 0 that only a prompt's run uses (the MQA and MoE prefill workspaces), lent
  // to work that runs between requests on rank 0's queue (the vision encoder). zero_after: the
  // borrower must zero it after use (its histograms and counters clean themselves only from zero).
  struct Scratch {
    void* p = nullptr;
    size_t bytes = 0;
    bool zero_after = false;
  };
  std::vector<Scratch> rank0_scratch() const;
  sycl::queue& rank0_queue() const;

  void set_probe(NanoProbe p) { probe_ = std::move(p); }
  void set_core(NanoCore c) { core_ = std::move(c); }

  struct Block {
    bool gdp = true;
    char ffn = '.';  // '.', '-' dense, 'E' MoE
  };
  const std::vector<Block>& blocks() const { return blocks_; }
  double load_seconds() const { return load_s_; }

 private:
  struct Rank;
  void run_block(int b, int M);
  // A block in three phases, so that prefill can interleave two micro-batches (`mb`): A reads the
  // streams, runs the routed experts and the mixer and sends [mixer | latent]; B reduces it, writes
  // the mixer output, runs the FFN and sends its partial; C reduces that and writes the FFN output
  // (fused with the next block's reads). copy: the all-reduces go through pcx_ (sends here, sums in
  // the next phase); else the kernel all-reduce inside the phase.
  void phase_a(int b, int M, int pos0, bool copy, int mb);
  void phase_b(int b, int M, bool copy, int mb);
  void phase_c(int b, int M, bool copy, int mb);
  // One prefill pass of micro-batches of ns rows each, taking turns per phase (more than one needs
  // copy, the all-reduces on pcx_).
  void prefill_pass(const int32_t* tokens, const std::vector<int>& ns, int32_t next, bool copy);
  void use_mb(int mb, int row0);  // the ranks' activation pointers for micro-batch mb
  void allreduce(int r, int site, int M, const float* in, float* out, int n);
  void upload_positions(int pos0, int M, bool mtp);
  // decode-sized calls: tokens, positions, the sampler's step and seed, embeddings, in one upload
  // tok_pos0: absolute position of tokens[0] for the embedding spans (-1: pos0; MTP rows: pos0 + 1)
  void upload_inputs(const int32_t* tokens, int M, int pos0, const LmSampleParams* sp, int tok_pos0 = -1);
  void embed_rows(const int32_t* tokens, int M, int tok_pos0, uint16_t* out,
                  const std::vector<EmbedSpan>* spans = nullptr) const;
  void upload_embeddings(const int32_t* tokens, int M, int tok_pos0);  // > 8 rows: into both ranks' emb
  void head(int M, const uint16_t* const* hidden, int32_t* out_tokens, float* logits, const LmSampleParams* sp);
  void submit_head(int M, const uint16_t* const* hidden, const LmSampleParams& sp, bool draft = false);
  void finish(int M, int32_t* out_tokens);  // waits; the sampled tokens of the last head
  void submit_trunk(int M, const LmSampleParams& sp);
  void submit_mtp(int M, MtpIn in, int src_row, int pos0, bool head_on);
  // Records body() into one graph per rank under key (once) and replays it, or runs it eagerly.
  struct Graph;
  void run_graph(bool eager, const std::vector<float>& key, const std::function<void()>& body);
  std::vector<std::unique_ptr<Graph>> graphs_;
  bool use_graphs_ = true;
  int32_t* in_host_ = nullptr;       // host USM [kInWords] words + [8][3072] bf16 embedding rows
  std::vector<int> batch_;           // during step_batch: the slot of every row
  rt::Cluster& cl_;
  NanoOptions opt_;
  std::vector<Block> blocks_;
  std::unique_ptr<rt::Weights> host_;
  std::vector<std::unique_ptr<Rank>> ranks_;
  std::unique_ptr<rt::AllReduce> ar_;   // decode: one site per call of a step
  std::unique_ptr<rt::AllReduce> par_;  // prefill: a ring of sites
  uint64_t pf_calls_[2] = {};
  // prefill all-reduces on the copy engines, sites 2 * mb + phase (CROCINFER_PF_COPY=0: kernel path)
  std::unique_ptr<rt::CopyExchange> pcx_;
  bool pf_pair_ = true;      // micro-batches per pass (CROCINFER_PF_PAIR=0: one)
  int pf_mbs_ = 3;           // at most this many (CROCINFER_PF_MBS, 1..3)
  int pf_min_split_ = 256;   // rows per micro-batch below which a pass stays whole (CROCINFER_PF_MIN_SPLIT)
  NanoProbe probe_;
  NanoCore core_;
  // A slot's host-side state (its device buffers are per slot in every Rank).
  struct Seq {
    int pos = 0;
    int snap_pos = -1;
    int32_t mtp_next = -1;           // token paired into MTP row pos - 1 (-1: that row is not written)
    int32_t snap_mtp_next = -1;
    bool snap_fin = false;           // the snapshot holds the final hidden of its last row
    bool mtp = false;
    int last_rows = 1;               // rows of the slot's last step()
    uint64_t steps = 0;              // sampler step counter
    std::vector<EmbedSpan> spans;
  };
  std::vector<Seq> seqs_;
  Seq* s_ = nullptr;                 // the selected slot's
  int cur_ = 0;
  int fin_slot_ = -1;                // slot whose last rows the ranks' `fin` holds (-1: a batch's or none)
  void mtp_fix(int32_t tok);         // (re)writes MTP row position() - 1 for the token after it
  int mtp_pos0_ = 0;                 // MTP position of row 0 of the running mtp_step
  // speculative state
  int32_t pend_ = 0, d1_ = 0;        // the pending token (not yet run) and the first draft after it
  int m_row_ = 0;                    // row of the MTP output hidden that d1_ came from
  int verify_rows_ = 0;              // > 0 during a verify step: rows with a draft
  SpecConfig spec_cfg_;
  LmSampleParams spec_sp_;
  bool spec_sample_ = false;
  SpecStats spec_stats_;
  uint32_t* rec_[2] = {};            // host USM candidate records [8][kLmRecordWords] per rank
  int32_t* tok_host_ = nullptr;      // host USM [8] sampled tokens
  double load_s_ = 0;
};

}  // namespace crocinfer::model

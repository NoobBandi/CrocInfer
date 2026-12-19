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
// This first version is eager (no SYCL graphs) and decode only. Mixers run through set_mixer():
// until the GDP and sparse MQA kernels are wired in, a check can supply the mixer output.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "runtime/cluster.h"

namespace b70::model {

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
};

struct NanoOptions {
  int capacity = 8192;
};

// Probe: rank 0's tensor `name` (the reference dump names: mixer_in, shortcut_in, streams_mid,
// ffn_in, ffn_out, streams_out, router.topk_ids, router.topk_weights, moe.latent_in,
// moe.routed_latent, final.hidden) of block `block` (-1 for final.*), M rows of `width` elements
// (fp32, bf16 or int32 as `dtype` says: 'f', 'b', 'i'), device pointer on q.
using NanoProbe = std::function<void(int block, const char* name, int M, int width, char dtype, const void* dev,
                                     sycl::queue& q)>;
// Mixer override: write rank r's mixer partial [M][3072] fp32 (summed over the ranks by the
// all-reduce) for block `block`, from the mixer input x [M][3072] bf16, on q. Return false to run
// the engine's own mixer.
using NanoMixer = std::function<bool(int block, int r, int M, const uint16_t* x, float* part, sycl::queue& q)>;

class Nano {
 public:
  Nano(rt::Cluster& cl, const std::string& pack_dir, const NanoOptions& opt = {});
  ~Nano();

  void reset();
  int position() const { return pos_; }

  // Runs tokens[0..M) at positions position() .. position()+M-1 and advances position(). Writes the
  // greedy next token of every row to out_tokens (may be null) and, when logits is non-null, the
  // fp32 logits [M][262144].
  void step(const int32_t* tokens, int M, int32_t* out_tokens, float* logits = nullptr);

  void set_probe(NanoProbe p) { probe_ = std::move(p); }
  void set_mixer(NanoMixer m) { mixer_ = std::move(m); }

  struct Block {
    bool gdp = true;
    char ffn = '.';  // '.', '-' dense, 'E' MoE
  };
  const std::vector<Block>& blocks() const { return blocks_; }
  double load_seconds() const { return load_s_; }

 private:
  struct Rank;
  void run_block(int b, int M);
  rt::Cluster& cl_;
  NanoOptions opt_;
  std::vector<Block> blocks_;
  std::unique_ptr<rt::Weights> host_;
  std::vector<std::unique_ptr<Rank>> ranks_;
  std::unique_ptr<rt::AllReduce> ar_;
  NanoProbe probe_;
  NanoMixer mixer_;
  int pos_ = 0;
  double load_s_ = 0;
};

}  // namespace b70::model

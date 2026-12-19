// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano forward, see src/model/nano.h.
#include "model/nano.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "b70/gemv_kn.h"
#include "b70/gemv_mx8.h"
#include "b70/gemv_nk.h"
#include "b70/moe_mxfp4.h"
#include "b70/nano_glue.h"

namespace b70::model {
namespace {

using D = NanoDims;
using io::DType;
using pack::Layout;

constexpr int kPartW = D::kD + D::kLatent;  // all-reduce row: mixer partial | latent partial
constexpr int kRouterN = D::kExperts + D::kLatent;
constexpr int kLatHalf = D::kLatent / 2;
constexpr int kFfnHidden = 6144;  // dense FFN hidden per rank (the widest MXFP8 activation)

std::string B(int b) { return "b" + std::to_string(b) + "."; }

}  // namespace

struct Nano::Rank {
  int r = 0;
  sycl::queue* q = nullptr;
  std::unique_ptr<rt::Weights> w;
  std::vector<void*> owned;

  template <typename T>
  T* dev(size_t n) {
    T* p = sycl::malloc_device<T>(n, *q);
    if (!p) throw std::runtime_error("Nano: device allocation failed");
    owned.push_back(p);
    return p;
  }
  const uint16_t* bf(const std::string& name) const { return w->get(name).as<uint16_t>(); }
  const uint8_t* u8(const std::string& name) const { return w->get(name).as<uint8_t>(); }

  struct Mx8 {
    const uint8_t* w = nullptr;
    const uint8_t* s = nullptr;
    int N = 0, K = 0;
  };
  Mx8 mx8(const std::string& name) const {
    const auto& t = w->get(name, Layout::RowMajor, DType::F8_E4M3);
    Mx8 m;
    m.w = t.as<uint8_t>();
    m.s = w->get(name + "_scale", Layout::RowMajor, DType::U8).as<uint8_t>();
    m.N = static_cast<int>(t.meta->dim(0));
    m.K = static_cast<int>(t.meta->dim(1));
    return m;
  }
  struct Kn {
    const uint16_t* w = nullptr;
    int K = 0, N = 0;
  };
  Kn kn(const std::string& name) const {
    const auto& t = w->get(name, Layout::KN, DType::BF16);
    return {t.as<uint16_t>(), static_cast<int>(t.meta->dim(0)), static_cast<int>(t.meta->dim(1))};
  }

  struct Blk {
    const uint16_t *attn_read, *attn_write, *attn_retain, *attn_norm;
    const uint16_t *ffn_read = nullptr, *ffn_write = nullptr, *ffn_retain = nullptr, *ffn_norm = nullptr;
    const uint16_t *sc_read = nullptr, *sc_norm = nullptr;
    Kn router, up_proj;
    const float* router_bias = nullptr;
    const uint8_t *w1 = nullptr, *s1 = nullptr, *w2 = nullptr, *s2 = nullptr;
    const uint16_t* lat_norm = nullptr;
    Mx8 sh1, sh2, ff1, ff2;
  };
  std::vector<Blk> blk;
  const uint16_t *readout = nullptr, *norm = nullptr, *lm_head = nullptr;

  // activations (M <= 8)
  float* S = nullptr;          // [8][3][3072]
  uint16_t* emb = nullptr;     // [8][3072]
  uint16_t* x_mix = nullptr;   // [8][3072]
  uint16_t* x_sc = nullptr;    // [8][3072]
  uint16_t* x_ffn = nullptr;   // [8][3072]
  float* part = nullptr;       // [8 * 3840]: mixer partial [M][3072] then latent partial [M][768]
  float* red = nullptr;        // all-reduce output, same layout
  float* rout = nullptr;       // [8][1280] router logits | latent
  float* topk_w = nullptr;     // [8][10]
  int32_t* topk_ids = nullptr; // [8][10]
  uint16_t* lat = nullptr;     // [8][768]
  uint16_t* latn = nullptr;    // [8][384] this rank's half of RMSNorm(latent)
  uint16_t* hid = nullptr;     // [8][6144] FFN hidden activation
  float* part2 = nullptr;      // [8][3072] FFN partial
  float* u = nullptr;          // [8][3072] all-reduced FFN output
  uint16_t* fin = nullptr;     // [8][3072] final hidden
  float* logits = nullptr;     // [8][131072]
  float* moe_ws = nullptr;
  float* kn_scratch = nullptr;
  uint32_t* kn_ctr = nullptr;
  size_t kn_scratch_n = 0, kn_ctr_n = 0;

  void gemv_kn(const Kn& k, int M, const uint16_t* x, int ldx, float* out, int ldo) {
    gemv_kn::Desc d;
    d.M = M, d.K = k.K, d.N = k.N, d.x = x, d.ldx = ldx, d.w = k.w, d.out = out, d.out_f32 = true, d.ldo = ldo;
    const auto c = gemv_kn::choose(M, k.K, k.N);
    const std::string e = gemv_kn::check(d, c);
    if (!e.empty()) throw std::runtime_error("Nano: gemv_kn " + std::to_string(k.K) + "x" + std::to_string(k.N) + ": " + e);
    if (gemv_kn::scratch_floats(d, c) > kn_scratch_n || gemv_kn::counter_words(d, c) > kn_ctr_n)
      throw std::runtime_error("Nano: gemv_kn scratch too small");
    gemv_kn::run(*q, d, c, kn_scratch, kn_ctr);
  }
  void mx8(const Mx8& m, int M, const uint16_t* x, int ldx, void* y, int ldy, bool y_bf16, float act, const float* add) {
    GemvMx8 d;
    d.M = M, d.K = m.K, d.N = m.N, d.x = x, d.ldx = ldx, d.w = m.w, d.s = m.s, d.y = y, d.ldy = ldy, d.y_bf16 = y_bf16;
    d.act_clamp = act, d.add = add;
    const auto c = gemv_mx8_choose(d);
    if (!gemv_mx8_supported(d, c)) throw std::runtime_error("Nano: gemv_mx8 unsupported shape");
    gemv_mx8(*q, d, c);
  }
};

Nano::Nano(rt::Cluster& cl, const std::string& pack_dir, const NanoOptions& opt) : cl_(cl), opt_(opt) {
  if (cl_.world() != 2) throw std::runtime_error("Nano: needs two ranks");
  const auto t0 = std::chrono::steady_clock::now();
  const std::string prefix = pack_dir + "/nano-95b-a7b.";
  host_ = std::make_unique<rt::Weights>(cl_, prefix + "host.b70pack", -1);
  ar_ = std::make_unique<rt::AllReduce>(cl_, D::kMaxM * kPartW, 2 * D::kBlocks + 4);
  for (int r = 0; r < 2; ++r) {
    auto R = std::make_unique<Rank>();
    R->r = r;
    R->q = &cl_.q[r];
    R->w = std::make_unique<rt::Weights>(cl_, prefix + "rank" + std::to_string(r) + ".b70pack", r);
    auto& W = *R->w;
    if (r == 0) {
      for (int b = 0; W.has(B(b) + "attn_norm"); ++b) {
        Block k;
        k.gdp = W.has(B(b) + "in_proj");
        k.ffn = W.has(B(b) + "router") ? 'E' : W.has(B(b) + "ff_w1") ? '-' : '.';
        blocks_.push_back(k);
      }
      if (static_cast<int>(blocks_.size()) != D::kBlocks) throw std::runtime_error("Nano: pack has " + std::to_string(blocks_.size()) + " blocks");
    }
    R->blk.resize(D::kBlocks);
    for (int b = 0; b < D::kBlocks; ++b) {
      auto& k = R->blk[b];
      const std::string p = B(b);
      k.attn_read = R->bf(p + "attn_read"), k.attn_write = R->bf(p + "attn_write");
      k.attn_retain = R->bf(p + "attn_retain"), k.attn_norm = R->bf(p + "attn_norm");
      if (blocks_[b].ffn == '.') continue;
      k.ffn_read = R->bf(p + "ffn_read"), k.ffn_write = R->bf(p + "ffn_write");
      k.ffn_retain = R->bf(p + "ffn_retain"), k.ffn_norm = R->bf(p + "ffn_norm");
      if (blocks_[b].ffn == 'E') {
        k.sc_read = R->bf(p + "sc_read"), k.sc_norm = R->bf(p + "sc_norm");
        k.router = R->kn(p + "router");
        if (k.router.N != kRouterN) throw std::runtime_error("Nano: router width");
        k.router_bias = W.get(p + "router_bias", Layout::RowMajor, DType::F32).as<float>();
        k.w1 = R->u8(p + "w1"), k.s1 = R->u8(p + "w1_scale"), k.w2 = R->u8(p + "w2"), k.s2 = R->u8(p + "w2_scale");
        k.lat_norm = R->bf(p + "lat_norm");
        k.up_proj = R->kn(p + "up_proj");
        if (k.up_proj.K != kLatHalf) throw std::runtime_error("Nano: pack has a column-split up_proj; repack");
        k.sh1 = R->mx8(p + "sh_w1"), k.sh2 = R->mx8(p + "sh_w2");
      } else {
        k.ff1 = R->mx8(p + "ff_w1"), k.ff2 = R->mx8(p + "ff_w2");
      }
    }
    R->readout = R->bf("readout"), R->norm = R->bf("norm");
    R->lm_head = W.get("output", Layout::RowMajor, DType::BF16).as<uint16_t>();

    const int M = D::kMaxM;
    R->S = R->dev<float>(static_cast<size_t>(M) * 3 * D::kD);
    R->emb = R->dev<uint16_t>(M * D::kD);
    R->x_mix = R->dev<uint16_t>(M * D::kD);
    R->x_sc = R->dev<uint16_t>(M * D::kD);
    R->x_ffn = R->dev<uint16_t>(M * D::kD);
    R->part = R->dev<float>(M * kPartW);
    R->red = R->dev<float>(M * kPartW);
    R->rout = R->dev<float>(M * kRouterN);
    R->topk_w = R->dev<float>(M * D::kTopk);
    R->topk_ids = R->dev<int32_t>(M * D::kTopk);
    R->lat = R->dev<uint16_t>(M * D::kLatent);
    R->latn = R->dev<uint16_t>(M * kLatHalf);
    R->hid = R->dev<uint16_t>(M * kFfnHidden);
    R->part2 = R->dev<float>(M * D::kD);
    R->u = R->dev<float>(M * D::kD);
    R->fin = R->dev<uint16_t>(M * D::kD);
    R->logits = R->dev<float>(static_cast<size_t>(M) * D::kVocabRank);
    MoeMxfp4Shape ms{M, D::kLatent, 2048, D::kExperts, D::kTopk};
    R->moe_ws = static_cast<float*>(static_cast<void*>(R->dev<uint8_t>(moe_mxfp4_workspace_bytes(ms))));
    // gemv_kn scratch: the largest over the shapes used (router, up_proj) and every M
    for (int m = 1; m <= M; ++m)
      for (auto [K, N] : {std::pair{D::kD, kRouterN}, std::pair{kLatHalf, D::kD}}) {
        gemv_kn::Desc d;
        d.M = m, d.K = K, d.N = N;
        const auto c = gemv_kn::choose(m, K, N);
        R->kn_scratch_n = std::max(R->kn_scratch_n, gemv_kn::scratch_floats(d, c));
        R->kn_ctr_n = std::max(R->kn_ctr_n, gemv_kn::counter_words(d, c));
      }
    R->kn_scratch = R->dev<float>(std::max<size_t>(R->kn_scratch_n, 1));
    R->kn_ctr = R->dev<uint32_t>(std::max<size_t>(R->kn_ctr_n, 1));
    R->q->memset(R->kn_ctr, 0, std::max<size_t>(R->kn_ctr_n, 1) * 4);
    R->q->wait();
    ranks_.push_back(std::move(R));
  }
  load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Nano::~Nano() {
  for (auto& R : ranks_) {
    R->q->wait();
    for (void* p : R->owned) sycl::free(p, cl_.ctx);
  }
}

void Nano::reset() { pos_ = 0; }

void Nano::run_block(int b, int M) {
  const Block& bk = blocks_[b];
  // Probes wait on rank 0's queue, so they run only after both ranks' work up to the same
  // all-reduce is submitted (a rank waiting alone would spin against a peer not yet enqueued).
  std::vector<std::function<void()>> pend;
  auto probe = [&](const char* name, int width, char dt, const void* p) {
    if (probe_) pend.push_back([=, this] { probe_(b, name, M, width, dt, p, *ranks_[0]->q); });
  };
  auto flush = [&] {
    for (auto& f : pend) f();
    pend.clear();
  };
  float* lat_red = nullptr;
  // ---- phase A: reads, routed experts, mixer, all-reduce [mixer | latent] ----
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const auto& k = R->blk[b];
    const int r = R->r;
    NanoResidual rd;
    rd.M = M, rd.S = R->S;
    if (b == 0) rd.emb = R->emb;
    rd.read[0] = {k.attn_read, k.attn_norm, R->x_mix, D::kD};
    rd.nreads = 1;
    if (bk.ffn == 'E') rd.read[1] = {k.sc_read, k.sc_norm, R->x_sc, D::kD}, rd.nreads = 2;
    // b > 0: the previous block's FFN write did these reads (fused), except after a block without
    // FFN, whose mixer write does not do the next block's reads.
    if (b == 0 || blocks_[b - 1].ffn == '.') nano_residual(q, rd);
    if (r == 0) {
      probe("mixer_in", D::kD, 'b', R->x_mix);
      if (bk.ffn == 'E') probe("shortcut_in", D::kD, 'b', R->x_sc);
    }
    float* lat_part = R->part + M * D::kD;
    if (bk.ffn == 'E') {
      R->gemv_kn(k.router, M, R->x_sc, D::kD, R->rout, kRouterN);
      NanoRoute ro;
      ro.M = M, ro.y = R->rout, ro.ldy = kRouterN, ro.bias = k.router_bias;
      ro.topk_w = R->topk_w, ro.topk_ids = R->topk_ids, ro.lat = R->lat;
      nano_route(q, ro);
      if (r == 0) {
        probe("router.topk_ids", D::kTopk, 'i', R->topk_ids);
        probe("router.topk_weights", D::kTopk, 'f', R->topk_w);
        probe("moe.latent_in", D::kLatent, 'b', R->lat);
      }
      MoeMxfp4Shape ms{M, D::kLatent, 2048, D::kExperts, D::kTopk};
      MoeMxfp4Args ma{lat_part, R->lat, k.w1, k.s1, k.w2, k.s2, R->topk_w, R->topk_ids, R->moe_ws};
      moe_mxfp4_decode(q, ms, ma);
    } else {
      q.memset(lat_part, 0, static_cast<size_t>(M) * D::kLatent * 4);
    }
    if (!mixer_ || !mixer_(b, r, M, R->x_mix, R->part, q))
      throw std::runtime_error(std::string("Nano: the ") + (bk.gdp ? "GDP" : "sparse MQA") + " mixer is not wired in yet");
    ar_->run(r, 2 * b, R->part, R->red, nullptr, M * kPartW);
    if (r == 0) lat_red = R->red + M * D::kD;
  }
  flush();
  // ---- phase B: mixer write + ffn read, FFN, all-reduce ----
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const auto& k = R->blk[b];
    const int r = R->r;
    NanoResidual wr;
    wr.M = M, wr.S = R->S, wr.u = R->red, wr.ldu = D::kD, wr.write_logit = k.attn_write, wr.retain_logit = k.attn_retain;
    if (bk.ffn != '.') wr.read[0] = {k.ffn_read, k.ffn_norm, R->x_ffn, D::kD}, wr.nreads = 1;
    nano_residual(q, wr);
    if (r == 0) {
      probe("mixer_out", D::kD, 'f', R->red);
      if (bk.ffn != '.') {
        probe("streams_mid", 3 * D::kD, 'f', R->S);
        probe("ffn_in", D::kD, 'b', R->x_ffn);
      } else {
        probe("streams_out", 3 * D::kD, 'f', R->S);
      }
      if (bk.ffn == 'E') probe("moe.routed_latent", D::kLatent, 'f', lat_red);
    }
    if (bk.ffn == '.') continue;
    if (bk.ffn == 'E') {
      NanoNorm nn;
      nn.M = M, nn.n = D::kLatent, nn.xf = R->red + M * D::kD, nn.ldx = D::kLatent, nn.w = k.lat_norm;
      nn.out = R->latn, nn.ldo = kLatHalf, nn.col0 = r * kLatHalf, nn.ncols = kLatHalf;
      nano_rmsnorm(q, nn);
      R->gemv_kn(k.up_proj, M, R->latn, kLatHalf, R->part2, D::kD);
      R->mx8(k.sh1, M, R->x_ffn, D::kD, R->hid, k.sh1.N, true, 16.0f, nullptr);
      R->mx8(k.sh2, M, R->hid, k.sh1.N, R->part2, D::kD, false, 0.f, R->part2);
    } else {
      R->mx8(k.ff1, M, R->x_ffn, D::kD, R->hid, k.ff1.N, true, 16.0f, nullptr);
      R->mx8(k.ff2, M, R->hid, k.ff1.N, R->part2, D::kD, false, 0.f, nullptr);
    }
    ar_->run(r, 2 * b + 1, R->part2, R->u, nullptr, M * D::kD);
  }
  flush();
  if (bk.ffn == '.') return;
  // ---- phase C: FFN write fused with the next block's reads (or the final readout) ----
  for (auto& R : ranks_) {
    const auto& k = R->blk[b];
    NanoResidual fw;
    fw.M = M, fw.S = R->S, fw.u = R->u, fw.ldu = D::kD, fw.write_logit = k.ffn_write, fw.retain_logit = k.ffn_retain;
    if (b + 1 < D::kBlocks) {
      const auto& n = R->blk[b + 1];
      fw.read[0] = {n.attn_read, n.attn_norm, R->x_mix, D::kD};
      fw.nreads = 1;
      if (blocks_[b + 1].ffn == 'E') fw.read[1] = {n.sc_read, n.sc_norm, R->x_sc, D::kD}, fw.nreads = 2;
    } else {
      fw.read[0] = {R->readout, R->norm, R->fin, D::kD};
      fw.nreads = 1;
    }
    nano_residual(*R->q, fw);
    if (R->r == 0) {
      probe("ffn_out", D::kD, 'f', R->u);
      probe("streams_out", 3 * D::kD, 'f', R->S);
    }
  }
  flush();
}

void Nano::step(const int32_t* tokens, int M, int32_t* out_tokens, float* logits) {
  if (M < 1 || M > D::kMaxM) throw std::runtime_error("Nano: M must be 1..8");
  if (pos_ + M > opt_.capacity) throw std::runtime_error("Nano: sequence exceeds capacity");
  // embedding rows from the host file mapping
  const uint16_t* table = host_->get("tok_embeddings").as<uint16_t>();
  std::vector<uint16_t> rows(static_cast<size_t>(M) * D::kD);
  for (int m = 0; m < M; ++m) {
    if (tokens[m] < 0 || tokens[m] >= D::kVocab) throw std::runtime_error("Nano: token out of range");
    std::memcpy(rows.data() + static_cast<size_t>(m) * D::kD, table + static_cast<size_t>(tokens[m]) * D::kD, D::kD * 2);
  }
  for (auto& R : ranks_) R->q->memcpy(R->emb, rows.data(), rows.size() * 2);
  for (auto& R : ranks_) R->q->wait();  // `rows` is pageable host memory

  for (int b = 0; b < D::kBlocks; ++b) run_block(b, M);
  // the final readout: the last block has an FFN, whose write did the read into fin
  if (blocks_.back().ffn == '.') {
    for (auto& R : ranks_) {
      NanoResidual rd;
      rd.M = M, rd.S = R->S, rd.read[0] = {R->readout, R->norm, R->fin, D::kD}, rd.nreads = 1;
      nano_residual(*R->q, rd);
    }
  }
  if (probe_) probe_(-1, "final.hidden", M, D::kD, 'b', ranks_[0]->fin, *ranks_[0]->q);
  for (auto& R : ranks_) {
    GemvBf16 g;
    g.M = M, g.K = D::kD, g.N = D::kVocabRank, g.x = R->fin, g.ldx = D::kD, g.w = R->lm_head;
    g.y = R->logits, g.ldy = D::kVocabRank, g.y_bf16 = false, g.round_bf16 = false;
    gemv_bf16(*R->q, g);
  }
  ar_->end_step(0);
  ar_->end_step(1);
  std::vector<float> host(static_cast<size_t>(M) * D::kVocab);
  for (auto& R : ranks_)
    R->q->ext_oneapi_memcpy2d(host.data() + static_cast<size_t>(R->r) * D::kVocabRank, D::kVocab * 4, R->logits,
                              D::kVocabRank * 4, D::kVocabRank * 4, M);
  for (auto& R : ranks_) R->q->wait();
  ar_->check();
  for (int m = 0; m < M; ++m) {
    const float* l = host.data() + static_cast<size_t>(m) * D::kVocab;
    if (out_tokens) out_tokens[m] = static_cast<int32_t>(std::max_element(l, l + D::kVocab) - l);
  }
  if (logits) std::memcpy(logits, host.data(), host.size() * 4);
  pos_ += M;
}

}  // namespace b70::model

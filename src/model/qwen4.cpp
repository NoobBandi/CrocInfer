// SPDX-License-Identifier: Apache-2.0
#include "model/qwen4.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "b70/attention.h"
#include "b70/gdn.h"
#include "b70/gemv_nk.h"
#include "b70/hyper_connection.h"
#include "b70/moe_decode.h"
#include "b70/moe_glue.h"
#include "b70/ple.h"
#include "b70/qsa.h"

namespace b70::model {

using sycl::event;
using D = Qwen4Dims;
using io::DType;
using pack::Layout;

namespace {

constexpr int kAttnProjN = 4096 + 256 + 256 + 640;  // q+gate (8 heads x 512) | k | v | indexer qk
constexpr int kGdnProjN = 4096 + 2048 + 16 + 16;    // qkv | z | a | b
constexpr int kAttnParts = 32;

std::string L(int l) { return "layers." + std::to_string(l) + "."; }

// dst[n][k] = src[k][n] for a bf16 [K, N] source; dst rows are K long.
event transpose_kn(sycl::queue& q, const uint16_t* src, int K, int N, uint16_t* dst) {
  constexpr int T = 16;
  const size_t gk = (K + T - 1) / T * T, gn = (N + T - 1) / T * T;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint16_t, 2> tile({T, T + 1}, h);
    h.parallel_for(sycl::nd_range<2>({gk, gn}, {T, T}), [=](sycl::nd_item<2> it) {
      const int k = it.get_global_id(0), n = it.get_global_id(1);
      const int lk = it.get_local_id(0), ln = it.get_local_id(1);
      if (k < K && n < N) tile[lk][ln] = src[static_cast<size_t>(k) * N + n];
      sycl::group_barrier(it.get_group());
      const int k2 = it.get_group(0) * T + ln, n2 = it.get_group(1) * T + lk;
      if (k2 < K && n2 < N) dst[static_cast<size_t>(n2) * K + k2] = tile[ln][lk];
    });
  });
}

}  // namespace

struct Qwen4::Rank {
  int r;
  sycl::queue* q;
  std::unique_ptr<rt::Weights> w;
  std::vector<void*> owned;

  template <typename T>
  T* dev(size_t n) {
    T* p = sycl::malloc_device<T>(n, *q);
    if (!p) throw std::runtime_error("Qwen4: device allocation failed");
    owned.push_back(p);
    return p;
  }
  const uint16_t* bf(const std::string& name) const { return w->get(name).as<uint16_t>(); }
  // Source-orientation [N][K] copy of a KN bf16 projection (rows appended at dst).
  void nk_into(const std::string& name, uint16_t* dst, int expect_k) {
    const auto& t = w->get(name, Layout::KN, DType::BF16);
    const int K = static_cast<int>(t.meta->dim(0)), N = static_cast<int>(t.meta->dim(1));
    if (K != expect_k) throw std::runtime_error("Qwen4: " + name + " has K " + std::to_string(K));
    transpose_kn(*q, t.as<uint16_t>(), K, N, dst);
  }
  int kn_n(const std::string& name) const { return static_cast<int>(w->get(name).meta->dim(1)); }
  uint16_t* nk(const std::string& name, int expect_k) {
    uint16_t* p = dev<uint16_t>(static_cast<size_t>(kn_n(name)) * expect_k);
    nk_into(name, p, expect_k);
    return p;
  }
  uint16_t* nk_cat(const std::vector<std::string>& names, int K, int* n_total = nullptr) {
    int n = 0;
    for (auto& s : names) n += kn_n(s);
    uint16_t* p = dev<uint16_t>(static_cast<size_t>(n) * K);
    int off = 0;
    for (auto& s : names) {
      nk_into(s, p + static_cast<size_t>(off) * K, K);
      off += kn_n(s);
    }
    if (n_total) *n_total = n;
    return p;
  }

  struct Layer {
    HcWeights attn_hc, mlp_hc;
    // GDN
    uint16_t* w_in = nullptr;  // [kGdnProjN][2048] or attention [kAttnProjN][2048]
    const uint16_t *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
    float* state = nullptr;
    uint16_t* conv_state = nullptr;
    // attention
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr, *ikeys = nullptr, *pooled = nullptr;
    uint16_t* w_out = nullptr;  // out_proj / o_proj [2048][2048]
    // MoE
    uint16_t *wcat = nullptr, *wdown = nullptr;
    const uint8_t *w13 = nullptr, *w2 = nullptr;
    const float *s13 = nullptr, *s2 = nullptr;
  } layer[D::kLayers];
  HcWeights final_hc;
  PleWeights ple;
  PleHashParams hp;
  PleState ple_st;
  PleScratch ple_sc;
  const uint16_t* embed = nullptr;
  uint16_t* lm_head = nullptr;
  uint16_t* rope = nullptr;

  // activations / scratch
  int32_t *tok = nullptr, *pos = nullptr, *sampled = nullptr;
  uint32_t* flags = nullptr;
  uint16_t *h = nullptr, *mixed = nullptr, *proj = nullptr, *core = nullptr, *y = nullptr, *qrope = nullptr,
           *moe_out = nullptr;
  float *inj = nullptr, *part = nullptr, *attn_scr = nullptr, *topk_w = nullptr, *shared = nullptr,
        *moe_ws = nullptr, *logits = nullptr;
  uint32_t* attn_ctr = nullptr;
  float* router_logits = nullptr;
  int32_t *topk_ids = nullptr, *sel_blocks = nullptr, *sel_count = nullptr;
  HcScratch hcs;
  QsaScratch qs;
  void *gdn_ws = nullptr, *glue_ws = nullptr, *cand_ws = nullptr;

  ~Rank() {
    for (void* p : owned) sycl::free(p, *q);
  }
};

Qwen4::Qwen4(rt::Cluster& cl, const std::string& pack_dir, const Qwen4Options& opt) : cl_(cl), opt_(opt) {
  if (cl_.world() != 2) throw std::runtime_error("Qwen4: needs two ranks");
  if (opt_.capacity % 64 || opt_.capacity > kQsaMaxCapacity) throw std::runtime_error("Qwen4: bad capacity");
  auto t0 = std::chrono::steady_clock::now();
  const std::string prefix = pack_dir + "/qwen4-35b-a3b.";
  host_ = std::make_unique<rt::Weights>(cl_, prefix + "host.b70pack", -1);
  ar_ = std::make_unique<rt::AllReduce>(cl_, D::kMaxM * D::kHidden, 2 * D::kLayers);
  for (int r = 0; r < 2; ++r) {
    rec_[r] = sycl::malloc_host<uint32_t>(D::kMaxM * kLmRecordWords, cl_.ctx);
  }
  tok_host_ = sycl::malloc_host<int32_t>(2 * D::kMaxM, cl_.ctx);
  score_host_ = sycl::malloc_host<float>(2 * D::kMaxM * 3, cl_.ctx);

  const int cap = opt_.capacity;
  const auto rope_host = rope_table_bf16(cap);
  for (int r = 0; r < 2; ++r) {
    auto R = std::make_unique<Rank>();
    R->r = r;
    R->q = &cl_.q[r];
    R->w = std::make_unique<rt::Weights>(cl_, prefix + "rank" + std::to_string(r) + ".b70pack", r);
    auto& q = *R->q;
    auto hc = [&](const std::string& p, bool inject) {
      HcWeights h;
      h.norm_w = R->bf(p + "hc_norm.weight");
      h.down = R->nk(p + "input_mix_weight_down.weight", D::kStream);  // [256][8192]
      h.up = R->nk(p + "input_mix_weight_up.weight", 256);             // [8192][256]
      h.inject = inject ? R->nk(p + "block_inject_weight.weight", D::kStream) : nullptr;
      return h;
    };
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      const std::string p = L(l);
      Ly.attn_hc = hc(p + "attn_hyper_connection.", true);
      Ly.mlp_hc = hc(p + "mlp_hyper_connection.", true);
      if (D::is_attention(l)) {
        const std::string a = p + "self_attn.";
        int n = 0;
        Ly.w_in = R->nk_cat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight",
                             a + "indexer.index_qk_proj.weight"}, D::kHidden, &n);
        if (n != kAttnProjN) throw std::runtime_error("Qwen4: attention projection width " + std::to_string(n));
        Ly.w_out = R->nk(a + "o_proj.weight", D::kHidden);
        Ly.q_norm = R->bf(a + "q_norm.weight");
        Ly.k_norm = R->bf(a + "k_norm.weight");
        Ly.iq_norm = R->bf(a + "indexer.q_layernorm.weight");
        Ly.ik_norm = R->bf(a + "indexer.k_layernorm.weight");
        Ly.kc = R->dev<uint16_t>(static_cast<size_t>(cap) * 256);
        Ly.vc = R->dev<uint16_t>(static_cast<size_t>(cap) * 256);
        Ly.ikeys = R->dev<uint16_t>(static_cast<size_t>(cap) * 128);
        Ly.pooled = R->dev<uint16_t>(static_cast<size_t>(cap / 4) * 128);
      } else {
        const std::string a = p + "linear_attn.";
        int n = 0;
        Ly.w_in = R->nk_cat({a + "in_proj_qkv.weight", a + "in_proj_z.weight", a + "in_proj_a.weight",
                             a + "in_proj_b.weight"}, D::kHidden, &n);
        if (n != kGdnProjN) throw std::runtime_error("Qwen4: GDN projection width " + std::to_string(n));
        Ly.w_out = R->nk(a + "out_proj.weight", D::kHidden);
        Ly.conv_w = R->bf(a + "conv1d.weight");
        Ly.A_log = R->bf(a + "A_log");
        Ly.dt_bias = R->bf(a + "dt_bias");
        Ly.gnorm = R->bf(a + "norm.weight");
        Ly.state = R->dev<float>(16 * 128 * 128);
        Ly.conv_state = R->dev<uint16_t>(3 * 4096);
      }
      const std::string m = p + "mlp.";
      int n = 0;
      Ly.wcat = R->nk_cat({m + "gate.weight", m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight",
                           m + "shared_expert_gate.weight"}, D::kHidden, &n);
      if (n != 256 + 2 * 256 + 1) throw std::runtime_error("Qwen4: MoE glue width " + std::to_string(n));
      Ly.wdown = R->nk(m + "shared_expert.down_proj.weight", 256);  // [2048][256]
      Ly.w13 = R->w->get(m + "experts.w13", Layout::EKN, DType::F8_E4M3).as<uint8_t>();
      Ly.s13 = R->w->get(m + "experts.s13", Layout::EKNBlockScale, DType::F32).as<float>();
      Ly.w2 = R->w->get(m + "experts.w2", Layout::EKN, DType::F8_E4M3).as<uint8_t>();
      Ly.s2 = R->w->get(m + "experts.s2", Layout::EKNBlockScale, DType::F32).as<float>();
    }
    R->final_hc = hc("hyper_connection_mixer.", false);
    R->embed = R->bf("embed_tokens.weight");
    R->lm_head = R->nk("lm_head.weight", D::kHidden);  // [124160][2048]

    // PLE (layer 1): weights replicated, n-gram table in host USM.
    {
      const std::string p = L(D::kPleLayer) + "ple.";
      auto& P = R->ple;
      P.table = host_->get(p + "ple_embedding.ngram_embedding.weight").as<uint8_t>();
      const auto& sc = host_->get(p + "ple_embedding.ngram_embedding.weight_scale");
      uint16_t sbits;
      std::memcpy(&sbits, sc.meta->data, 2);
      const uint32_t fbits = static_cast<uint32_t>(sbits) << 16;
      std::memcpy(&P.scale, &fbits, 4);
      P.key_proj = R->nk(p + "key_proj.weight", D::kHidden);    // [8192][2048]
      P.value_proj = R->nk(p + "value_proj.weight", D::kHidden);  // [2048][2048]
      P.norm_key = R->bf(p + "norm_key.weight");
      P.norm_query = R->bf(p + "norm_query.weight");
      P.norm_conv = R->bf(p + "norm_conv.weight");
      P.conv_w = R->bf(p + "conv1d.weight");
      R->hp = ple_hash_params(D::kVocab, 10000000, 512, 1234, 0, D::kEos);
      const auto& mult = host_->get(p + "ple_embedding.layer_multipliers");
      for (int i = 0; i < 3; ++i) {
        int64_t v;
        std::memcpy(&v, mult.meta->data + 8 * i, 8);
        if (static_cast<uint64_t>(v) != R->hp.mult[i]) throw std::runtime_error("Qwen4: PLE hash multipliers differ");
      }
      R->ple_st.ctx = R->dev<int32_t>(2);
      R->ple_st.conv = R->dev<uint16_t>(9 * D::kStream);
      auto& S = R->ple_sc;
      S.ids = R->dev<int32_t>(8 * 16);
      S.ctx_next = R->dev<int32_t>(2);
      S.emb = R->dev<uint16_t>(8 * 2048);
      S.kv = R->dev<uint16_t>(8 * (D::kStream + 2048));
      S.gv = R->dev<uint16_t>(8 * D::kStream);
      S.gvn = R->dev<uint16_t>(8 * D::kStream);
      S.part = R->dev<float>(ple_part_floats());
      S.counters = R->dev<uint32_t>(ple_counter_words());
      q.memset(S.counters, 0, ple_counter_words() * 4);
    }

    // activations and scratch
    const int M8 = D::kMaxM;
    R->tok = R->dev<int32_t>(M8);
    R->pos = R->dev<int32_t>(M8);
    R->sampled = R->dev<int32_t>(M8);
    R->flags = R->dev<uint32_t>(M8);
    R->h = R->dev<uint16_t>(M8 * D::kStream);
    R->mixed = R->dev<uint16_t>(M8 * D::kHidden);
    R->inj = R->dev<float>(M8 * 4);
    R->proj = R->dev<uint16_t>(static_cast<size_t>(M8) * std::max(kAttnProjN, kGdnProjN));
    R->core = R->dev<uint16_t>(M8 * D::kHidden);
    R->part = R->dev<float>(M8 * D::kHidden);
    R->y = R->dev<uint16_t>(M8 * D::kHidden);
    R->qrope = R->dev<uint16_t>(M8 * 8 * 256);
    R->moe_out = R->dev<uint16_t>(M8 * D::kHidden);
    R->hcs.normed = R->dev<uint16_t>(M8 * D::kStream);
    R->hcs.act = R->dev<uint16_t>(M8 * 256);
    R->hcs.part = R->dev<float>(hc_part_floats());
    R->hcs.counters = R->dev<uint32_t>(hc_counter_words());
    q.memset(R->hcs.counters, 0, hc_counter_words() * 4);
    R->attn_scr = R->dev<float>(attn_scratch_floats(M8, kAttnParts));
    R->attn_ctr = R->dev<uint32_t>(attn_counter_words(M8));
    q.memset(R->attn_ctr, 0, attn_counter_words(M8) * 4);
    R->qs.q = R->dev<uint16_t>(8 * 4 * 128);
    R->qs.scores = R->dev<float>(static_cast<size_t>(8) * (cap / 4));
    R->qs.hist = R->dev<uint32_t>(qsa_hist_words());
    R->qs.state = R->dev<int32_t>(8 * 4);
    R->qs.counters = R->dev<uint32_t>(qsa_counter_words());
    q.memset(R->qs.hist, 0, qsa_hist_words() * 4);
    q.memset(R->qs.counters, 0, qsa_counter_words() * 4);
    R->sel_blocks = R->dev<int32_t>(M8 * kQsaTopBlocks);
    R->sel_count = R->dev<int32_t>(M8);
    {
      GdnShape gs{M8};
      R->gdn_ws = R->dev<uint8_t>(gdn_workspace_bytes(gs));
      q.memset(R->gdn_ws, 0, gdn_counter_bytes(gs));
    }
    MoeGlueShape gls;
    gls.M = M8;
    R->glue_ws = R->dev<uint8_t>(moe_glue_workspace_bytes(gls));
    R->topk_w = R->dev<float>(M8 * 8);
    R->router_logits = R->dev<float>(M8 * 256);
    R->topk_ids = R->dev<int32_t>(M8 * 8);
    R->shared = R->dev<float>(M8 * D::kHidden);
    MoeDecodeShape ms{M8, D::kHidden, 512, D::kHidden, 256, 8};
    R->moe_ws = R->dev<float>(moe_decode_workspace_bytes(ms) / sizeof(float) + 1);
    R->logits = R->dev<float>(static_cast<size_t>(M8) * D::kVocabRank);
    R->cand_ws = R->dev<uint8_t>(lm_candidates_workspace_bytes(M8, D::kVocabRank));
    R->rope = R->dev<uint16_t>(rope_host.size());
    q.memcpy(R->rope, rope_host.data(), rope_host.size() * 2);
    q.wait();
    ranks_.push_back(std::move(R));
  }
  reset();
  load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4::~Qwen4() {
  for (auto& q : cl_.q) q.wait();
  ranks_.clear();
  for (auto* p : rec_)
    if (p) sycl::free(p, cl_.ctx);
  if (tok_host_) sycl::free(tok_host_, cl_.ctx);
  if (score_host_) sycl::free(score_host_, cl_.ctx);
}

void Qwen4::reset() {
  for (auto& R : ranks_) {
    auto& q = *R->q;
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      if (Ly.state) q.memset(Ly.state, 0, 16 * 128 * 128 * sizeof(float));
      if (Ly.conv_state) q.memset(Ly.conv_state, 0, 3 * 4096 * 2);
    }
    q.memset(R->ple_st.conv, 0, 9 * D::kStream * 2);
    const int32_t ctx0[2] = {D::kEos, D::kEos};
    q.memcpy(R->ple_st.ctx, ctx0, 8);
    q.wait();
  }
  pos_ = 0;
  step_no_ = 0;
}

void Qwen4::step(const int32_t* tokens, int M, const LmSampleParams& sp_in, int32_t* out_tokens) {
  if (M < 1 || M > D::kMaxM) throw std::runtime_error("Qwen4::step: M must be 1..8");
  if (pos_ + M > opt_.capacity) throw std::runtime_error("Qwen4::step: sequence exceeds capacity");
  int32_t pos_host[D::kMaxM];
  for (int m = 0; m < M; ++m) pos_host[m] = pos_ + m;
  LmSampleParams sp = sp_in;
  sp.step = step_no_;

  // Embedding: the stream starts as the token embedding repeated over the 4 hyper-connection streams.
  for (auto& R : ranks_) {
    auto& q = *R->q;
    q.memcpy(R->tok, tokens, M * 4);
    q.memcpy(R->pos, pos_host, M * 4);
    const uint16_t* emb = R->embed;
    const int32_t* tok = R->tok;
    uint16_t* h = R->h;
    q.parallel_for(sycl::range<2>(M, D::kStream / 8), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1] * 8;
      const size_t src = static_cast<size_t>(tok[m]) * D::kHidden + (c % D::kHidden);
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(h + static_cast<size_t>(m) * D::kStream + c) =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(emb + src);
    });
  }

  for (int l = 0; l < D::kLayers; ++l) {
    for (auto& R : ranks_) {
      auto& q = *R->q;
      auto& Ly = R->layer[l];
      const int r = R->r;
      if (l == D::kPleLayer) ple_forward(q, M, R->tok, R->h, R->ple, R->hp, R->ple_st, R->ple_sc);

      // ---- mixer ----
      hc_forward(q, M, Ly.attn_hc, R->h, R->hcs, R->mixed, R->inj);
      if (probe_ && r == 0) probe_(l, "attn_mixed", M, D::kHidden, R->mixed, q);
      GemvBf16 gi;
      gi.M = M;
      gi.K = D::kHidden;
      gi.x = R->mixed;
      gi.ldx = D::kHidden;
      gi.w = Ly.w_in;
      gi.y = R->proj;
      gi.y_bf16 = true;
      gi.round_bf16 = true;
      if (D::is_attention(l)) {
        gi.N = kAttnProjN;
        gi.ldy = kAttnProjN;
        gemv_bf16(q, gi);
        QsaDesc qd;
        qd.M = M;
        qd.pos = R->pos;
        qd.qk = R->proj + 4608;
        qd.ldqk = kAttnProjN;
        qd.q_norm_w = Ly.iq_norm;
        qd.k_norm_w = Ly.ik_norm;
        qd.rope = R->rope;
        qd.keys = Ly.ikeys;
        qd.pooled = Ly.pooled;
        qd.capacity = opt_.capacity;
        qd.s = R->qs;
        qd.sel_blocks = R->sel_blocks;
        qd.sel_ld = kQsaTopBlocks;
        qd.sel_count = R->sel_count;
        if (const char* e = qsa_check(qd); e && *e) throw std::runtime_error(std::string("Qwen4: qsa: ") + e);
        qsa_select(q, qd);
        AttnPrepDesc pd;
        pd.M = M;
        pd.pos = R->pos;
        pd.qg = R->proj;
        pd.ldqg = kAttnProjN;
        pd.k = R->proj + 4096;
        pd.ldk = kAttnProjN;
        pd.v = R->proj + 4352;
        pd.ldv = kAttnProjN;
        pd.q_norm_w = Ly.q_norm;
        pd.k_norm_w = Ly.k_norm;
        pd.rope = R->rope;
        pd.q_out = R->qrope;
        pd.k_cache = Ly.kc;
        pd.v_cache = Ly.vc;
        attn_prep(q, pd);
        AttnSelection sel{R->sel_blocks, R->sel_count, kQsaTopBlocks};
        AttnDesc ad;
        ad.M = M;
        ad.pos = R->pos;
        ad.q = R->qrope;
        ad.gate = R->proj + 256;
        ad.ldg = kAttnProjN;
        ad.k_cache = Ly.kc;
        ad.v_cache = Ly.vc;
        ad.sel = &sel;
        ad.out = R->core;
        ad.parts = kAttnParts;
        ad.scratch = R->attn_scr;
        ad.counters = R->attn_ctr;
        attention(q, ad);
      } else {
        gi.N = kGdnProjN;
        gi.ldy = kGdnProjN;
        gemv_bf16(q, gi);
        GdnShape gs{M};
        GdnArgs ga{};
        ga.qkv = R->proj;
        ga.ld_qkv = kGdnProjN;
        ga.z = R->proj + 4096;
        ga.ld_z = kGdnProjN;
        ga.a = R->proj + 6144;
        ga.ld_a = kGdnProjN;
        ga.b = R->proj + 6160;
        ga.ld_b = kGdnProjN;
        ga.conv_w = Ly.conv_w;
        ga.A_log = Ly.A_log;
        ga.dt_bias = Ly.dt_bias;
        ga.norm_w = Ly.gnorm;
        ga.conv_state = Ly.conv_state;
        ga.state = Ly.state;
        ga.out = R->core;
        ga.ld_out = D::kHidden;
        ga.workspace = R->gdn_ws;
        gdn_forward(q, gs, ga);
      }
      GemvBf16 go;
      go.M = M;
      go.K = D::kHidden;
      go.N = D::kHidden;
      go.x = R->core;
      go.ldx = D::kHidden;
      go.w = Ly.w_out;
      go.y = R->part;
      go.ldy = D::kHidden;
      go.y_bf16 = false;
      go.round_bf16 = false;
      gemv_bf16(q, go);
      ar_->run(r, 2 * l, R->part, nullptr, R->y, M * D::kHidden);
      hc_combine(q, M, R->h, R->y, R->inj, R->h);

    }
    // Both ranks' mixer work (and its all-reduce) is submitted: probes may now wait on rank 0.
    if (probe_) probe_(l, "mixer_out", M, D::kHidden, ranks_[0]->y, *ranks_[0]->q);
    for (auto& R : ranks_) {
      auto& q = *R->q;
      auto& Ly = R->layer[l];
      const int r = R->r;
      // ---- MoE ----
      hc_forward(q, M, Ly.mlp_hc, R->h, R->hcs, R->mixed, R->inj);
      if (probe_ && r == 0) probe_(l, "mlp_mixed", M, D::kHidden, R->mixed, q);
      MoeGlueShape gls;
      gls.M = M;
      MoeGlueArgs ga{R->mixed, D::kHidden, Ly.wcat, Ly.wdown, R->topk_w, R->topk_ids, R->shared, R->glue_ws};
      if (route_) ga.logits_out = R->router_logits;
      moe_glue(q, gls, ga);
      if (route_) {
        int32_t ids[D::kMaxM * 8];
        float wts[D::kMaxM * 8];
        float lg[D::kMaxM * 256];
        q.memcpy(lg, R->router_logits, M * 256 * 4).wait();
        if (route_(l, M, lg, ids, wts)) {
          q.memcpy(R->topk_ids, ids, M * 8 * 4);
          q.memcpy(R->topk_w, wts, M * 8 * 4);
          q.wait();
        }
      }
      MoeDecodeShape ms{M, D::kHidden, 512, D::kHidden, 256, 8};
      MoeDecodeArgs ma{R->moe_out, R->mixed, nullptr, Ly.w13, Ly.s13, Ly.w2, Ly.s2, R->topk_w, R->topk_ids,
                       R->moe_ws, R->shared};
      moe_decode(q, ms, ma);
      ar_->run_bf16in(r, 2 * l + 1, R->moe_out, nullptr, R->y, M * D::kHidden);
      hc_combine(q, M, R->h, R->y, R->inj, R->h);
    }
    if (probe_) probe_(l, "moe_out", M, D::kHidden, ranks_[0]->y, *ranks_[0]->q);
    if (hook_) hook_(l, M, ranks_[0]->h, *ranks_[0]->q);
  }

  // ---- head ----
  event cand[2];
  for (auto& R : ranks_) {
    auto& q = *R->q;
    hc_forward(q, M, R->final_hc, R->h, R->hcs, R->mixed, R->inj);
    GemvBf16 gl;
    gl.M = M;
    gl.K = D::kHidden;
    gl.N = D::kVocabRank;
    gl.x = R->mixed;
    gl.ldx = D::kHidden;
    gl.w = R->lm_head;
    gl.y = R->logits;
    gl.ldy = D::kVocabRank;
    gl.y_bf16 = false;
    gl.round_bf16 = true;
    gemv_bf16(q, gl);
    if (score_tgt_) {
      // One work-group per row: max and sum exp over this rank's vocab half, plus the target's logit.
      int32_t tg[D::kMaxM];
      for (int m = 0; m < M; ++m) tg[m] = score_tgt_[m] - R->r * D::kVocabRank;
      int32_t* dtg = R->sampled;  // free until lm_sample
      q.memcpy(dtg, tg, M * 4);
      const float* lg = R->logits;
      float* out = score_host_ + R->r * D::kMaxM * 3;
      constexpr int WG = 1024;
      q.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
        const int m = it.get_group(0), lid = it.get_local_id(0);
        const float* row = lg + static_cast<size_t>(m) * D::kVocabRank;
        float mx = -INFINITY;
        for (int i = lid; i < D::kVocabRank; i += WG) mx = sycl::fmax(mx, row[i]);
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float se = 0;
        for (int i = lid; i < D::kVocabRank; i += WG) se += sycl::exp(row[i] - mx);
        se = sycl::reduce_over_group(it.get_group(), se, sycl::plus<float>());
        if (lid == 0) {
          const int t = dtg[m];
          out[m * 3 + 0] = mx;
          out[m * 3 + 1] = se;
          out[m * 3 + 2] = (t >= 0 && t < D::kVocabRank) ? row[t] : -INFINITY;
        }
      });
    }
    LmCandArgs ca;
    ca.M = M;
    ca.N = D::kVocabRank;
    ca.logits = R->logits;
    ca.ld = D::kVocabRank;
    ca.id_base = R->r * D::kVocabRank;
    ca.record = rec_[R->r];
    ca.workspace = R->cand_ws;
    cand[R->r] = lm_candidates(q, ca, sp);
    ar_->end_step(R->r);
  }
  for (auto& R : ranks_) {
    auto& q = *R->q;
    q.ext_oneapi_submit_barrier({cand[1 - R->r]});
    lm_sample(q, M, rec_[0], rec_[1], sp, R->sampled, R->flags);
    q.memcpy(tok_host_ + R->r * D::kMaxM, R->sampled, M * 4);
  }
  for (auto& q : cl_.q) q.wait();
  ar_->check();
  if (score_tgt_) {
    for (int m = 0; m < M; ++m) {
      const float* a = score_host_ + m * 3;
      const float* b = score_host_ + D::kMaxM * 3 + m * 3;
      const double mx = std::max(a[0], b[0]);
      const double lse = mx + std::log(a[1] * std::exp(a[0] - mx) + b[1] * std::exp(b[0] - mx));
      score_out_[m] = static_cast<float>(std::max(a[2], b[2]) - lse);
    }
    score_tgt_ = nullptr;
    score_out_ = nullptr;
  }
  for (int m = 0; m < M; ++m) {
    if (tok_host_[m] != tok_host_[D::kMaxM + m]) throw std::runtime_error("Qwen4: ranks picked different tokens");
    out_tokens[m] = tok_host_[m];
  }
  pos_ += M;
  ++step_no_;
}

}  // namespace b70::model

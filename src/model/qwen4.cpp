// SPDX-License-Identifier: Apache-2.0
#include "model/qwen4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "crocinfer/attention.h"
#include "crocinfer/gdn.h"
#include "crocinfer/gemm.h"
#include "crocinfer/gemv_nk.h"
#include "crocinfer/linear.h"
#include "model/hc_kn.h"
#include "kernels/dev_util.h"
#include "crocinfer/hyper_connection.h"
#include "crocinfer/moe_decode.h"
#include "crocinfer/moe_glue.h"
#include "crocinfer/moe_mxfp4.h"
#include "crocinfer/moe_prefill.h"
#include "crocinfer/ple.h"
#include "crocinfer/qsa.h"
#include "crocinfer/rmsnorm.h"

namespace crocinfer::model {

using sycl::event;
using D = Qwen4Dims;
using io::DType;
using pack::Layout;

namespace {

constexpr int kAttnParts = 32;

// What one card holds: at TP = 2 each rank has half of the heads, of the expert and shared-expert
// intermediate columns and of the vocabulary; on one card (g = 2) it holds all of them. Projection
// outputs are concatenated per layer in the pack's column order.
struct PerCard {
  int g = 1;  // halves of the model on this card: 1 (two cards) or 2 (one card)
  int kv() const { return g; }                  // KV heads (8 query heads each)
  int k_off() const { return g * 4096; }        // attention projection: q+gate (8 heads x 512 per KV head)
  int v_off() const { return k_off() + g * 256; }  // | k | v
  int qk_off() const { return v_off() + g * 256; }  // | indexer qk (640, replicated)
  int attn_n() const { return qk_off() + 640; }
  int core() const { return g * 2048; }         // attention / GDN output width (o_proj / out_proj K)
  int hk() const { return 8 * g; }              // GDN key heads
  int hv() const { return 16 * g; }             // GDN value heads
  int gdn_c() const { return g * 4096; }        // GDN conv channels q | k | v
  int a_off() const { return gdn_c() + core(); }  // GDN projection: qkv | z | a | b
  int b_off() const { return a_off() + hv(); }
  int gdn_n() const { return b_off() + hv(); }
  int is() const { return g * 256; }            // shared expert and routed expert intermediate
  int glue_ld() const { return 272 + 2 * is(); }  // router (256) | sgate | pad, gate | up
  int vocab() const { return g * D::kVocabRank; }  // lm_head rows: one or two vocab halves
  size_t state_floats() const { return static_cast<size_t>(hv()) * 128 * 128; }
  size_t conv_elems() const { return static_cast<size_t>(3) * gdn_c(); }
  GdnShape gdn(int T) const {
    GdnShape s{T};
    s.Hk = hk(), s.Hv = hv();
    return s;
  }
  // MXFP4 routed experts: 256 experts, top-8, hidden 2048, this card's intermediate columns, SwiGLU.
  MoeMxfp4Shape mx4(int M) const { return MoeMxfp4Shape{M, 2048, is(), 256, 8, 16.0f, true}; }
  MoeDecodeShape fp8(int M) const { return MoeDecodeShape{M, D::kHidden, 2 * is(), D::kHidden, 256, 8}; }
};

// The routed experts of M rows -> out = bf16(experts + shared * sgate): MXFP4 (moe_mxfp4, packs made
// with --experts-mxfp4) or FP8 (moe_decode, or moe_prefill for a prefill micro-batch).
template <class Layer>
sycl::event routed_experts(sycl::queue& q, const PerCard& pc, const Layer& Ly, bool mx4, bool prefill, int M, uint16_t* out,
                           const uint16_t* x, const float* topk_w, const int32_t* ids, void* ws, const float* shared,
                           const float* sgate) {
  if (mx4) {
    MoeMxfp4Args a{nullptr, x, Ly.mx_w1, Ly.mx_s1, Ly.mx_w2, Ly.mx_s2, topk_w, ids, static_cast<float*>(ws)};
    a.out_bf16 = out, a.add = shared, a.add_scale = sgate;
    return prefill ? moe_mxfp4_prefill(q, pc.mx4(M), a) : moe_mxfp4_decode(q, pc.mx4(M), a);
  }
  const MoeDecodeShape ms = pc.fp8(M);
  MoeDecodeArgs ma{out, x, nullptr, Ly.w13, Ly.s13, Ly.w2, Ly.s2, topk_w, ids, static_cast<float*>(ws), shared, sgate};
  return prefill ? moe_prefill(q, ms, ma, 2048) : moe_decode(q, ms, ma);
}
constexpr int kGdnLayers = 30;
constexpr int kPfSites = 4;     // prefill all-reduce sites, used in a ring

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

// dst[n][k] = bf16(e4m3(src[k][n]) * scale[n]) for an FP8 [K, N] source with per-column scales.
event dequant_transpose_kn(sycl::queue& q, const uint8_t* src, const float* scale, int K, int N, uint16_t* dst) {
  return q.parallel_for(sycl::range<2>(N, K), [=](sycl::id<2> i) {
    const int n = i[0], k = i[1];
    const uint32_t b = src[static_cast<size_t>(k) * N + n];
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? sycl::ldexp(1.0f + m * 0.125f, static_cast<int>(e) - 7) : sycl::ldexp(m * 0.125f, -6);
    if (b & 0x80u) v = -v;
    dst[static_cast<size_t>(n) * K + k] = dev::float_to_bf16(v * scale[n]);
  });
}

}  // namespace

struct Qwen4::Rank {
  int r;
  PerCard pc;
  sycl::queue* q;
  std::unique_ptr<rt::Weights> w;
  std::vector<void*> owned;

  template <typename T>
  T* dev(size_t n) {
    T* p = sycl::malloc_device<T>(n, *q);
    if (!p) throw std::runtime_error(rt::device_alloc_error("Qwen4", r, n * sizeof(T)));
    owned.push_back(p);
    return p;
  }
  const uint16_t* bf(const std::string& name) const { return w->get(name).as<uint16_t>(); }
  // Source-orientation [N][K] copy of a KN bf16 projection (rows appended at dst).
  // FP8 sources (dense-FP8 pack) are dequantised with their per-column scales.
  void nk_into(const std::string& name, uint16_t* dst, int expect_k) {
    const auto& t = w->get(name);
    if (t.meta->layout != Layout::KN) throw std::runtime_error("Qwen4: " + name + " is not KN");
    const int K = static_cast<int>(t.meta->dim(0)), N = static_cast<int>(t.meta->dim(1));
    if (K != expect_k) throw std::runtime_error("Qwen4: " + name + " has K " + std::to_string(K));
    if (t.meta->dtype == DType::F8_E4M3)
      dequant_transpose_kn(*q, t.as<uint8_t>(), w->get(name + "_scale", Layout::KNColScale, DType::F32).as<float>(), K,
                           N, dst);
    else
      transpose_kn(*q, w->get(name, Layout::KN, DType::BF16).as<uint16_t>(), K, N, dst);
  }

  // Projections read in the pack's KN layout. Several of one dtype concatenated along N (one GEMV).
  size_t lin_part = 0, lin_ctr = 0;
  Linear lin_cat(const std::vector<std::string>& names, int K) {
    Linear l;
    l.K = K;
    std::vector<const rt::Tensor*> ts;
    for (auto& nm : names) {
      ts.push_back(&w->get(nm));
      const auto* m = ts.back()->meta;
      if (m->layout != Layout::KN || m->dim(0) != K) throw std::runtime_error("Qwen4: " + nm + " is not KN with K " + std::to_string(K));
      if (m->dtype != ts[0]->meta->dtype) throw std::runtime_error("Qwen4: mixed dtypes in " + nm);
      l.N += static_cast<int>(m->dim(1));
    }
    const bool f8 = ts[0]->meta->dtype == DType::F8_E4M3;
    const size_t es = f8 ? 1 : 2;
    if (names.size() == 1) {
      l.w = ts[0]->ptr;
      if (f8) l.scale = w->get(names[0] + "_scale", Layout::KNColScale, DType::F32).as<float>();
    } else {
      uint8_t* dst = dev<uint8_t>(static_cast<size_t>(K) * l.N * es);
      float* sc = f8 ? dev<float>(l.N) : nullptr;
      size_t off = 0;
      for (size_t i = 0; i < ts.size(); ++i) {
        const size_t n = ts[i]->meta->dim(1);
        q->ext_oneapi_memcpy2d(dst + off * es, l.N * es, ts[i]->ptr, n * es, n * es, K);
        if (f8) q->memcpy(sc + off, w->get(names[i] + "_scale", Layout::KNColScale, DType::F32).ptr, n * 4);
        off += n;
      }
      l.w = dst;
      l.scale = sc;
    }
    const std::string e = linear_prepare(l);
    if (!e.empty()) throw std::runtime_error("Qwen4: " + names[0] + ": " + e);
    lin_part = std::max(lin_part, linear_part_floats(l));
    lin_ctr = std::max(lin_ctr, linear_counter_words(l));
    return l;
  }
  Linear lin(const std::string& name, int K) { return lin_cat({name}, K); }
  // Router and shared_expert_gate (both BF16 KN, N = 256 and 1) side by side, padded to 272 columns.
  Linear lin_router(const std::string& router, const std::string& sgate) {
    const auto& a = w->get(router, Layout::KN, DType::BF16);
    const auto& b = w->get(sgate, Layout::KN, DType::BF16);
    if (a.meta->dim(1) != 256 || b.meta->dim(1) != 1) throw std::runtime_error("Qwen4: router shapes");
    Linear l;
    l.K = D::kHidden;
    l.N = 272;
    uint16_t* dst = dev<uint16_t>(static_cast<size_t>(l.K) * l.N);
    q->memset(dst, 0, static_cast<size_t>(l.K) * l.N * 2);
    q->ext_oneapi_memcpy2d(dst, l.N * 2, a.ptr, 256 * 2, 256 * 2, l.K);
    q->ext_oneapi_memcpy2d(dst + 256, l.N * 2, b.ptr, 2, 2, l.K);
    l.w = dst;
    const std::string e = linear_prepare(l);
    if (!e.empty()) throw std::runtime_error("Qwen4: router: " + e);
    lin_part = std::max(lin_part, linear_part_floats(l));
    lin_ctr = std::max(lin_ctr, linear_counter_words(l));
    return l;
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
    HcKn attn_hc, mlp_hc;
    // GDN: in = qkv|z (out cols 0..6143), in_ab = a|b (6144..6175, BF16 in either pack);
    // attention: in = q+gate|k|v|indexer qk
    Linear in, in_ab, out;
    const uint16_t *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
    float* state = nullptr;
    uint16_t* conv_state = nullptr;
    float* state_all = nullptr;          // [8][Hv][128][128] states after each verify row
    uint16_t* conv_state_all = nullptr;  // [8][3][C]
    // attention
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr, *ikeys = nullptr, *pooled = nullptr;  // kc / vc: [kv][capacity][256]
    // MoE
    Linear router;  // BF16 [2048][272]: mlp.gate (256) | shared_expert_gate (1) | zero pad
    Linear sgu;     // shared expert gate_proj | up_proj of this card [2048][2 * Is]
    Linear sdown;   // shared expert down_proj rows of this card [Is][2048]
    const uint8_t *w13 = nullptr, *w2 = nullptr;
    const float *s13 = nullptr, *s2 = nullptr;
    // MXFP4 experts (packs made with --experts-mxfp4): w1 [256][2 * Is][1024] gate rows then up rows,
    // w2 [256][2048][Is / 2], E8M0 scales per 32 (mx_s1, mx_s2)
    const uint8_t *mx_w1 = nullptr, *mx_s1 = nullptr, *mx_w2 = nullptr, *mx_s2 = nullptr;
  } layer[D::kLayers];
  Layer mtp;  // mtp.layers.0 (attention), with KV and indexer caches of its own
  Layer& layer_at(int l) { return l < D::kLayers ? layer[l] : mtp; }
  HcKn final_hc;
  // MTP draft head: fc_embedding(norm(embed(tok))) + fc_hidden(norm(stream)) per branch -> mtp layer
  // -> its final mixer -> the shared lm_head.
  HcKn mtp_final_hc;
  Linear fc_emb, fc_hid;
  const uint16_t *mtp_norm_emb = nullptr, *mtp_norm_hid = nullptr;
  int32_t* mtp_in = nullptr;    // [tok 8 | pos 8 | sel | pad]: draft rows' tokens, positions, source row
  int32_t* spec_j = nullptr;    // accepted drafts of the last verify step (device)
  uint64_t* gdn_tab = nullptr;  // [30][4] GDN state, state_all, conv state, conv_state_all pointers
  uint16_t* ple_hist = nullptr; // [9][8192] PLE conv state before the verify step
  uint16_t* mtp_hid = nullptr;  // [8][8192] input stream rows (the main model's final stream)
  uint16_t* mtp_h = nullptr;    // [8][8192] the draft layer's stream (its multi-stream output)
  uint16_t *mtp_e = nullptr, *mtp_e2 = nullptr;  // [8][2048] token embedding, normed / projected
  uint16_t* mtp_hn = nullptr;   // [8][8192] normed input stream ([32][2048] for fc_hidden)
  uint16_t* mtp_hs = nullptr;   // [32][2048] fc_hidden output
  PleWeights ple;
  PleHashParams hp;
  PleState ple_st;
  PleScratch ple_sc;
  uint16_t* ple_kv_kn = nullptr;  // [2048][8192 + 2048] KN copy of key_proj | value_proj (prefill GEMM)
  uint8_t* snap = nullptr;  // prefix snapshot (save_prefix), allocated on first use
  const uint16_t* embed = nullptr;
  Linear lm_head;
  uint16_t* rope = nullptr;  // [capacity][kRopeDim]: the rotary row of each slot (set_image_layout)
  uint16_t* img = nullptr;   // image features [image_tokens][2048]
  bool mx4 = false;          // MXFP4 routed experts (Layer::mx_*), else FP8

  // activations / scratch
  int32_t* in = nullptr;  // [tok 8 | pos 8 | step 1]: the step's inputs, one upload
  int32_t *tok = nullptr, *pos = nullptr, *sampled = nullptr;
  uint32_t* seq_step = nullptr;
  uint32_t* flags = nullptr;
  uint16_t *h = nullptr, *mixed = nullptr, *proj = nullptr, *core = nullptr, *y = nullptr, *qrope = nullptr,
           *moe_out = nullptr;
  float *inj = nullptr, *part = nullptr, *attn_scr = nullptr, *topk_w = nullptr, *shared = nullptr,
        *moe_ws = nullptr, *logits = nullptr;
  uint32_t* attn_ctr = nullptr;
  float* router_logits = nullptr;
  float *glue_y = nullptr, *sgate = nullptr;  // [8][glue_ld] router | gate | up outputs, [8] gate
  uint16_t* glue_act = nullptr;               // [8][Is]
  int32_t *topk_ids = nullptr, *sel_blocks = nullptr, *sel_count = nullptr;
  HcKnScratch hcs;
  LinScratch ls;
  QsaScratch qs;
  void *gdn_ws = nullptr, *glue_ws = nullptr, *cand_ws = nullptr;

  // prefill(): activations at chunk size (C = Qwen4Options::prefill_chunk rows). What a micro-batch
  // keeps between its turns (its stream, the HC injection, the partials on their way to the peer) is
  // per micro-batch; the rest is scratch of one turn.
  struct Pf {
    struct Mb {
      int n = 0, pos0 = 0;
      int32_t* in = nullptr;  // [tokens C | positions C | next tokens C]
      int32_t *tok = nullptr, *pos = nullptr, *next = nullptr;
      uint16_t *emb = nullptr, *h = nullptr, *moe_out = nullptr;
      float *inj = nullptr, *part = nullptr;
    } mb[2];
    uint16_t *mixed = nullptr, *proj = nullptr, *core = nullptr, *y = nullptr, *glue_act = nullptr;
    float *glue_y = nullptr, *sgate = nullptr, *topk_w = nullptr, *shared = nullptr;
    int32_t* topk_ids = nullptr;
    uint16_t *qrope = nullptr, *qsa_q = nullptr;  // attention: normed + roped queries, QSA queries
    float* qsa_scores = nullptr;
    uint32_t* qsa_bitmap = nullptr;
    uint16_t *ple_kv = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr;  // PLE over the whole chunk
    HcKnScratch hcs;
    LinScratch ls;  // the step's split-K scratch plus a GEMM workspace
    void *gdn_ws = nullptr, *moe_ws = nullptr;
  } pf;

  ~Rank() {
    for (void* p : owned) sycl::free(p, *q);
  }
};

Qwen4::Qwen4(rt::Cluster& cl, const std::string& pack_dir, const Qwen4Options& opt) : cl_(cl), opt_(opt) {
  if (cl_.world() != 1 && cl_.world() != 2) throw std::runtime_error("Qwen4: runs on one or two cards");
  if (opt_.capacity < 64 || opt_.capacity % 64 || opt_.capacity > kQsaMaxCapacity)
    throw std::runtime_error("Qwen4: capacity " + std::to_string(opt_.capacity) + " must be a multiple of 64 in 64.." +
                             std::to_string(kQsaMaxCapacity));
  if (opt_.prefill_chunk < 8 || opt_.prefill_chunk > 8192) throw std::runtime_error("Qwen4: prefill_chunk must be 8..8192");
  auto t0 = std::chrono::steady_clock::now();
  const std::string prefix = pack_dir + "/qwen4-35b-a3b.";
  if (const int w = io::require_pack_set(pack_dir, "qwen4-35b-a3b"); w != cl_.world())
    throw std::runtime_error("Qwen4: " + pack_dir + " holds packs for " + std::to_string(w) + " card(s), the engine runs on " +
                             std::to_string(cl_.world()));
  const bool tp = cl_.world() == 2;
  host_ = std::make_unique<rt::Weights>(cl_, prefix + "host.b70pack", -1);
  // sites: 2 per layer, the sampling barrier, then the MTP layer's two all-reduces and barrier. One
  // card has nothing to reduce: the projections write the bf16 sums themselves.
  if (tp) {
    ar_ = std::make_unique<rt::AllReduce>(cl_, D::kMaxM * D::kHidden, 2 * D::kLayers + 4);
    par_ = std::make_unique<rt::AllReduce>(cl_, opt_.prefill_chunk * D::kHidden, kPfSites);
  }
  for (int b = 0; b < 2; ++b) {
    pf_in_host_[b] = sycl::malloc_host<int32_t>(3 * opt_.prefill_chunk, cl_.ctx);
    pf_emb_host_[b] = sycl::malloc_host<uint16_t>(static_cast<size_t>(opt_.prefill_chunk) * kPleDim, cl_.ctx);
  }
  // CROCINFER_PF_COPY=0: prefill all-reduces as kernels on the compute queues (no overlap); CROCINFER_PF_PAIR=0:
  // one micro-batch per pass; CROCINFER_PF_MIN_SPLIT: rows per micro-batch below which a pass stays whole.
  if (const char* e = std::getenv("CROCINFER_PF_COPY"); tp && (!e || std::string(e) != "0"))
    pcx_ = std::make_unique<rt::CopyExchange>(cl_, static_cast<size_t>(opt_.prefill_chunk) * D::kHidden * 4, 4);
  if (const char* e = std::getenv("CROCINFER_PF_PAIR")) pf_pair_ = std::string(e) != "0";
  if (!tp) pf_pair_ = false;  // pairs hide the link; on one card they would only read the weights twice
  if (const char* e = std::getenv("CROCINFER_PF_MIN_SPLIT")) pf_min_split_ = std::max(1, std::atoi(e));
  for (int r = 0; r < 2; ++r) {
    rec_[r] = sycl::malloc_host<uint32_t>(D::kMaxM * kLmRecordWords, cl_.ctx);
    rec_draft_[r] = sycl::malloc_host<uint32_t>(D::kMaxM * kLmRecordWords, cl_.ctx);
  }
  tok_host_ = sycl::malloc_host<int32_t>(2 * D::kMaxM, cl_.ctx);
  in_host_ = sycl::malloc_host<int32_t>(kInWords + D::kMaxM * 2048 / 2, cl_.ctx);
  score_host_ = sycl::malloc_host<float>(2 * D::kMaxM * 3, cl_.ctx);

  const int cap = opt_.capacity;
  const auto rope_host = rope_table_bf16(cap);
  rope_thw_.resize(static_cast<size_t>(cap) * 3);
  for (int p = 0; p < cap; ++p) rope_thw_[3 * p] = rope_thw_[3 * p + 1] = rope_thw_[3 * p + 2] = p;
  for (int r = 0; r < cl_.world(); ++r) {
    auto R = std::make_unique<Rank>();
    R->r = r;
    R->pc.g = tp ? 1 : 2;
    const PerCard& pc = R->pc;
    R->q = &cl_.q[r];
    R->w = std::make_unique<rt::Weights>(cl_, prefix + "rank" + std::to_string(r) + ".b70pack", r);
    auto& q = *R->q;
    auto hc = [&](const std::string& p, bool inject) {
      HcKn h;
      h.norm_w = R->bf(p + "hc_norm.weight");
      h.down = R->lin(p + "input_mix_weight_down.weight", D::kStream);  // KN [8192][256]
      h.up = R->lin(p + "input_mix_weight_up.weight", 256);             // KN [256][8192]
      if (inject) h.inject = R->lin(p + "block_inject_weight.weight", D::kStream);
      return h;
    };
    auto load_attn = [&](Rank::Layer& Ly, const std::string& a) {
      Ly.in = R->lin_cat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight",
                          a + "indexer.index_qk_proj.weight"}, D::kHidden);
      if (Ly.in.N != pc.attn_n()) throw std::runtime_error("Qwen4: attention projection width " + std::to_string(Ly.in.N));
      Ly.out = R->lin(a + "o_proj.weight", pc.core());
      Ly.q_norm = R->bf(a + "q_norm.weight");
      Ly.k_norm = R->bf(a + "k_norm.weight");
      Ly.iq_norm = R->bf(a + "indexer.q_layernorm.weight");
      Ly.ik_norm = R->bf(a + "indexer.k_layernorm.weight");
      Ly.kc = R->dev<uint16_t>(static_cast<size_t>(pc.kv()) * cap * 256);
      Ly.vc = R->dev<uint16_t>(static_cast<size_t>(pc.kv()) * cap * 256);
      Ly.ikeys = R->dev<uint16_t>(static_cast<size_t>(cap) * 128);
      Ly.pooled = R->dev<uint16_t>(static_cast<size_t>(cap / 4) * 128);
    };
    int mx_layers = 0;  // layers with MXFP4 experts
    auto load_moe = [&](Rank::Layer& Ly, const std::string& m) {
      Ly.router = R->lin_router(m + "gate.weight", m + "shared_expert_gate.weight");
      Ly.sgu = R->lin_cat({m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight"}, D::kHidden);
      Ly.sdown = R->lin(m + "shared_expert.down_proj.weight", pc.is());
      if (Ly.sgu.N != 2 * pc.is() || Ly.sdown.N != D::kHidden) throw std::runtime_error("Qwen4: shared expert shapes");
      if (R->w->has(m + "experts.w1")) {
        auto u8 = [&](const std::string& n) { return R->w->get(n, Layout::RowMajor, DType::U8).as<uint8_t>(); };
        Ly.mx_w1 = u8(m + "experts.w1"), Ly.mx_s1 = u8(m + "experts.w1_scale");
        Ly.mx_w2 = u8(m + "experts.w2"), Ly.mx_s2 = u8(m + "experts.w2_scale");
        ++mx_layers;
        return;
      }
      Ly.w13 = R->w->get(m + "experts.w13", Layout::EKN, DType::F8_E4M3).as<uint8_t>();
      Ly.s13 = R->w->get(m + "experts.s13", Layout::EKNBlockScale, DType::F32).as<float>();
      Ly.w2 = R->w->get(m + "experts.w2", Layout::EKN, DType::F8_E4M3).as<uint8_t>();
      Ly.s2 = R->w->get(m + "experts.s2", Layout::EKNBlockScale, DType::F32).as<float>();
    };
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      const std::string p = L(l);
      Ly.attn_hc = hc(p + "attn_hyper_connection.", true);
      Ly.mlp_hc = hc(p + "mlp_hyper_connection.", true);
      if (D::is_attention(l)) {
        load_attn(Ly, p + "self_attn.");
      } else {
        const std::string a = p + "linear_attn.";
        Ly.in = R->lin_cat({a + "in_proj_qkv.weight", a + "in_proj_z.weight"}, D::kHidden);
        Ly.in_ab = R->lin_cat({a + "in_proj_a.weight", a + "in_proj_b.weight"}, D::kHidden);
        if (Ly.in.N != pc.a_off() || Ly.in.N + Ly.in_ab.N != pc.gdn_n()) throw std::runtime_error("Qwen4: GDN projection width");
        Ly.out = R->lin(a + "out_proj.weight", pc.core());
        Ly.conv_w = R->bf(a + "conv1d.weight");
        Ly.A_log = R->bf(a + "A_log");
        Ly.dt_bias = R->bf(a + "dt_bias");
        Ly.gnorm = R->bf(a + "norm.weight");
        Ly.state = R->dev<float>(pc.state_floats());
        Ly.conv_state = R->dev<uint16_t>(pc.conv_elems());
        Ly.state_all = R->dev<float>(D::kMaxM * pc.state_floats());
        Ly.conv_state_all = R->dev<uint16_t>(D::kMaxM * pc.conv_elems());
      }
      load_moe(Ly, p + "mlp.");
    }
    R->final_hc = hc("hyper_connection_mixer.", false);
    R->embed = R->bf("embed_tokens.weight");
    R->lm_head = R->lin("lm_head.weight", D::kHidden);  // KN [2048][124160 per half]
    if (R->lm_head.N != pc.vocab()) throw std::runtime_error("Qwen4: lm_head rows " + std::to_string(R->lm_head.N));
    {
      auto& Ly = R->mtp;
      const std::string p = "mtp.layers.0.";
      Ly.attn_hc = hc(p + "attn_hyper_connection.", true);
      Ly.mlp_hc = hc(p + "mlp_hyper_connection.", true);
      load_attn(Ly, p + "self_attn.");
      load_moe(Ly, p + "mlp.");
      R->mtp_final_hc = hc("mtp.hyper_connection_mixer.", false);
      R->fc_emb = R->lin("mtp.fc_embedding.weight", D::kHidden);
      R->fc_hid = R->lin("mtp.fc_hidden.weight", D::kHidden);
      R->mtp_norm_emb = R->bf("mtp.pre_fc_norm_embedding.weight");
      R->mtp_norm_hid = R->bf("mtp.pre_fc_norm_hidden.weight");
    }
    if (mx_layers != 0 && mx_layers != D::kLayers + 1) throw std::runtime_error("Qwen4: pack mixes MXFP4 and FP8 experts");
    R->mx4 = mx_layers != 0;

    // PLE (layer 1): weights replicated; the n-gram table stays on the host (step() gathers).
    {
      const std::string p = L(D::kPleLayer) + "ple.";
      auto& P = R->ple;
      ple_table_ = host_->get(p + "ple_embedding.ngram_embedding.weight").as<uint8_t>();
      P.table = nullptr;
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
      // S.emb lives in the per-step input block (below)
      S.kv = R->dev<uint16_t>(8 * (D::kStream + 2048));
      S.gv = R->dev<uint16_t>(8 * D::kStream);
      S.gvn = R->dev<uint16_t>(8 * D::kStream);
      S.part = R->dev<float>(ple_part_floats());
      S.counters = R->dev<uint32_t>(ple_counter_words());
      q.memset(S.counters, 0, ple_counter_words() * 4);
      R->ple_kv_kn = R->dev<uint16_t>(static_cast<size_t>(kPleDim) * (D::kStream + kPleDim));
      ple_kv_kn(q, P, R->ple_kv_kn);
    }

    // activations and scratch
    const int M8 = D::kMaxM;
    // per-step input block, one upload: tokens [8] | positions [8] | step | seed [2] | pad to 32 words |
    // PLE emb [8][2048]
    R->in = R->dev<int32_t>(kInWords + M8 * 2048 / 2);
    R->ple_sc.emb = reinterpret_cast<uint16_t*>(R->in + kInWords);
    R->tok = R->in;
    R->pos = R->in + M8;
    R->seq_step = reinterpret_cast<uint32_t*>(R->in + 2 * M8);
    R->sampled = R->dev<int32_t>(M8);
    R->mtp_in = R->dev<int32_t>(2 * M8 + 8);
    R->spec_j = R->dev<int32_t>(1);
    R->ple_hist = R->dev<uint16_t>(9 * D::kStream);
    {
      std::vector<uint64_t> tab;
      for (int l = 0; l < D::kLayers; ++l)
        if (!D::is_attention(l)) {
          const auto& Ly = R->layer[l];
          for (const void* p : {static_cast<const void*>(Ly.state), static_cast<const void*>(Ly.state_all),
                                static_cast<const void*>(Ly.conv_state), static_cast<const void*>(Ly.conv_state_all)})
            tab.push_back(reinterpret_cast<uint64_t>(p));
        }
      if (tab.size() != 4 * kGdnLayers) throw std::runtime_error("Qwen4: GDN layer count");
      R->gdn_tab = R->dev<uint64_t>(tab.size());
      q.memcpy(R->gdn_tab, tab.data(), tab.size() * 8);
    }
    R->mtp_hid = R->dev<uint16_t>(M8 * D::kStream);
    R->mtp_h = R->dev<uint16_t>(M8 * D::kStream);
    R->mtp_e = R->dev<uint16_t>(M8 * D::kHidden);
    R->mtp_e2 = R->dev<uint16_t>(M8 * D::kHidden);
    R->mtp_hn = R->dev<uint16_t>(M8 * D::kStream);
    R->mtp_hs = R->dev<uint16_t>(M8 * D::kStream);
    R->flags = R->dev<uint32_t>(M8);
    R->h = R->dev<uint16_t>(M8 * D::kStream);
    R->mixed = R->dev<uint16_t>(M8 * D::kHidden);
    R->inj = R->dev<float>(M8 * 4);
    R->proj = R->dev<uint16_t>(static_cast<size_t>(M8) * std::max(pc.attn_n(), pc.gdn_n()));
    R->core = R->dev<uint16_t>(M8 * pc.core());
    R->part = R->dev<float>(M8 * D::kHidden);
    R->y = R->dev<uint16_t>(M8 * D::kHidden);
    R->qrope = R->dev<uint16_t>(M8 * 8 * 256);
    R->moe_out = R->dev<uint16_t>(M8 * D::kHidden);
    R->hcs.normed = R->dev<uint16_t>(M8 * D::kStream);
    R->hcs.dn = R->dev<float>(M8 * (256 + 4));
    R->hcs.act = R->dev<uint16_t>(M8 * 256);
    R->hcs.u = R->dev<uint16_t>(M8 * D::kStream);
    R->ls.part_floats = R->lin_part;
    R->ls.part = R->dev<float>(R->lin_part + 1);
    R->ls.counter_words = R->lin_ctr;
    R->ls.counters = R->dev<uint32_t>(R->lin_ctr + 1);
    q.memset(R->ls.counters, 0, (R->lin_ctr + 1) * 4);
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
      const GdnShape gs = pc.gdn(M8);
      // gdn_forward: counters (zeroed once) + its scratch; gdn_decode: after the counters
      R->gdn_ws = R->dev<uint8_t>(gdn_counter_bytes(gs) + std::max(gdn_workspace_bytes(gs), gdn_decode_workspace_bytes(gs)));
      q.memset(R->gdn_ws, 0, gdn_counter_bytes(gs));
    }
    MoeGlueShape gls;
    gls.M = M8;
    gls.Is = pc.is();
    R->glue_ws = R->dev<uint8_t>(moe_glue_workspace_bytes(gls));
    R->topk_w = R->dev<float>(M8 * 8);
    R->router_logits = R->dev<float>(M8 * 256);
    R->glue_y = R->dev<float>(M8 * pc.glue_ld());
    R->sgate = R->dev<float>(M8);
    R->glue_act = R->dev<uint16_t>(M8 * pc.is());
    R->topk_ids = R->dev<int32_t>(M8 * 8);
    R->shared = R->dev<float>(M8 * D::kHidden);
    R->moe_ws = R->dev<float>((R->mx4 ? moe_mxfp4_workspace_bytes(pc.mx4(M8)) : moe_decode_workspace_bytes(pc.fp8(M8))) /
                                  sizeof(float) + 1);
    R->logits = R->dev<float>(static_cast<size_t>(M8) * pc.vocab());
    R->cand_ws = R->dev<uint8_t>(lm_candidates_workspace_bytes(M8, D::kVocabRank));
    R->rope = R->dev<uint16_t>(rope_host.size());
    q.memcpy(R->rope, rope_host.data(), rope_host.size() * 2);
    R->img = R->dev<uint16_t>(static_cast<size_t>(opt_.image_tokens) * D::kHidden);
    {
      const size_t C = opt_.prefill_chunk;
      auto& P = R->pf;
      for (auto& B : P.mb) {
        B.in = R->dev<int32_t>(3 * C);
        B.tok = B.in, B.pos = B.in + C, B.next = B.in + 2 * C;
        B.emb = R->dev<uint16_t>(C * kPleDim);
        B.h = R->dev<uint16_t>(C * D::kStream);
        B.inj = R->dev<float>(C * 4);
        B.part = R->dev<float>(C * D::kHidden);
        B.moe_out = R->dev<uint16_t>(C * D::kHidden);
      }
      P.mixed = R->dev<uint16_t>(C * D::kHidden);
      P.proj = R->dev<uint16_t>(C * std::max(pc.attn_n(), pc.gdn_n()));
      P.core = R->dev<uint16_t>(C * pc.core());
      P.y = R->dev<uint16_t>(C * D::kHidden);
      P.hcs.normed = R->dev<uint16_t>(C * D::kStream);
      P.hcs.dn = R->dev<float>(C * (256 + 4));
      P.hcs.act = R->dev<uint16_t>(C * 256);
      P.hcs.u = R->dev<uint16_t>(C * D::kStream);
      P.ls = R->ls;
      // the largest x a GEMM converts: hc down (C x 8192) and fc_hidden (4C x 2048)
      P.ls.gemm_ws_bytes = gemm::workspace_bytes(static_cast<int>(C), D::kStream);
      P.ls.gemm_ws = R->dev<uint8_t>(P.ls.gemm_ws_bytes);
      const GdnShape gs = pc.gdn(static_cast<int>(C));
      P.gdn_ws = R->dev<uint8_t>(gdn_workspace_bytes(gs));
      q.memset(P.gdn_ws, 0, gdn_counter_bytes(gs));
      P.glue_y = R->dev<float>(C * pc.glue_ld());
      P.sgate = R->dev<float>(C);
      P.glue_act = R->dev<uint16_t>(C * pc.is());
      P.topk_w = R->dev<float>(C * 8);
      P.topk_ids = R->dev<int32_t>(C * 8);
      P.shared = R->dev<float>(C * D::kHidden);
      const MoeDecodeShape ms = pc.fp8(static_cast<int>(C));
      if (R->mx4) {
        if (!moe_mxfp4_prefill_supported(pc.mx4(static_cast<int>(C)))) throw std::runtime_error("Qwen4: moe_mxfp4_prefill shape");
        P.moe_ws = R->dev<uint8_t>(moe_mxfp4_prefill_workspace_bytes(pc.mx4(static_cast<int>(C))));
      } else {
        if (const std::string e = moe_prefill_check(ms); !e.empty()) throw std::runtime_error("Qwen4: moe_prefill: " + e);
        P.moe_ws = R->dev<uint8_t>(moe_prefill_workspace_bytes(ms));
      }
      P.qrope = R->dev<uint16_t>(C * 8 * 256);
      P.qsa_q = R->dev<uint16_t>(C * kQsaHeads * kQsaDim);
      P.qsa_scores = R->dev<float>(qsa_prefill_score_floats(cap));
      P.qsa_bitmap = R->dev<uint32_t>(qsa_bitmap_words(static_cast<int>(C), cap));
      P.ple_kv = R->dev<uint16_t>(C * (D::kStream + kPleDim));
      P.ple_gv = R->dev<uint16_t>(C * D::kStream);
      P.ple_gvn = R->dev<uint16_t>(C * D::kStream);
      if (C > kPleConvState) {
        PleScratch sc = R->ple_sc;
        sc.emb = P.mb[0].emb, sc.kv = P.ple_kv, sc.gv = P.ple_gv, sc.gvn = P.ple_gvn;
        if (const std::string e = ple_prefill_check(static_cast<int>(C), R->ple_kv_kn, sc); !e.empty())
          throw std::runtime_error("Qwen4: PLE prefill: " + e);
      }
    }
    q.wait();
    ranks_.push_back(std::move(R));
  }
  reset();
  cl_.check_resident("Qwen4");
  load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4::~Qwen4() {
  for (auto& q : cl_.q) q.wait();
  ranks_.clear();
  for (auto* p : rec_)
    if (p) sycl::free(p, cl_.ctx);
  for (auto* p : rec_draft_)
    if (p) sycl::free(p, cl_.ctx);
  if (tok_host_) sycl::free(tok_host_, cl_.ctx);
  if (in_host_) sycl::free(in_host_, cl_.ctx);
  if (score_host_) sycl::free(score_host_, cl_.ctx);
  pcx_.reset();
  for (int b = 0; b < 2; ++b) {
    if (pf_in_host_[b]) sycl::free(pf_in_host_[b], cl_.ctx);
    if (pf_emb_host_[b]) sycl::free(pf_emb_host_[b], cl_.ctx);
  }
}

uint16_t* Qwen4::image_buffer(int r) { return ranks_.at(r)->img; }
void Qwen4::image_buffer_upload(int r, const void* host, size_t bytes) {
  if (bytes > static_cast<size_t>(opt_.image_tokens) * D::kHidden * 2) throw std::runtime_error("Qwen4: image features too large");
  ranks_.at(r)->q->memcpy(ranks_[r]->img, host, bytes).wait();
}

void Qwen4::set_image_layout(const std::vector<ImageSpan>& spans) {
  const int cap = opt_.capacity;
  std::vector<int32_t> thw(static_cast<size_t>(cap) * 3);
  int p = 0;
  size_t k = 0;
  for (int s = 0; s < cap;) {
    if (k < spans.size() && spans[k].slot <= s) {
      const ImageSpan& sp = spans[k++];
      if (sp.slot != s || sp.gh < 1 || sp.gw < 1)
        throw std::runtime_error("Qwen4::set_image_layout: spans must be sorted, disjoint and non-empty");
      for (int i = 0; i < sp.gh; ++i)
        for (int j = 0; j < sp.gw; ++j) {
          const int o = s + i * sp.gw + j;
          if (o >= cap) throw std::runtime_error("Qwen4::set_image_layout: image past the capacity");
          thw[3 * o] = p, thw[3 * o + 1] = p + i, thw[3 * o + 2] = p + j;
        }
      s += sp.gh * sp.gw;
      p += std::max(sp.gh, sp.gw);
    } else {
      thw[3 * s] = thw[3 * s + 1] = thw[3 * s + 2] = p;
      ++s, ++p;
    }
  }
  if (k < spans.size()) throw std::runtime_error("Qwen4::set_image_layout: spans must be sorted and disjoint");
  int first = 0;
  while (first < cap && thw[3 * first] == rope_thw_[3 * first] && thw[3 * first + 1] == rope_thw_[3 * first + 1] &&
         thw[3 * first + 2] == rope_thw_[3 * first + 2])
    ++first;
  if (first == cap) return;
  const auto rows = rope_rows_bf16(reinterpret_cast<const int32_t(*)[3]>(thw.data() + 3 * static_cast<size_t>(first)),
                                   cap - first);
  for (auto& R : ranks_) R->q->memcpy(R->rope + static_cast<size_t>(first) * kRopeDim, rows.data(), rows.size() * 2);
  for (auto& R : ranks_) R->q->wait();
  rope_thw_ = std::move(thw);
}

void Qwen4::reset() {
  for (auto& R : ranks_) {
    auto& q = *R->q;
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      if (Ly.state) q.memset(Ly.state, 0, R->pc.state_floats() * sizeof(float));
      if (Ly.conv_state) q.memset(Ly.conv_state, 0, R->pc.conv_elems() * 2);
    }
    q.memset(R->ple_st.conv, 0, 9 * D::kStream * 2);
    const int32_t ctx0[2] = {D::kEos, D::kEos};
    q.memcpy(R->ple_st.ctx, ctx0, 8);
    q.wait();
  }
  ple_ctx_[0] = ple_ctx_[1] = D::kEos;
  pos_ = 0;
  step_no_ = 0;
}

// Snapshot layout per rank (R->snap): per GDN layer [state | conv_state], then the PLE window, then
// the PLE device context.
void Qwen4::save_prefix() {
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const size_t kSnapState = R->pc.state_floats() * sizeof(float), kSnapConv = R->pc.conv_elems() * 2;
    if (!R->snap) R->snap = R->dev<uint8_t>(kGdnLayers * (kSnapState + kSnapConv) + 9 * D::kStream * 2 + 8);
    uint8_t* p = R->snap;
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      if (!Ly.state) continue;
      q.memcpy(p, Ly.state, kSnapState);
      q.memcpy(p + kSnapState, Ly.conv_state, kSnapConv);
      p += kSnapState + kSnapConv;
    }
    q.memcpy(p, R->ple_st.conv, 9 * D::kStream * 2);
    q.memcpy(p + 9 * D::kStream * 2, R->ple_st.ctx, 8);
  }
  for (auto& R : ranks_) R->q->wait();
  snap_pos_ = pos_;
  snap_ctx_[0] = ple_ctx_[0], snap_ctx_[1] = ple_ctx_[1];
}

bool Qwen4::restore_prefix() {
  if (snap_pos_ < 0) return false;
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const size_t kSnapState = R->pc.state_floats() * sizeof(float), kSnapConv = R->pc.conv_elems() * 2;
    const uint8_t* p = R->snap;
    for (int l = 0; l < D::kLayers; ++l) {
      auto& Ly = R->layer[l];
      if (!Ly.state) continue;
      q.memcpy(Ly.state, p, kSnapState);
      q.memcpy(Ly.conv_state, p + kSnapState, kSnapConv);
      p += kSnapState + kSnapConv;
    }
    q.memcpy(R->ple_st.conv, p, 9 * D::kStream * 2);
    q.memcpy(R->ple_st.ctx, p + 9 * D::kStream * 2, 8);
  }
  for (auto& R : ranks_) R->q->wait();
  pos_ = snap_pos_;
  ple_ctx_[0] = snap_ctx_[0], ple_ctx_[1] = snap_ctx_[1];
  return true;
}

constexpr int kMtpMain = 0, kMtpUploaded = 1, kMtpSelect = 2;

struct Qwen4::StepGraph {
  int M, mode;
  float temperature, top_p;
  int top_k;
  std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>>
      exec;
};

void Qwen4::step(const int32_t* tokens, int M, const LmSampleParams& sp, int32_t* out_tokens) {
  for (const auto& f : img_feat_)
    if (f.slot < pos_ + M && pos_ < f.slot + f.count)
      throw std::runtime_error("Qwen4::step: image slots go through prefill()");
  run_step(tokens, M, sp, mtp_ ? 1 : 0, out_tokens);
}

void Qwen4::run_step(const int32_t* tokens, int M, const LmSampleParams& sp_in, int mode, int32_t* out_tokens) {
  namespace syclex = sycl::ext::oneapi::experimental;
  if (mode == 2 && M == 1) mode = 1;
  if (M < 1 || M > D::kMaxM) throw std::runtime_error("Qwen4::step: M must be 1..8");
  if (pos_ + M > opt_.capacity) throw std::runtime_error("Qwen4::step: sequence exceeds capacity");
  int32_t* in_host = in_host_;
  std::memset(in_host, 0, kInWords * 4);
  for (int m = 0; m < M; ++m) in_host[m] = tokens[m], in_host[D::kMaxM + m] = pos_ + m;
  in_host[2 * D::kMaxM] = static_cast<int32_t>(step_no_);
  // the seed is a device word too, so one recorded graph serves every seed
  in_host[2 * D::kMaxM + 1] = static_cast<int32_t>(static_cast<uint32_t>(sp_in.seed));
  in_host[2 * D::kMaxM + 2] = static_cast<int32_t>(static_cast<uint32_t>(sp_in.seed >> 32));
  ple_gather_host(ranks_[0]->hp, ple_table_, ranks_[0]->ple.scale, ple_ctx_, tokens, M,
                  reinterpret_cast<uint16_t*>(in_host + kInWords));
  for (auto& R : ranks_) R->q->memcpy(R->in, in_host, kInWords * 4 + static_cast<size_t>(M) * 2048 * 2);
  LmSampleParams sp = sp_in;
  sp.step = 0;  // the step number comes from R->seq_step
  sp.seed = 0;  // and the seed from the input block

  const bool eager = !use_graphs_ || profile_ || score_tgt_ || probe_ || hook_ || route_;
  if (eager) {
    submit_step(M, sp, mode);
  } else {
    StepGraph* g = nullptr;
    for (size_t i = 0; i < graphs_.size(); ++i) {
      auto& c = graphs_[i];
      if (c->M == M && c->mode == mode && c->temperature == sp.temperature && c->top_p == sp.top_p && c->top_k == sp.top_k) {
        g = c.get();
        std::rotate(graphs_.begin() + i, graphs_.begin() + i + 1, graphs_.end());  // most recent last
        break;
      }
    }
    if (!g) {
      auto ng = std::make_unique<StepGraph>();
      ng->M = M, ng->mode = mode, ng->temperature = sp.temperature, ng->top_p = sp.top_p, ng->top_k = sp.top_k;
      // bounded cache: every distinct sampling setting records its own graphs
      if (graphs_.size() >= 64) graphs_.erase(graphs_.begin());  // least recently used
      for (auto& q : cl_.q) q.wait();
      std::vector<syclex::command_graph<syclex::graph_state::modifiable>> mg;
      for (auto& R : ranks_) mg.emplace_back(R->q->get_context(), R->q->get_device());
      for (size_t r = 0; r < ranks_.size(); ++r) mg[r].begin_recording(*ranks_[r]->q);
      submit_step(M, sp, mode);
      for (size_t r = 0; r < ranks_.size(); ++r) mg[r].end_recording(*ranks_[r]->q);
      for (auto& m : mg) ng->exec.push_back(m.finalize());
      graphs_.push_back(std::move(ng));
      g = graphs_.back().get();
    }
    for (size_t r = 0; r < ranks_.size(); ++r) ranks_[r]->q->ext_oneapi_graph(g->exec[r]);
  }
  for (auto& R : ranks_) R->q->memcpy(tok_host_ + R->r * D::kMaxM, R->sampled, M * 4);
  for (auto& q : cl_.q) q.wait();
  if (ar_) ar_->check();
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
    if (ranks_.size() > 1 && tok_host_[m] != tok_host_[D::kMaxM + m]) throw std::runtime_error("Qwen4: ranks picked different tokens");
    out_tokens[m] = tok_host_[m];
  }
  pos_ += M;
  ++step_no_;
  last_rows_ = M;
}

namespace {
// CROCINFER_SKIP=label,label: leave those sections out (timing ablation only; results are garbage).
bool skipped(const char* label) {
  static const std::string skip = std::getenv("CROCINFER_SKIP") ? "," + std::string(std::getenv("CROCINFER_SKIP")) + "," : "";
  return !skip.empty() && skip.find(std::string(",") + label + ",") != std::string::npos;
}
}  // namespace

#define MK(label, ...)                                            \
  do {                                                            \
    if (skipped(label)) break;                                    \
    sycl::event mk_ev_ = (__VA_ARGS__);                           \
    if (profile_) prof_[R->r].push_back({label, mk_ev_, mk_ev_}); \
  } while (0)

// MK for an HC mix with one mark per launch (prefix.norm, .down, .inject, .act, .up, .mix): the call
// sees `hc_ev`, the event list to fill (null when not profiling).
#define MK_HC(prefix, with_norm, ...)                                                                      \
  do {                                                                                                     \
    if (skipped(prefix)) break;                                                                            \
    std::vector<sycl::event> hc_evs_;                                                                      \
    std::vector<sycl::event>* hc_ev = profile_ ? &hc_evs_ : nullptr;                                       \
    (void)(__VA_ARGS__);                                                                                   \
    static const char* const hc_n_[] = {prefix ".norm", prefix ".down", prefix ".inject",                  \
                                        prefix ".act",  prefix ".up",   prefix ".mix"};                    \
    const size_t first_ = (with_norm) ? 0 : 1;                                                             \
    if (hc_evs_.size() + first_ == 6)                                                                      \
      for (size_t i_ = 0; i_ < hc_evs_.size(); ++i_) prof_[R->r].push_back({hc_n_[i_ + first_], hc_evs_[i_], hc_evs_[i_]}); \
    else if (!hc_evs_.empty())                                                                             \
      prof_[R->r].push_back({prefix, hc_evs_.back(), hc_evs_.back()});                                     \
  } while (0)

// Attention core of layer l (D::kLayers: the MTP layer) on R->mixed rows at positions pos: projections,
// QSA selection, attention -> R->core.
void Qwen4::sub_attention(Rank* R, int l, int M, const int32_t* pos) {
  auto& q = *R->q;
  MK("proj_in.attn", linear(q, R->layer_at(l).in, M, R->mixed, D::kHidden, R->proj, R->pc.attn_n(), LinOut::Bf16, R->ls));
  attn_rows(R, l, M, pos, R->proj, R->core);
}

// After the projections (proj [M, attn_n]) of M <= 8 rows at positions pos: QSA selection (which
// also appends the indexer keys and pools completed blocks), then per KV head attention prep (q, and
// the KV cache rows) and, unless core is null, the attention -> its 2048 columns of core [M, core].
void Qwen4::attn_rows(Rank* R, int l, int M, const int32_t* pos, const uint16_t* proj, uint16_t* core) {
  auto& q = *R->q;
  auto& Ly = R->layer_at(l);
  const PerCard& pc = R->pc;
  const int ld = pc.attn_n();
  const size_t kv_ld = static_cast<size_t>(opt_.capacity) * kHeadDim;
  QsaDesc qd;
  qd.M = M;
  qd.pos = pos;
  qd.qk = proj + pc.qk_off();
  qd.ldqk = ld;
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
  MK("qsa", qsa_select(q, qd));
  for (int g = 0; g < pc.kv(); ++g) {
    AttnPrepDesc pd;
    pd.M = M;
    pd.pos = pos;
    pd.qg = proj + g * 4096;
    pd.ldqg = ld;
    pd.k = proj + pc.k_off() + g * kHeadDim;
    pd.ldk = ld;
    pd.v = proj + pc.v_off() + g * kHeadDim;
    pd.ldv = ld;
    pd.q_norm_w = Ly.q_norm;
    pd.k_norm_w = Ly.k_norm;
    pd.rope = R->rope;
    pd.q_out = R->qrope;
    pd.k_cache = Ly.kc + g * kv_ld;
    pd.v_cache = Ly.vc + g * kv_ld;
    MK("attn_prep", attn_prep(q, pd));
    if (!core) continue;
    AttnSelection sel{R->sel_blocks, R->sel_count, kQsaTopBlocks};
    AttnDesc ad;
    ad.M = M;
    ad.pos = pos;
    ad.q = R->qrope;
    ad.gate = proj + g * 4096 + kHeadDim;
    ad.ldg = ld;
    ad.k_cache = pd.k_cache;
    ad.v_cache = pd.v_cache;
    ad.sel = &sel;
    ad.out = core + g * kQPerKv * kHeadDim;
    ad.ldo = pc.core();
    ad.parts = kAttnParts;
    ad.scratch = R->attn_scr;
    ad.counters = R->attn_ctr;
    MK("attention", attention(q, ad));
  }
}

// MoE block of layer l (D::kLayers: the MTP layer): mlp mixer (its hc_norm already applied by the
// combine before) -> router, shared expert, routed experts -> R->moe_out (this rank's bf16 partial).
void Qwen4::sub_moe(Rank* R, int l, int M) {
  auto& q = *R->q;
  auto& Ly = R->layer_at(l);
  MK("hc.mlp", hc_kn_mix(q, M, Ly.mlp_hc, R->hcs, R->ls, R->mixed, R->inj));
  if (probe_ && R->r == 0 && l < D::kLayers) probe_(l, "mlp_mixed", pos_, M, D::kHidden, R->mixed, q);
  const PerCard& pc = R->pc;
  MoeGlueShape gls;
  gls.M = M;
  gls.Is = pc.is();
  MK("moe_router", linear(q, Ly.router, M, R->mixed, D::kHidden, R->glue_y, pc.glue_ld(), LinOut::F32Round, R->ls));
  MK("moe_shared_gu", linear(q, Ly.sgu, M, R->mixed, D::kHidden, R->glue_y + 272, pc.glue_ld(), LinOut::F32Round, R->ls));
  MoeRouteArgs ra{R->glue_y, pc.glue_ld(), 272, 272 + pc.is(), 256, R->topk_w, R->topk_ids, R->glue_act, R->sgate};
  if (route_) ra.logits_out = R->router_logits;
  MK("moe_route", moe_route(q, gls, ra));
  MK("moe_shared_down", linear(q, Ly.sdown, M, R->glue_act, pc.is(), R->shared, D::kHidden, LinOut::F32, R->ls));
  if (route_ && l < D::kLayers) {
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
  MK("moe_decode", routed_experts(q, pc, Ly, R->mx4, false, M, R->moe_out, R->mixed, R->topk_w, R->topk_ids, R->moe_ws,
                                  R->shared, R->sgate));
}

// Output projection of layer l's mixer core (R->core) -> R->y, the bf16 sum over the ranks (all-reduce
// at `site`); on one card the projection writes it.
void Qwen4::mixer_out(Rank* R, int l, int M, int site) {
  auto& q = *R->q;
  const Linear& out = R->layer_at(l).out;
  if (!ar_) {
    MK("proj_out", linear(q, out, M, R->core, R->pc.core(), R->y, D::kHidden, LinOut::Bf16, R->ls));
    return;
  }
  MK("proj_out", linear(q, out, M, R->core, R->pc.core(), R->part, D::kHidden, LinOut::F32, R->ls));
  MK("allreduce", ar_->run(R->r, site, R->part, nullptr, R->y, M * D::kHidden));
}

// The MoE output summed over the ranks (all-reduce of the bf16 partials at `site` into R->y); on one
// card R->moe_out as it is.
const uint16_t* Qwen4::moe_sum(Rank* R, int M, int site) {
  if (!ar_) return R->moe_out;
  MK("allreduce", ar_->run_bf16in(R->r, site, R->moe_out, nullptr, R->y, M * D::kHidden));
  return R->y;
}

// lm_head of R->mixed rows -> candidates of each vocab half (rec_[half]: a rank's half at TP = 2, both
// halves on one card), rendezvous at `site` (two cards), sampled tokens -> R->sampled.
void Qwen4::sub_head(int M, const LmSampleParams& sp_in, int site, bool score, bool draft) {
  LmSampleParams sp = sp_in;
  if (draft) {
    // Draft rows: the host merges the records (top candidate and its probability: temperature 1,
    // no top-k / top-p, so each record carries its half's max and sum of exp).
    sp = LmSampleParams{};
    sp.temperature = 1.0f, sp.top_k = 0, sp.top_p = 1.0f;
  }
  for (auto& Rp : ranks_) {
    Rank* R = Rp.get();
    auto& q = *R->q;
    const int ld = R->pc.vocab();
    MK("lm_head", linear(q, R->lm_head, M, R->mixed, D::kHidden, R->logits, ld, LinOut::F32Round, R->ls));
    for (int j = 0; j < R->pc.g; ++j) {
      const int half = R->r + j;  // vocab rows [half * kVocabRank, (half + 1) * kVocabRank)
      const float* lg = R->logits + static_cast<size_t>(j) * D::kVocabRank;
      if (score) {
        // One work-group per row: max and sum exp over this vocab half, plus the target's logit.
        int32_t tg[D::kMaxM];
        for (int m = 0; m < M; ++m) tg[m] = score_tgt_[m] - half * D::kVocabRank;
        int32_t* dtg = R->sampled;  // free until lm_sample
        q.memcpy(dtg, tg, M * 4);
        float* out = score_host_ + half * D::kMaxM * 3;
        constexpr int WG = 1024;
        q.parallel_for(sycl::nd_range<1>(M * WG, WG), [=](sycl::nd_item<1> it) {
          const int m = it.get_group(0), lid = it.get_local_id(0);
          const float* row = lg + static_cast<size_t>(m) * ld;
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
      ca.logits = lg;
      ca.ld = ld;
      ca.id_base = half * D::kVocabRank;
      ca.record = draft ? rec_draft_[half] : rec_[half];
      ca.workspace = R->cand_ws;
      MK("lm_cand", lm_candidates(q, ca, sp));
    }
    // Rendezvous instead of a cross-queue event, so the step stays recordable: both records are in
    // host USM once both ranks pass.
    if (ar_) MK("sample_barrier", ar_->barrier(R->r, site, {}));
  }
  if (draft) return;
  for (auto& Rp : ranks_) {
    Rank* R = Rp.get();
    sp.step_dev = R->seq_step;
    sp.seed_dev = R->seq_step + 1;
    if (verify_rows_ > 0) sp.draft = R->tok + 1, sp.n_draft = verify_rows_;  // row m's draft is token m + 1
    MK("lm_sample", lm_sample(*R->q, M, rec_[0], rec_[1], sp, R->sampled, R->flags));
  }
}

// MTP draft layer on rows [0, M): row m joins an input stream row (kMtpMain: the main model's final
// stream R->h; kMtpUploaded: R->mtp_hid; kMtpSelect (M = 1): row mtp_in[16] of the previous MTP call's
// R->mtp_h) with the embedding of token
// R->mtp_in[m] at position R->mtp_in[8 + m]. Uses all-reduce sites site .. site + 2. Leaves the
// draft layer's stream (combined, before its final mixer) in R->mtp_h and the greedy drafts in
// R->sampled.
void Qwen4::submit_mtp(int M, int site, int src_kind) {
  constexpr int H = D::kHidden;
  const int l = D::kLayers;
  for (auto& Rp : ranks_) {
    Rank* R = Rp.get();
    auto& q = *R->q;
    auto& Ly = R->mtp;
    const uint16_t* emb = R->embed;
    const int32_t* tok = R->mtp_in;
    uint16_t* e = R->mtp_e;
    const uint16_t* hid = R->h;
    if (src_kind == kMtpUploaded) hid = R->mtp_hid;
    if (src_kind == kMtpSelect) {
      // one row: the stream of draft row mtp_in[16] of the previous MTP call
      const uint16_t* src = R->mtp_h;
      uint16_t* dst = R->mtp_hid;
      const int32_t* mi = R->mtp_in;
      MK("mtp.sel", q.parallel_for(sycl::range<1>(D::kStream / 8), [=](sycl::id<1> i) {
        reinterpret_cast<sycl::uint4*>(dst)[i] = reinterpret_cast<const sycl::uint4*>(src + static_cast<size_t>(mi[16]) * D::kStream)[i];
      }));
      hid = R->mtp_hid;
    }
    MK("mtp.embed", q.parallel_for(sycl::range<2>(M, H / 8), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1] * 8;
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(e + static_cast<size_t>(m) * H + c) =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(emb + static_cast<size_t>(tok[m]) * H + c);
    }));
    RmsNormDesc ne;
    ne.rows = M, ne.n = H, ne.group = H, ne.x = e, ne.ldx = H, ne.out = e, ne.ldo = H, ne.w = R->mtp_norm_emb,
    ne.w_len = H, ne.eps = 1e-6f;
    MK("mtp.norm", rmsnorm(q, ne));
    RmsNormDesc nh;
    nh.rows = M, nh.n = D::kStream, nh.group = D::kStream, nh.x = hid, nh.ldx = D::kStream, nh.out = R->mtp_hn,
    nh.ldo = D::kStream, nh.w = R->mtp_norm_hid, nh.w_len = D::kStream, nh.eps = 1e-6f;
    MK("mtp.norm", rmsnorm(q, nh));
    MK("mtp.fc", linear(q, R->fc_emb, M, e, H, R->mtp_e2, H, LinOut::Bf16, R->ls));
    for (int r0 = 0; r0 < 4 * M; r0 += D::kMaxM) {
      const int n = std::min(D::kMaxM, 4 * M - r0);
      MK("mtp.fc", linear(q, R->fc_hid, n, R->mtp_hn + static_cast<size_t>(r0) * H, H,
                          R->mtp_hs + static_cast<size_t>(r0) * H, H, LinOut::Bf16, R->ls));
    }
    const uint16_t *pe = R->mtp_e2, *hs = R->mtp_hs;
    uint16_t* h = R->mtp_h;
    MK("mtp.join", q.parallel_for(sycl::range<2>(M, D::kStream), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1];
      const size_t o = static_cast<size_t>(m) * D::kStream + c;
      h[o] = dev::float_to_bf16(dev::bf16_to_float(pe[static_cast<size_t>(m) * H + c % H]) + dev::bf16_to_float(hs[o]));
    }));
    MK("hc.attn", hc_kn_forward(q, M, Ly.attn_hc, R->mtp_h, R->hcs, R->ls, R->mixed, R->inj));
    sub_attention(R, l, M, R->mtp_in + D::kMaxM);
    mixer_out(R, l, M, site);
    MK("hc_combine", hc_combine_norm(q, M, R->mtp_h, R->y, R->inj, R->mtp_h, Ly.mlp_hc.norm_w, R->hcs.normed));
  }
  for (auto& Rp : ranks_) {
    Rank* R = Rp.get();
    auto& q = *R->q;
    sub_moe(R, l, M);
    const uint16_t* y = moe_sum(R, M, site + 1);
    MK("hc_combine", hc_combine_norm(q, M, R->mtp_h, y, R->inj, R->mtp_h, R->mtp_final_hc.norm_w, R->hcs.normed));
    MK("hc.final", hc_kn_mix(q, M, R->mtp_final_hc, R->hcs, R->ls, R->mixed, R->inj));
  }
  sub_head(M, LmSampleParams{}, site + 2, false, true);
}

void Qwen4::last_hidden(uint16_t* host, int M) {
  auto& q = *ranks_[0]->q;
  q.memcpy(host, ranks_[0]->h, static_cast<size_t>(M) * D::kStream * 2).wait();
}

void Qwen4::mtp_step(const uint16_t* hid, const int32_t* tokens, int pos0, int M, int32_t* out_tokens) {
  if (M < 1 || M > D::kMaxM) throw std::runtime_error("Qwen4::mtp_step: M must be 1..8");
  if (pos0 + M > opt_.capacity) throw std::runtime_error("Qwen4::mtp_step: beyond capacity");
  int32_t in[2 * D::kMaxM] = {};
  for (int m = 0; m < M; ++m) in[m] = tokens[m], in[D::kMaxM + m] = pos0 + m;
  for (auto& R : ranks_) {
    R->q->memcpy(R->mtp_in, in, sizeof(in));
    R->q->memcpy(R->mtp_hid, hid, static_cast<size_t>(M) * D::kStream * 2);
  }
  submit_mtp(M, 0, kMtpUploaded);
  if (ar_)
    for (auto& R : ranks_) ar_->end_step(R->r);
  for (auto& q : cl_.q) q.wait();
  if (ar_) ar_->check();
  float p;
  for (int m = 0; m < M; ++m) read_draft(m, out_tokens + m, &p);
}

void Qwen4::read_draft(int row, int32_t* draft, float* prob) const {
  const uint32_t* a = rec_draft_[0] + static_cast<size_t>(row) * kLmRecordWords;
  const uint32_t* b = rec_draft_[1] + static_cast<size_t>(row) * kLmRecordWords;
  auto f = [](uint32_t w) {
    float v;
    std::memcpy(&v, &w, 4);
    return v;
  };
  const float va = f(a[4]), vb = f(b[4]);
  const uint32_t ia = a[4 + kLmCand], ib = b[4 + kLmCand];
  const bool pick_a = va > vb || (va == vb && ia < ib);
  const float top = pick_a ? va : vb;
  const float ma = f(a[0]), mb = f(b[0]), g = std::max(ma, mb);
  const double den = f(a[1]) * std::exp(double(ma) - g) + f(b[1]) * std::exp(double(mb) - g);
  *draft = static_cast<int32_t>(pick_a ? ia : ib);
  *prob = static_cast<float>(std::exp(double(top) - g) / den);
}

// One MTP step on a single row: the stream of row `sel` of the previous MTP call with token `tok` at
// position `pos`. Recorded once as a graph per rank.
void Qwen4::draft_step(int32_t tok, int pos, int sel, int32_t* draft, float* prob) {
  namespace syclex = sycl::ext::oneapi::experimental;
  if (pos >= opt_.capacity) throw std::runtime_error("Qwen4: draft beyond capacity");
  int32_t in[2 * D::kMaxM + 8] = {};
  in[0] = tok, in[D::kMaxM] = pos, in[16] = sel;
  for (auto& R : ranks_) R->q->memcpy(R->mtp_in, in, sizeof(in));
  const bool eager = !use_graphs_ || profile_;
  if (eager) {
    submit_mtp(1, 0, kMtpSelect);
    if (ar_)
      for (auto& R : ranks_) ar_->end_step(R->r);
  } else {
    if (!draft_graph_) {
      auto ng = std::make_unique<StepGraph>();
      for (auto& q : cl_.q) q.wait();
      std::vector<syclex::command_graph<syclex::graph_state::modifiable>> mg;
      for (auto& R : ranks_) mg.emplace_back(R->q->get_context(), R->q->get_device());
      for (size_t r = 0; r < ranks_.size(); ++r) mg[r].begin_recording(*ranks_[r]->q);
      submit_mtp(1, 0, kMtpSelect);
      if (ar_)
        for (auto& R : ranks_) ar_->end_step(R->r);
      for (size_t r = 0; r < ranks_.size(); ++r) mg[r].end_recording(*ranks_[r]->q);
      for (auto& m : mg) ng->exec.push_back(m.finalize());
      draft_graph_ = std::move(ng);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) ranks_[r]->q->ext_oneapi_graph(draft_graph_->exec[r]);
  }
  for (auto& q : cl_.q) q.wait();
  if (ar_) ar_->check();
  read_draft(0, draft, prob);
}

// Drafts after spec_b_ (at position pos_): the first comes from row `sel` of the MTP call that
// just ran inside the last step, the others from single-row MTP steps.
void Qwen4::make_drafts(int sel) {
  auto& d = spec_d_;
  const SpecConfig& cfg = spec_cfg_;
  d.clear();
  if (cfg.max_draft == 0) return;
  int32_t t;
  float p;
  read_draft(sel, &t, &p);
  if (p < cfg.first_prob) return;
  d.push_back(t);
  // A further draft costs a draft step and a verify row; it pays when the chance that every draft
  // up to it is accepted (product of the MTP probabilities, roughly calibrated) is high enough.
  double cum = p;
  while (static_cast<int>(d.size()) < cfg.max_draft && cum >= cfg.run_cum && cum >= cfg.min_cum &&
         pos_ + static_cast<int>(d.size()) + 1 < opt_.capacity) {
    draft_step(d.back(), pos_ + static_cast<int>(d.size()) - 1, sel, &t, &p);
    ++spec_st_.draft_steps;
    sel = 0;
    cum *= p;
    if (cum < cfg.min_cum) break;
    d.push_back(t);
  }
}

void Qwen4::spec_start(int32_t first, const SpecConfig& cfg, const LmSampleParams* sp) {
  if (!mtp_ || last_rows_ < 1) throw std::runtime_error("Qwen4::spec_start: run the prompt with set_mtp(true) first");
  if (cfg.max_draft < 0 || cfg.max_draft > D::kMaxM - 1) throw std::runtime_error("Qwen4::spec_start: max_draft 0..7");
  spec_cfg_ = cfg;
  spec_sp_ = LmSampleParams{};
  spec_sp_.temperature = 0;
  if (sp) spec_sp_ = *sp;
  spec_st_ = SpecStats{};
  spec_b_ = first;
  make_drafts(last_rows_ - 1);
}

void Qwen4::spec_cycle(std::vector<int32_t>& out) {
  int32_t rows[D::kMaxM], o[D::kMaxM];
  rows[0] = spec_b_;
  const int M = 1 + static_cast<int>(spec_d_.size());
  for (int m = 1; m < M; ++m) rows[m] = spec_d_[m - 1];
  if (pos_ + M > opt_.capacity) throw std::runtime_error("Qwen4::spec_cycle: capacity reached");
  const int32_t ctx0[2] = {ple_ctx_[0], ple_ctx_[1]};
  const int pos0 = pos_;
  run_step(rows, M, spec_sp_, 2, o);
  int j = 0;
  while (j + 1 < M && rows[j + 1] == o[j]) ++j;
  // the step advanced position and PLE context over all M rows; keep rows 0..j
  pos_ = pos0 + j + 1;
  int32_t c[2 + D::kMaxM] = {ctx0[0], ctx0[1]};
  for (int m = 0; m <= j; ++m) c[2 + m] = rows[m];
  ple_ctx_[0] = c[j + 1], ple_ctx_[1] = c[j + 2];
  for (int m = 1; m <= j; ++m) out.push_back(rows[m]);
  out.push_back(o[j]);
  ++spec_st_.cycles;
  spec_st_.drafted += M - 1;
  spec_st_.accepted += j;
  spec_b_ = o[j];
  make_drafts(j);
}

Qwen4::SpecStats Qwen4::spec_generate(int32_t first, int n, const SpecConfig& cfg, std::vector<int32_t>& out,
                                      const LmSampleParams* sp) {
  spec_start(first, cfg, sp);
  const size_t goal = out.size() + n;
  std::vector<int32_t> got;
  while (out.size() < goal) {
    got.clear();
    spec_cycle(got);
    for (int32_t t : got)
      if (out.size() < goal) out.push_back(t);
  }
  return spec_st_;
}

// Everything of one step after the input upload, on both queues; no host synchronisation unless a
// check hook asks for it, so it can be recorded as a graph.
void Qwen4::submit_step(int M, const LmSampleParams& sp_in, int mode) {
  LmSampleParams sp = sp_in;
  const bool verify = mode == 2;
  if (verify)
    for (auto& R : ranks_) R->q->memcpy(R->ple_hist, R->ple_st.conv, 9 * D::kStream * 2);
  // Embedding: the stream starts as the token embedding repeated over the 4 hyper-connection streams.
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const uint16_t* emb = R->embed;
    const int32_t* tok = R->tok;
    uint16_t* h = R->h;
    auto emb_ev = q.parallel_for(sycl::range<2>(M, D::kStream / 8), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1] * 8;
      const size_t src = static_cast<size_t>(tok[m]) * D::kHidden + (c % D::kHidden);
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(h + static_cast<size_t>(m) * D::kStream + c) =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(emb + src);
    });
    if (profile_) prof_[R->r].push_back({"embed", emb_ev, emb_ev});
  }

  for (int l = 0; l < D::kLayers; ++l) {
    for (auto& R : ranks_) {
      auto& q = *R->q;
      auto& Ly = R->layer[l];
      if (l == D::kPleLayer) MK("ple", ple_apply(q, M, R->h, R->ple, R->ple_st, R->ple_sc, false));

      // ---- mixer ----
      // hc_norm of this HC was fused into the previous combine, except after the embedding and PLE
      if (l == 0 || l == D::kPleLayer) MK("hc.attn", hc_kn_forward(q, M, Ly.attn_hc, R->h, R->hcs, R->ls, R->mixed, R->inj));
      else MK("hc.attn", hc_kn_mix(q, M, Ly.attn_hc, R->hcs, R->ls, R->mixed, R->inj));
      if (probe_ && R->r == 0) probe_(l, "attn_mixed", pos_, M, D::kHidden, R->mixed, q);
      if (D::is_attention(l)) {
        sub_attention(R.get(), l, M, R->pos);
      } else {
        const PerCard& pc = R->pc;
        const int gn = pc.gdn_n();
        MK("proj_in.gdn", linear(q, Ly.in, M, R->mixed, D::kHidden, R->proj, gn, LinOut::Bf16, R->ls));
        MK("proj_in.ab", linear(q, Ly.in_ab, M, R->mixed, D::kHidden, R->proj + Ly.in.N, gn, LinOut::Bf16, R->ls));
        const GdnShape gs = pc.gdn(M);
        GdnArgs ga{};
        ga.qkv = R->proj;
        ga.ld_qkv = gn;
        ga.z = R->proj + pc.gdn_c();
        ga.ld_z = gn;
        ga.a = R->proj + pc.a_off();
        ga.ld_a = gn;
        ga.b = R->proj + pc.b_off();
        ga.ld_b = gn;
        ga.conv_w = Ly.conv_w;
        ga.A_log = Ly.A_log;
        ga.dt_bias = Ly.dt_bias;
        ga.norm_w = Ly.gnorm;
        ga.conv_state = Ly.conv_state;
        ga.state = Ly.state;
        ga.out = R->core;
        ga.ld_out = pc.core();
        if (verify) ga.state_all = Ly.state_all, ga.conv_state_all = Ly.conv_state_all;
        // decode kernels for every M <= 8 (2-3x faster than the chunked kernel at these sizes)
        ga.workspace = static_cast<char*>(R->gdn_ws) + gdn_counter_bytes(pc.gdn(D::kMaxM));
        MK("gdn", gdn_decode(q, gs, ga));
      }
      mixer_out(R.get(), l, M, 2 * l);
      MK("hc_combine", hc_combine_norm(q, M, R->h, R->y, R->inj, R->h, Ly.mlp_hc.norm_w, R->hcs.normed));

    }
    // Both ranks' mixer work (and its all-reduce) is submitted: probes may now wait on rank 0.
    if (probe_) probe_(l, "mixer_out", pos_, M, D::kHidden, ranks_[0]->y, *ranks_[0]->q);
    for (auto& R : ranks_) {
      auto& q = *R->q;
      // ---- MoE ----
      sub_moe(R.get(), l, M);
      const uint16_t* y = moe_sum(R.get(), M, 2 * l + 1);
      if (l + 1 == D::kPleLayer) {
        MK("hc_combine", hc_combine(q, M, R->h, y, R->inj, R->h));
      } else {
        const uint16_t* nw = l + 1 < D::kLayers ? R->layer[l + 1].attn_hc.norm_w : R->final_hc.norm_w;
        MK("hc_combine", hc_combine_norm(q, M, R->h, y, R->inj, R->h, nw, R->hcs.normed));
      }
    }
    if (probe_) probe_(l, "moe_out", pos_, M, D::kHidden, ar_ ? ranks_[0]->y : ranks_[0]->moe_out, *ranks_[0]->q);
    if (hook_) hook_(l, pos_, M, ranks_[0]->h, *ranks_[0]->q);
  }

  // ---- head ----
  for (auto& R : ranks_) MK("hc.final", hc_kn_mix(*R->q, M, R->final_hc, R->hcs, R->ls, R->mixed, R->inj));
  verify_rows_ = verify ? M - 1 : 0;
  sub_head(M, sp, 2 * D::kLayers, score_tgt_ != nullptr, false);
  verify_rows_ = 0;
  if (mode >= 1) {
    for (auto& R : ranks_) {
      auto& q = *R->q;
      // Accept: rows 1.. of a verify step are drafts; j = drafts the model agrees with. MTP rows: the
      // main model's stream at each row with the token that follows it (verify: the model's own
      // choice, equal to the draft wherever accepted; teacher-forced: the next input token).
      const int32_t *tok = R->tok, *smp = R->sampled, *pos = R->pos;
      int32_t *mi = R->mtp_in, *sj = R->spec_j;
      MK("spec_accept", q.single_task([=] {
        int j = M - 1;
        if (verify)
          for (int m = 0; m + 1 < M; ++m)
            if (tok[m + 1] != smp[m]) {
              j = m;
              break;
            }
        for (int m = 0; m < M; ++m) {
          mi[m] = (verify || m + 1 == M) ? smp[m] : tok[m + 1];
          mi[D::kMaxM + m] = pos[m];
        }
        *sj = j;
      }));
      if (verify) {
        // Roll back to row j: GDN states and conv states from the snapshots, the PLE conv state from
        // [state before the step | this step's conv inputs]. Nothing to do when every draft passed.
        const int SN = static_cast<int>(R->pc.state_floats() / 4), CN = static_cast<int>(R->pc.conv_elems() * 2 / 16);
        const uint64_t* tab = R->gdn_tab;
        MK("spec_commit", q.parallel_for(sycl::nd_range<2>({kGdnLayers, static_cast<size_t>(SN + CN)}, {1, 256}), [=](sycl::nd_item<2> it) {
          const int j = *sj;
          if (j >= M - 1) return;
          const int L = it.get_global_id(0), i = it.get_global_id(1);
          if (i < SN) {
            reinterpret_cast<sycl::float4*>(tab[L * 4])[i] =
                reinterpret_cast<const sycl::float4*>(tab[L * 4 + 1])[static_cast<size_t>(j) * SN + i];
          } else {
            const int c = i - SN;
            reinterpret_cast<sycl::uint4*>(tab[L * 4 + 2])[c] =
                reinterpret_cast<const sycl::uint4*>(tab[L * 4 + 3])[static_cast<size_t>(j) * CN + c];
          }
        }));
        uint16_t* cst = R->ple_st.conv;
        const uint16_t *hist = R->ple_hist, *gvn = R->ple_sc.gvn;
        MK("spec_commit", q.parallel_for(sycl::range<2>(9, D::kStream / 8), [=](sycl::id<2> id) {
          const int j = *sj;
          if (j >= M - 1) return;
          const int t = id[0], c = id[1] * 8, src = j + 1 + t;
          const uint16_t* s = src < 9 ? hist + static_cast<size_t>(src) * D::kStream + c
                                      : gvn + static_cast<size_t>(src - 9) * D::kStream + c;
          *reinterpret_cast<sycl::uint4*>(cst + static_cast<size_t>(t) * D::kStream + c) =
              *reinterpret_cast<const sycl::uint4*>(s);
        }));
      }
    }
    submit_mtp(M, 2 * D::kLayers + 1, kMtpMain);
  }
  if (ar_)
    for (auto& R : ranks_) MK("end_step", ar_->end_step(R->r));
}

// ---- prefill -------------------------------------------------------------------------------------

void Qwen4::embed_images(Rank* R, uint16_t* dst, int ld, int s0, int n, int shift) {
  constexpr int H = D::kHidden;
  for (const auto& f : img_feat_) {
    const int a = std::max(s0 + shift, f.slot), b = std::min(s0 + shift + n, f.slot + f.count);
    if (a >= b) continue;
    if (f.row < 0 || f.row + f.count > opt_.image_tokens)
      throw std::runtime_error("Qwen4: image features past the feature buffer");
    const uint16_t* src = R->img + static_cast<size_t>(f.row + a - f.slot) * H;
    uint16_t* d = dst + static_cast<size_t>(a - s0 - shift) * ld;
    MK("embed.image", R->q->parallel_for(sycl::range<2>(b - a, ld / 8), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1] * 8;
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(d + static_cast<size_t>(m) * ld + c) =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src + static_cast<size_t>(m) * H + c % H);
    }));
  }
}

void Qwen4::prefill(const int32_t* tokens, int n, int32_t next) {
  if (n < 1) return;
  if (pos_ + n > opt_.capacity) throw std::runtime_error("Qwen4::prefill: sequence exceeds capacity");
  if (route_) throw std::runtime_error("Qwen4::prefill: route overrides are for step() only");
  const int C = opt_.prefill_chunk;
  // Paired: passes of up to 2C rows as two micro-batches, so that one computes while the other's
  // all-reduce crosses the link. A pass splits once it has 2 * pf_min_split_ rows (each micro-batch
  // reads every weight again, the MoE's above all) or more than C.
  const bool pair = pf_pair_;
  for (int i = 0; i < n;) {
    const int r = std::min(pair ? 2 * C : C, n - i);
    const int na = (pair && r >= 2 * pf_min_split_) || r > C ? (r + 1) / 2 : r;
    prefill_pass(tokens + i, na, r - na, i + r < n ? tokens[i + r] : next);
    i += r;
  }
}

// Kernel all-reduce (CROCINFER_PF_COPY=0) of n elements of this rank's partial into pf.y (bf16). The sites
// are reused around a ring with a new tag per call (end_step): a rank starts a site's next use only
// after the call before it, which waited for the peer's flag of that call, so the peer had finished
// reading this site's data (in-order queues).
sycl::event Qwen4::pf_allreduce(Rank* R, const void* in, bool bf16_in, int n) {
  const int r = R->r;
  const int site = par_calls_[r]++ % kPfSites;
  sycl::event e = bf16_in ? par_->run_bf16in(r, site, static_cast<const uint16_t*>(in), nullptr, R->pf.y, n)
                          : par_->run(r, site, static_cast<const float*>(in), nullptr, R->pf.y, n);
  par_->end_step(r);
  return e;
}

// Micro-batch b's partial (mixer or MoE) leaves for the peer on the copy engine once the compute
// queue has produced it (copy path only; the kernel path does everything in pf_reduce).
void Qwen4::pf_send(Rank* R, int b, bool moe) {
  if (!pcx_) return;
  auto& B = R->pf.mb[b];
  const size_t count = static_cast<size_t>(B.n) * D::kHidden;
  pcx_->send(R->r, 2 * b + moe, moe ? static_cast<const void*>(B.moe_out) : B.part, count * (moe ? 2 : 4),
             R->q->ext_oneapi_submit_barrier());
}

// The peer's partial of micro-batch b on its way into this card, queued right behind both sends.
void Qwen4::pf_post(Rank* R, int b, bool moe) {
  if (!pcx_) return;
  const size_t count = static_cast<size_t>(R->pf.mb[b].n) * D::kHidden;
  pcx_->post(R->r, 2 * b + moe, count * (moe ? 2 : 4));
}

// The MoE output of micro-batch b after its reduce: pf.y, or mb.moe_out on one card.
const uint16_t* Qwen4::pf_moe_y(Rank* R, int b) const { return ar_ ? R->pf.y : R->pf.mb[b].moe_out; }

// Micro-batch b's all-reduce (the mixer's or the MoE's of layer l) into pf.y, then the residual
// combine: after the mixer with the MLP's input norm, after the MoE with the next layer's (or the
// final) one; plain before the PLE layer, which norms after its own update.
void Qwen4::pf_reduce(Rank* R, int l, int b, bool moe) {
  auto& q = *R->q;
  auto& P = R->pf;
  auto& B = P.mb[b];
  const int n = B.n, count = n * D::kHidden;
  if (pcx_) {
    MK("allreduce", moe ? pcx_->reduce_bf16in(R->r, 2 * b + 1, B.moe_out, P.y, count)
                        : pcx_->reduce(R->r, 2 * b, B.part, P.y, count));
  } else if (par_) {
    MK("allreduce", moe ? pf_allreduce(R, B.moe_out, true, count) : pf_allreduce(R, B.part, false, count));
  }
  // one card: the mixer's projection wrote pf.y, the MoE's sum is mb.moe_out
  const uint16_t* y = moe ? pf_moe_y(R, b) : P.y;
  if (!moe) {
    MK("hc_combine", hc_combine_norm(q, n, B.h, y, B.inj, B.h, R->layer[l].mlp_hc.norm_w, P.hcs.normed));
  } else if (l + 1 == D::kPleLayer) {
    MK("hc_combine", hc_combine(q, n, B.h, y, B.inj, B.h));
  } else {
    const uint16_t* nw = l + 1 < D::kLayers ? R->layer[l + 1].attn_hc.norm_w : R->final_hc.norm_w;
    MK("hc_combine", hc_combine_norm(q, n, B.h, y, B.inj, B.h, nw, P.hcs.normed));
  }
}

// Attention of layer l (D::kLayers: the MTP layer) for micro-batch b's rows of pf.mixed: one GEMM for
// the projections, then QSA (caches; for attention also the selections), the K / V cache rows and
// normed queries, and (with core) attention over every row, each seeing the cache rows before it.
void Qwen4::pf_attention(Rank* R, int l, int b, bool core) {
  auto& q = *R->q;
  auto& P = R->pf;
  auto& B = P.mb[b];
  const int n = B.n;
  auto& Ly = R->layer_at(l);
  const PerCard& pc = R->pc;
  const int ld = pc.attn_n();
  const size_t kv_ld = static_cast<size_t>(opt_.capacity) * kHeadDim;
  MK("proj_in.attn", linear(q, Ly.in, n, P.mixed, D::kHidden, P.proj, ld, LinOut::Bf16, P.ls));
  QsaPrefillDesc qd;
  qd.M = n;
  qd.pos0 = B.pos0;
  qd.pos = B.pos;
  qd.qk = P.proj + pc.qk_off();
  qd.ldqk = ld;
  qd.q_norm_w = Ly.iq_norm;
  qd.k_norm_w = Ly.ik_norm;
  qd.rope = R->rope;
  qd.keys = Ly.ikeys;
  qd.pooled = Ly.pooled;
  qd.capacity = opt_.capacity;
  qd.q = P.qsa_q;
  qd.scores = P.qsa_scores;
  qd.bitmap = P.qsa_bitmap;
  qd.select = core;
  if (const char* e = qsa_prefill_check(qd); *e) throw std::runtime_error(std::string("Qwen4: qsa_prefill: ") + e);
  MK("qsa", qsa_prefill(q, qd));
  for (int g = 0; g < pc.kv(); ++g) {
    AttnPrepDesc pd;
    pd.M = n;
    pd.pos = B.pos;
    pd.qg = P.proj + g * 4096;
    pd.ldqg = ld;
    pd.k = P.proj + pc.k_off() + g * kHeadDim;
    pd.ldk = ld;
    pd.v = P.proj + pc.v_off() + g * kHeadDim;
    pd.ldv = ld;
    pd.q_norm_w = Ly.q_norm;
    pd.k_norm_w = Ly.k_norm;
    pd.rope = R->rope;
    pd.q_out = P.qrope;
    pd.k_cache = Ly.kc + g * kv_ld;
    pd.v_cache = Ly.vc + g * kv_ld;
    MK("attn_prep", attn_prep(q, pd));
    if (!core) continue;
    AttnPrefillDesc ad;
    ad.M = n;
    ad.pos0 = B.pos0;
    ad.q = P.qrope;
    ad.gate = P.proj + g * 4096 + kHeadDim;
    ad.ldg = ld;
    ad.k_cache = pd.k_cache;
    ad.v_cache = pd.v_cache;
    ad.bitmap = P.qsa_bitmap;
    ad.bitmap_ld = qsa_bitmap_ld(opt_.capacity);
    ad.out = P.core + g * kQPerKv * kHeadDim;
    ad.ldo = pc.core();
    if (const char* e = attention_prefill_check(ad); *e) throw std::runtime_error(std::string("Qwen4: attention_prefill: ") + e);
    MK("attention", attention_prefill(q, ad));
  }
}

// Mixer of layer l for micro-batch b (its stream already combined and normed): PLE on its layer, the
// HC mix, attention or GDN, the output projection; the partial then leaves for the peer.
void Qwen4::pf_mixer(Rank* R, int l, int b) {
  constexpr int H = D::kHidden, S = D::kStream;
  auto& q = *R->q;
  auto& Ly = R->layer[l];
  auto& P = R->pf;
  auto& B = P.mb[b];
  const int n = B.n;
  if (l == D::kPleLayer && n > kPleConvState) {
    PleScratch sc = R->ple_sc;
    sc.emb = B.emb, sc.kv = P.ple_kv, sc.gv = P.ple_gv, sc.gvn = P.ple_gvn;
    MK("ple", ple_apply_prefill(q, n, B.h, R->ple, R->ple_kv_kn, R->ple_st, sc));
  } else if (l == D::kPleLayer) {
    for (int m0 = 0; m0 < n; m0 += D::kMaxM) {
      PleScratch sc = R->ple_sc;
      sc.emb = B.emb + static_cast<size_t>(m0) * kPleDim;
      MK("ple", ple_apply(q, std::min(D::kMaxM, n - m0), B.h + static_cast<size_t>(m0) * S, R->ple, R->ple_st, sc,
                          false));
    }
  }
  if (l == 0 || l == D::kPleLayer)
    MK_HC("hc.attn", true, hc_kn_forward(q, n, Ly.attn_hc, B.h, P.hcs, P.ls, P.mixed, B.inj, hc_ev));
  else
    MK_HC("hc.attn", false, hc_kn_mix(q, n, Ly.attn_hc, P.hcs, P.ls, P.mixed, B.inj, hc_ev));
  if (D::is_attention(l)) {
    pf_attention(R, l, b, true);
  } else {
    const int gn = R->pc.gdn_n();
    MK("proj_in.gdn", linear(q, Ly.in, n, P.mixed, H, P.proj, gn, LinOut::Bf16, P.ls));
    MK("proj_in.ab", linear(q, Ly.in_ab, n, P.mixed, H, P.proj + Ly.in.N, gn, LinOut::Bf16, P.ls));
    GdnArgs ga{};
    ga.qkv = P.proj;
    ga.ld_qkv = gn;
    ga.z = P.proj + R->pc.gdn_c();
    ga.ld_z = gn;
    ga.a = P.proj + R->pc.a_off();
    ga.ld_a = gn;
    ga.b = P.proj + R->pc.b_off();
    ga.ld_b = gn;
    ga.conv_w = Ly.conv_w;
    ga.A_log = Ly.A_log;
    ga.dt_bias = Ly.dt_bias;
    ga.norm_w = Ly.gnorm;
    ga.conv_state = Ly.conv_state;
    ga.state = Ly.state;
    ga.out = P.core;
    ga.ld_out = R->pc.core();
    ga.workspace = P.gdn_ws;
    MK("gdn", gdn_forward(q, R->pc.gdn(n), ga));
  }
  // two cards: this rank's fp32 partial, on its way to the peer; one card: the bf16 sum itself
  if (ar_) MK("proj_out", linear(q, Ly.out, n, P.core, R->pc.core(), B.part, H, LinOut::F32, P.ls));
  else MK("proj_out", linear(q, Ly.out, n, P.core, R->pc.core(), P.y, H, LinOut::Bf16, P.ls));
  pf_send(R, b, false);
}

// MoE block of layer l for micro-batch b (as sub_moe): HC mix, router, shared expert and routing over
// all rows, then the routed experts grouped by expert (moe_prefill) -> mb.moe_out, which then leaves
// for the peer.
void Qwen4::pf_moe(Rank* R, int l, int b) {
  constexpr int H = D::kHidden;
  auto& q = *R->q;
  auto& Ly = R->layer_at(l);
  auto& P = R->pf;
  auto& B = P.mb[b];
  const int n = B.n;
  MK_HC("hc.mlp", false, hc_kn_mix(q, n, Ly.mlp_hc, P.hcs, P.ls, P.mixed, B.inj, hc_ev));
  if (probe_ && R->r == 0) probe_(l, "mlp_mixed", B.pos0, n, H, P.mixed, q);
  const PerCard& pc = R->pc;
  MoeGlueShape gls;
  gls.M = n;
  gls.Is = pc.is();
  MK("moe_router", linear(q, Ly.router, n, P.mixed, H, P.glue_y, pc.glue_ld(), LinOut::F32Round, P.ls));
  MK("moe_shared_gu", linear(q, Ly.sgu, n, P.mixed, H, P.glue_y + 272, pc.glue_ld(), LinOut::F32Round, P.ls));
  MoeRouteArgs ra{P.glue_y, pc.glue_ld(), 272, 272 + pc.is(), 256, P.topk_w, P.topk_ids, P.glue_act, P.sgate};
  MK("moe_route", moe_route(q, gls, ra));
  MK("moe_shared_down", linear(q, Ly.sdown, n, P.glue_act, pc.is(), P.shared, H, LinOut::F32, P.ls));
  MK("moe_prefill", routed_experts(q, pc, Ly, R->mx4, true, n, B.moe_out, P.mixed, P.topk_w, P.topk_ids, P.moe_ws, P.shared,
                                   P.sgate));
  pf_send(R, b, true);
}

// One pass: na rows, then (paired) nb more. Per layer the micro-batches take turns: A's mixer, B's
// mixer (while A's partial crosses), A's MoE (while B's crosses), B's MoE, ... Every cache and state
// (GDN, conv, KV, QSA, PLE) is written by A before B reads it, in queue order.
void Qwen4::prefill_pass(const int32_t* tokens, int na, int nb, int32_t next) {
  constexpr int H = D::kHidden, S = D::kStream;
  const int C = opt_.prefill_chunk;
  const int nmb = nb > 0 ? 2 : 1;
  for (int b = 0; b < nmb; ++b) {
    const int32_t* t = tokens + (b ? na : 0);
    const int n = b ? nb : na, p0 = pos_ + (b ? na : 0);
    const int32_t nx = b == 0 && nb > 0 ? tokens[na] : next;
    int32_t* in = pf_in_host_[b];
    for (int m = 0; m < n; ++m) {
      in[m] = t[m];
      in[C + m] = p0 + m;
      in[2 * C + m] = m + 1 < n ? t[m + 1] : nx;
    }
    ple_gather_host(ranks_[0]->hp, ple_table_, ranks_[0]->ple.scale, ple_ctx_, t, n, pf_emb_host_[b]);
    for (auto& Rp : ranks_) {
      Rank* R = Rp.get();
      auto& q = *R->q;
      auto& B = R->pf.mb[b];
      B.n = n, B.pos0 = p0;
      q.memcpy(B.in, in, static_cast<size_t>(3 * C) * 4);
      q.memcpy(B.emb, pf_emb_host_[b], static_cast<size_t>(n) * kPleDim * 2);
      const uint16_t* emb = R->embed;
      const int32_t* tok = B.tok;
      uint16_t* h = B.h;
      MK("embed", q.parallel_for(sycl::range<2>(n, S / 8), [=](sycl::id<2> i) {
        const int m = i[0], c = i[1] * 8;
        const size_t src = static_cast<size_t>(tok[m]) * H + (c % H);
        *reinterpret_cast<sycl::vec<uint16_t, 8>*>(h + static_cast<size_t>(m) * S + c) =
            *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(emb + src);
      }));
      embed_images(R, h, S, p0, n, 0);
    }
  }

  auto each = [&](auto fn) {
    for (auto& Rp : ranks_) fn(Rp.get());
  };
  auto after_moe = [&](int l, int b) {  // the MoE all-reduce and combine of layer l, then probes
    each([&](Rank* R) { pf_reduce(R, l, b, true); });
    const auto& B = ranks_[0]->pf.mb[b];
    if (probe_) probe_(l, "moe_out", B.pos0, B.n, H, pf_moe_y(ranks_[0].get(), b), *ranks_[0]->q);
    if (hook_) hook_(l, B.pos0, B.n, B.h, *ranks_[0]->q);
  };
  for (int l = 0; l < D::kLayers; ++l) {
    for (int b = 0; b < nmb; ++b) {
      if (l > 0) after_moe(l - 1, b);
      each([&](Rank* R) { pf_mixer(R, l, b); });
      each([&](Rank* R) { pf_post(R, b, false); });
      const auto& B = ranks_[0]->pf.mb[b];
      if (probe_) probe_(l, "attn_mixed", B.pos0, B.n, H, ranks_[0]->pf.mixed, *ranks_[0]->q);
    }
    for (int b = 0; b < nmb; ++b) {
      each([&](Rank* R) { pf_reduce(R, l, b, false); });
      const auto& B = ranks_[0]->pf.mb[b];
      if (probe_) probe_(l, "mixer_out", B.pos0, B.n, H, ranks_[0]->pf.y, *ranks_[0]->q);
      each([&](Rank* R) { pf_moe(R, l, b); });
      each([&](Rank* R) { pf_post(R, b, true); });
    }
  }
  for (int b = 0; b < nmb; ++b) after_moe(D::kLayers - 1, b);

  // MTP layer: only its cache writes matter for the prompt (indexer keys, pooled blocks, KV), so it
  // stops after attention prep. Row m joins the final stream at position p with the token at p + 1.
  // Its scratch: token embeddings in core / y, the normed input stream in hcs.u, fc_hidden's output
  // and the joined stream in the micro-batch's h.
  if (mtp_) {
    for (int b = 0; b < nmb; ++b)
      for (auto& Rp : ranks_) {
        Rank* R = Rp.get();
        auto& q = *R->q;
        auto& P = R->pf;
        auto& B = P.mb[b];
        const int n = B.n;
        const uint16_t* emb = R->embed;
        const int32_t* tok = B.next;
        uint16_t *e = P.core, *e2 = P.y, *hn = P.hcs.u, *h = B.h;
        MK("mtp.embed", q.parallel_for(sycl::range<2>(n, H / 8), [=](sycl::id<2> i) {
          const int m = i[0], c = i[1] * 8;
          *reinterpret_cast<sycl::vec<uint16_t, 8>*>(e + static_cast<size_t>(m) * H + c) =
              *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(emb + static_cast<size_t>(tok[m]) * H + c);
        }));
        embed_images(R, e, H, B.pos0, n, 1);
        RmsNormDesc ne;
        ne.rows = n, ne.n = H, ne.group = H, ne.x = e, ne.ldx = H, ne.out = e, ne.ldo = H, ne.w = R->mtp_norm_emb,
        ne.w_len = H, ne.eps = 1e-6f;
        MK("mtp.norm", rmsnorm(q, ne));
        RmsNormDesc nh;
        nh.rows = n, nh.n = S, nh.group = S, nh.x = h, nh.ldx = S, nh.out = hn, nh.ldo = S, nh.w = R->mtp_norm_hid,
        nh.w_len = S, nh.eps = 1e-6f;
        MK("mtp.norm", rmsnorm(q, nh));
        MK("mtp.fc", linear(q, R->fc_emb, n, e, H, e2, H, LinOut::Bf16, P.ls));
        MK("mtp.fc", linear(q, R->fc_hid, 4 * n, hn, H, h, H, LinOut::Bf16, P.ls));  // [n][4][2048] rows
        MK("mtp.join", q.parallel_for(sycl::range<2>(n, S), [=](sycl::id<2> i) {
          const int m = i[0], c = i[1];
          const size_t o = static_cast<size_t>(m) * S + c;
          h[o] = dev::float_to_bf16(dev::bf16_to_float(e2[static_cast<size_t>(m) * H + c % H]) + dev::bf16_to_float(h[o]));
        }));
        MK_HC("hc.attn", true, hc_kn_forward(q, n, R->mtp.attn_hc, h, P.hcs, P.ls, P.mixed, B.inj, hc_ev));
        pf_attention(R, D::kLayers, b, false);
      }
  }
  for (auto& q : cl_.q) q.wait();
  if (pcx_) pcx_->wait();
  if (par_) par_->check();
  pos_ += na + nb;
}
#undef MK
#undef MK_HC

std::vector<std::pair<std::string, double>> Qwen4::take_profile(int rank) {
  // In-order queue: each mark's time is the gap from the previous mark's end to its own end.
  std::vector<std::pair<std::string, double>> out;
  uint64_t prev = 0;
  for (auto& m : prof_[rank]) {
    const uint64_t st = m.last.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t en = m.last.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (!prev) prev = st;
    out.emplace_back(m.name, (en - prev) * 1e-6);
    prev = en;
  }
  prof_[rank].clear();
  return out;
}

std::vector<std::pair<std::string, double>> Qwen4::bench_sections(int M, int reps) {
  // Rank 0 alone, layer 0 (GDN) and 3 (attention) weights, current caches/state (garbage is fine:
  // only timing matters). Each section is recorded `reps` times into one graph and replayed.
  namespace syclex = sycl::ext::oneapi::experimental;
  auto& R = *ranks_[0];
  auto& q = *R.q;
  q.wait();
  // CROCINFER_FLUSH=1: read a 256 MB buffer before every call (weights and state come from DRAM, as in a
  // real step); the flushes are timed alone and subtracted.
  const bool flush = std::getenv("CROCINFER_FLUSH") != nullptr;
  const size_t fl_n = (size_t(256) << 20) / 16;
  sycl::uint4* fl = flush ? sycl::malloc_device<sycl::uint4>(fl_n, q) : nullptr;
  uint32_t* fl_sink = flush ? sycl::malloc_device<uint32_t>(1, q) : nullptr;
  if (flush) q.memset(fl, 0, fl_n * 16).wait();
  auto do_flush = [&] {
    q.parallel_for(sycl::range<1>(fl_n), [=](sycl::id<1> i) {
      const sycl::uint4 v = fl[i];
      if (v[0] == 0x12345u) fl_sink[0] = v[1];
    });
  };
  auto replay = [&](const std::function<void()>& body, bool with_flush) {
    syclex::command_graph<syclex::graph_state::modifiable> g(q.get_context(), q.get_device());
    g.begin_recording(q);
    for (int i = 0; i < reps; ++i) {
      if (with_flush) do_flush();
      body();
    }
    g.end_recording(q);
    auto ex = g.finalize();
    q.ext_oneapi_graph(ex).wait();
    double best = 1e30;
    for (int t = 0; t < 5; ++t) {
      auto t0 = std::chrono::steady_clock::now();
      q.ext_oneapi_graph(ex).wait();
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return best / reps;
  };
  const double flush_us = flush ? replay([] {}, true) : 0.0;
  auto time_graph = [&](const std::function<void()>& body) { return replay(body, flush) - flush_us; };
  std::vector<std::pair<std::string, double>> out;
  auto& G = R.layer[0];
  auto& A = R.layer[3];
  const PerCard& pc = R.pc;
  const int gn = pc.gdn_n(), an = pc.attn_n(), gl = pc.glue_ld();
  out.emplace_back("hc (forward)", time_graph([&] { hc_kn_forward(q, M, G.attn_hc, R.h, R.hcs, R.ls, R.mixed, R.inj); }));
  out.emplace_back("  hc down", time_graph([&] { linear(q, G.attn_hc.down, M, R.hcs.normed, D::kStream, R.hcs.dn, 260, LinOut::F32, R.ls); }));
  out.emplace_back("  hc up", time_graph([&] { linear(q, G.attn_hc.up, M, R.hcs.act, 256, R.hcs.u, D::kStream, LinOut::Bf16, R.ls); }));
  out.emplace_back("  hc inject", time_graph([&] { linear(q, G.attn_hc.inject, M, R.hcs.normed, D::kStream, R.hcs.dn + 256, 260, LinOut::F32, R.ls); }));
  out.emplace_back("hc_combine", time_graph([&] { hc_combine(q, M, R.h, R.y, R.inj, R.h); }));
  out.emplace_back("proj_in.gdn", time_graph([&] { linear(q, G.in, M, R.mixed, D::kHidden, R.proj, gn, LinOut::Bf16, R.ls); }));
  out.emplace_back("proj_in.ab", time_graph([&] { linear(q, G.in_ab, M, R.mixed, D::kHidden, R.proj + G.in.N, gn, LinOut::Bf16, R.ls); }));
  out.emplace_back("proj_in.attn", time_graph([&] { linear(q, A.in, M, R.mixed, D::kHidden, R.proj, an, LinOut::Bf16, R.ls); }));
  out.emplace_back("proj_out", time_graph([&] { linear(q, G.out, M, R.core, pc.core(), R.part, D::kHidden, LinOut::F32, R.ls); }));
  out.emplace_back("lm_head", time_graph([&] { linear(q, R.lm_head, M, R.mixed, D::kHidden, R.logits, pc.vocab(), LinOut::F32Round, R.ls); }));
  out.emplace_back("gdn", time_graph([&] {
    const GdnShape gs = pc.gdn(M);
    GdnArgs ga{};
    ga.qkv = R.proj, ga.ld_qkv = gn, ga.z = R.proj + pc.gdn_c(), ga.ld_z = gn;
    ga.a = R.proj + pc.a_off(), ga.ld_a = gn, ga.b = R.proj + pc.b_off(), ga.ld_b = gn;
    ga.conv_w = G.conv_w, ga.A_log = G.A_log, ga.dt_bias = G.dt_bias, ga.norm_w = G.gnorm;
    ga.conv_state = G.conv_state, ga.state = G.state, ga.out = R.core, ga.ld_out = pc.core(), ga.workspace = R.gdn_ws;
    gdn_forward(q, gs, ga);
  }));
  out.emplace_back("moe_glue", time_graph([&] {
    MoeGlueShape gls;
    gls.M = M;
    gls.Is = pc.is();
    linear(q, G.router, M, R.mixed, D::kHidden, R.glue_y, gl, LinOut::F32Round, R.ls);
    linear(q, G.sgu, M, R.mixed, D::kHidden, R.glue_y + 272, gl, LinOut::F32Round, R.ls);
    MoeRouteArgs ra{R.glue_y, gl, 272, 272 + pc.is(), 256, R.topk_w, R.topk_ids, R.glue_act, R.sgate};
    moe_route(q, gls, ra);
    linear(q, G.sdown, M, R.glue_act, pc.is(), R.shared, D::kHidden, LinOut::F32, R.ls);
  }));
  {
    MoeGlueShape gls;
    gls.M = M;
    gls.Is = pc.is();
    MoeRouteArgs ra{R.glue_y, gl, 272, 272 + pc.is(), 256, R.topk_w, R.topk_ids, R.glue_act, R.sgate};
    out.emplace_back("  router", time_graph([&] { linear(q, G.router, M, R.mixed, D::kHidden, R.glue_y, gl, LinOut::F32Round, R.ls); }));
    out.emplace_back("  shared gu", time_graph([&] { linear(q, G.sgu, M, R.mixed, D::kHidden, R.glue_y + 272, gl, LinOut::F32Round, R.ls); }));
    out.emplace_back("  route", time_graph([&] { moe_route(q, gls, ra); }));
    out.emplace_back("  shared down", time_graph([&] { linear(q, G.sdown, M, R.glue_act, pc.is(), R.shared, D::kHidden, LinOut::F32, R.ls); }));
  }
  // The whole MoE chain: a section's cold cost depends on what runs before it (moe_decode alone
  // after the flush overstated a rewrite's gain by 4.5 us; in the chain it was 0.5 us).
  out.emplace_back("moe (whole chain)", time_graph([&] {
    MoeGlueShape gls;
    gls.M = M;
    gls.Is = pc.is();
    linear(q, G.router, M, R.mixed, D::kHidden, R.glue_y, gl, LinOut::F32Round, R.ls);
    linear(q, G.sgu, M, R.mixed, D::kHidden, R.glue_y + 272, gl, LinOut::F32Round, R.ls);
    MoeRouteArgs ra{R.glue_y, gl, 272, 272 + pc.is(), 256, R.topk_w, R.topk_ids, R.glue_act, R.sgate};
    moe_route(q, gls, ra);
    linear(q, G.sdown, M, R.glue_act, pc.is(), R.shared, D::kHidden, LinOut::F32, R.ls);
    routed_experts(q, pc, G, R.mx4, false, M, R.moe_out, R.mixed, R.topk_w, R.topk_ids, R.moe_ws, R.shared, R.sgate);
  }));
  out.emplace_back(R.mx4 ? "moe_mxfp4_decode" : "moe_decode", time_graph([&] {
    routed_experts(q, pc, G, R.mx4, false, M, R.moe_out, R.mixed, R.topk_w, R.topk_ids, R.moe_ws, R.shared, R.sgate);
  }));
  out.emplace_back("empty kernel", time_graph([&] { q.single_task([] {}); }));
  // Rendezvous-bound sections need both ranks: time the all-reduce alone, both graphs replayed.
  if (ar_) {
    std::vector<syclex::command_graph<syclex::graph_state::executable>> ex;
    for (int r = 0; r < 2; ++r) {
      auto& Rr = *ranks_[r];
      syclex::command_graph<syclex::graph_state::modifiable> g(Rr.q->get_context(), Rr.q->get_device());
      g.begin_recording(*Rr.q);
      for (int i = 0; i < reps; ++i) ar_->run(r, i % (2 * D::kLayers), Rr.part, nullptr, Rr.y, M * D::kHidden);
      ar_->end_step(r);
      g.end_recording(*Rr.q);
      ex.push_back(g.finalize());
    }
    double best = 1e30;
    for (int t = 0; t < 6; ++t) {
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < 2; ++r) ranks_[r]->q->ext_oneapi_graph(ex[r]);
      for (int r = 0; r < 2; ++r) ranks_[r]->q->wait();
      if (t) best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    ar_->check();
    out.emplace_back("allreduce", best / reps);
  }
  return out;
}

}  // namespace crocinfer::model

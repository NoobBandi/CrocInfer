// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano forward, see src/model/nano.h.
#include "model/nano.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "crocinfer/gdp.h"
#include "crocinfer/gemm.h"
#include "crocinfer/gemv_kn.h"
#include "crocinfer/gemv_mx8.h"
#include "crocinfer/gemv_nk.h"
#include "crocinfer/lm_sample.h"
#include "crocinfer/moe_mxfp4.h"
#include "crocinfer/nano_mqa.h"
#include "crocinfer/nano_glue.h"

namespace crocinfer::model {
namespace {

using D = NanoDims;
using io::DType;
using pack::Layout;

constexpr int kPartW = D::kD + D::kLatent;  // all-reduce row: mixer partial | latent partial
constexpr int kRouterN = D::kExperts + D::kLatent;
constexpr int kLatHalf = D::kLatent / 2;
constexpr int kFfnHidden = 6144;  // dense FFN hidden per rank (the widest MXFP8 activation)
constexpr int kGdpCore = 768;     // 12 heads x 64 per rank
constexpr int kMqaCore = 2048;    // 8 heads x 256 per rank
constexpr int kInWords = 32 + 8 * D::kMaxM;  // + LmRowParams [8] at word 32 (step_batch)
constexpr int kRowWords = 32;
constexpr int kMqaQkv = 2560;     // q (8 x 256) | k 256 | v 256
constexpr int kIdxKw = 144;       // indexer wk 128 | weights_proj 4 | zero padding
constexpr int kPfRowsPerPass = 128;
constexpr int kGdpHeads = 12;     // per rank
constexpr int kGdpC = 8448;       // conv channels per rank: q 1536 | k 4608 | v 2304
constexpr int kGdpProj = 9264;    // in_proj columns: conv channels | gate 768 | decay 12 | beta 36
constexpr size_t kGdpState = static_cast<size_t>(kGdpHeads) * 64 * 128;  // fp32
// all-reduce sites: 2 per block, then the MTP head's three
constexpr int kMtpSite = 2 * D::kBlocks;
constexpr int kPfSites = 4;       // prefill all-reduces: a ring of sites, end_step() after each
constexpr int kMaxMb = 3;         // prefill micro-batches per pass
constexpr size_t kMx8TmpElems = static_cast<size_t>(9216) * 3072;  // largest MXFP8 matrix (fp8 GDP in_proj)
constexpr int kGdpProjQ = 9216;   // in_proj columns quantised to MXFP8 (conv channels | gate); the rest bf16

std::string B(int b) { return "b" + std::to_string(b) + "."; }

// Records probes of rank 0 and runs them once both ranks' work up to the same all-reduce is
// submitted (a probe waits on rank 0's queue; a rank waiting alone would spin against a peer that
// is not enqueued yet).
struct Probes {
  const NanoProbe* fn;
  sycl::queue* q0;
  int block, M;
  std::vector<std::function<void()>> pend;
  void operator()(int r, const char* name, int width, char dt, const void* p) {
    if (r != 0 || !*fn) return;
    const NanoProbe* f = fn;
    sycl::queue* q = q0;
    const int b = block, m = M;
    pend.push_back([=] { (*f)(b, name, m, width, dt, p, *q); });
  }
  void flush() {
    for (auto& f : pend) f();
    pend.clear();
  }
};

}  // namespace

struct Nano::Rank {
  int r = 0;
  sycl::queue* q = nullptr;
  std::unique_ptr<rt::Weights> w;
  std::vector<void*> owned;

  template <typename T>
  T* dev(size_t n) {
    T* p = sycl::malloc_device<T>(n, *q);
    if (!p) throw std::runtime_error(rt::device_alloc_error("Nano", r, n * sizeof(T)));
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
  Mx8 mx8w(const std::string& name) const {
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
  Kn knw(const std::string& name) const {
    const auto& t = w->get(name, Layout::KN, DType::BF16);
    return {t.as<uint16_t>(), static_cast<int>(t.meta->dim(0)), static_cast<int>(t.meta->dim(1))};
  }

  struct Moe {
    const uint16_t* sc_norm = nullptr;
    Kn router, up_proj;
    const float* bias = nullptr;
    const uint8_t *w1 = nullptr, *s1 = nullptr, *w2 = nullptr, *s2 = nullptr;
    const uint16_t* lat_norm = nullptr;
    Mx8 sh1, sh2;
  };
  Moe load_moe(const std::string& p) const {
    Moe m;
    m.sc_norm = bf(p + "sc_norm");
    m.router = knw(p + "router");
    if (m.router.N != kRouterN || m.router.K != D::kD) throw std::runtime_error("Nano: " + p + "router shape");
    m.bias = w->get(p + "router_bias", Layout::RowMajor, DType::F32).as<float>();
    m.w1 = u8(p + "w1"), m.s1 = u8(p + "w1_scale"), m.w2 = u8(p + "w2"), m.s2 = u8(p + "w2_scale");
    m.lat_norm = bf(p + "lat_norm");
    m.up_proj = knw(p + "up_proj");
    if (m.up_proj.K != kLatHalf) throw std::runtime_error("Nano: pack has a column-split up_proj; repack");
    m.sh1 = mx8w(p + "sh_w1"), m.sh2 = mx8w(p + "sh_w2");
    return m;
  }
  struct Mqa {
    Mx8 qkv, wo, idx_wq;
    Kn idx_kw;
    const uint16_t *iq_w = nullptr, *iq_b = nullptr, *ik_w = nullptr, *ik_b = nullptr;
    NanoMqaCache cache;                 // the selected slot's
    std::vector<NanoMqaCache> caches;   // per slot
  };
  Mqa load_mqa(const std::string& p) const {
    Mqa a;
    a.qkv = mx8w(p + "qkv"), a.wo = mx8w(p + "wo"), a.idx_wq = mx8w(p + "idx_wq");
    a.idx_kw = knw(p + "idx_kw");
    a.iq_w = bf(p + "idx_q_norm_w"), a.iq_b = bf(p + "idx_q_norm_b");
    a.ik_w = bf(p + "idx_k_norm_w"), a.ik_b = bf(p + "idx_k_norm_b");
    if (a.wo.K != kMqaCore) throw std::runtime_error("Nano: " + p + "wo shape");
    if (a.qkv.N != kMqaQkv || a.idx_kw.N != kIdxKw) throw std::runtime_error("Nano: " + p + "qkv / idx_kw shape");
    return a;
  }
  struct Gdp {
    Kn in_proj, wo;
    Mx8 in_q;  // NanoOptions::fp8_in_proj: in_proj columns [0, 9216) as MXFP8
    Kn in_tail;  // and columns [9216, 9264) (decay, beta) bf16 [3072][48]
    const uint16_t *conv = nullptr, *A_log = nullptr, *dt_bias = nullptr, *o_norm = nullptr;
    float* state = nullptr;          // [12][64][128] fp32
    uint16_t* conv_state = nullptr;  // [3][8448] bf16
    float* snap_state = nullptr;     // prefix snapshot of both
    uint16_t* snap_conv = nullptr;
    float* state_all = nullptr;      // [7][12][64][128]: after each verify row but the last
    uint16_t* conv_all = nullptr;    // [7][3][8448]
    // per slot (state, conv_state, snap_* above are the selected slot's)
    std::vector<float*> st, snap_st;
    std::vector<uint16_t*> cv, snap_cv;
  };
  Gdp load_gdp(const std::string& p) const {
    Gdp g;
    g.in_proj = knw(p + "in_proj"), g.wo = knw(p + "wo");
    g.conv = bf(p + "conv"), g.A_log = bf(p + "A_log"), g.dt_bias = bf(p + "dt_bias"), g.o_norm = bf(p + "o_norm");
    if (g.wo.K != kGdpCore) throw std::runtime_error("Nano: " + p + "wo shape");
    if (g.in_proj.N != kGdpProj || g.in_proj.K != D::kD) throw std::runtime_error("Nano: " + p + "in_proj shape");
    return g;
  }

  struct Blk {
    const uint16_t *attn_read, *attn_write, *attn_retain, *attn_norm;
    const uint16_t *ffn_read = nullptr, *ffn_write = nullptr, *ffn_retain = nullptr, *ffn_norm = nullptr;
    const uint16_t* sc_read = nullptr;
    Gdp gdp;
    Mqa mqa;
    Moe moe;
    Mx8 ff1, ff2;
  };
  std::vector<Blk> blk;
  const uint16_t *readout = nullptr, *norm = nullptr, *lm_head = nullptr;
  Mx8 lm_head_q;  // NanoOptions::fp8_draft_head: MXFP8 copy of lm_head for the MTP drafts
  struct Mtp {
    const uint16_t *norm_e, *norm_h, *attn_norm, *ffn_norm, *out_norm;
    Mx8 linear;
    Mqa mqa;
    Moe moe;
  } mtp;

  std::vector<uint16_t*> snap_fins;  // per slot ([3072]; snap_fin is the selected slot's)
  // Points the per-sequence buffers at slot s.
  void bind(int s) {
    for (auto& k : blk) {
      if (!k.gdp.st.empty()) {
        k.gdp.state = k.gdp.st[s], k.gdp.conv_state = k.gdp.cv[s];
        k.gdp.snap_state = k.gdp.snap_st[s], k.gdp.snap_conv = k.gdp.snap_cv[s];
      }
      if (!k.mqa.caches.empty()) k.mqa.cache = k.mqa.caches[s];
    }
    mtp.mqa.cache = mtp.mqa.caches[s];
    snap_fin = snap_fins[s];
  }
  const std::vector<int>* bs = nullptr;  // step_batch: the slot of every row (one sequence per row)

  // activations (M <= 8)
  float* S = nullptr;          // [8][3][3072]
  uint16_t* emb = nullptr;     // [8][3072] embedding rows of the step
  uint16_t* x_mix = nullptr;   // [8][3072]
  uint16_t* x_sc = nullptr;    // [8][3072]
  uint16_t* x_ffn = nullptr;   // [8][3072]
  uint16_t* core = nullptr;    // [8][2048] mixer core output (wo input)
  uint16_t* proj = nullptr;    // [8][9264] GDP in_proj output
  uint16_t* qkvb = nullptr;    // [8][2560] MQA q | k | v
  uint16_t* lnb = nullptr;     // [8][3072] indexer q_input_norm(x)
  uint16_t* qi = nullptr;      // [8][512] indexer queries
  uint16_t* kiw = nullptr;     // [8][144] indexer key (pre-norm) | weights
  int32_t* in_dev = nullptr;       // [32]: tokens 8 | positions 8 | sampler step, seed lo, seed hi
  int32_t* pos_dev = nullptr;      // [8] positions of the step's rows
  int32_t* tok_dev = nullptr;      // [8] the step's tokens (verify: rows 1.. are the drafts)
  const uint32_t* ctl = nullptr;   // the sampler step and seed words
  int32_t* mtp_pos_dev = nullptr;  // [8] MTP positions
  const LmRowParams* rows_dev = nullptr;  // [8] per-row sampling settings (step_batch)
  void* mqa_dec_ws = nullptr;
  void* moe_pf_ws = nullptr;  // moe_mxfp4_prefill, sized for `rows`
  void* mqa_pf_ws = nullptr;
  size_t mqa_pf_bytes = 0, moe_pf_bytes = 0;
  int capacity = 0;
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
  uint16_t* fin = nullptr;     // [8][3072] final hidden of the last step
  uint16_t* snap_fin = nullptr;  // [3072] the final hidden of the row before the prefix snapshot
  float* logits = nullptr;     // [8][131072]
  void* cand_ws = nullptr;     // lm_candidates workspace
  int32_t* sampled = nullptr;  // [8]
  uint32_t* sflags = nullptr;  // [8]
  // MTP
  uint16_t* hin = nullptr;     // [8][3072] host-supplied hidden
  uint16_t* m_in = nullptr;    // [8][3072] this rank's normed half of the mtp_linear input
  float* z = nullptr;          // [8][3072]
  float* rr = nullptr;         // [8][3072] z + attention
  uint16_t* m_out = nullptr;   // [8][3072] MTP output hidden of the last mtp_step
  float* moe_ws = nullptr;
  // prefill
  int rows = D::kMaxM;         // activation buffer rows: max(8, prefill chunk)
  // What a prefill micro-batch keeps between its phases: S, emb, x_mix, x_sc, part, part2 of its own
  // (mb[0] is the allocation above, the others exist with pairing); fin rows [row0, row0 + n) of a
  // buffer of kMaxMb * rows. The other activations are scratch of one phase.
  struct Mb {
    float *S = nullptr, *part = nullptr, *part2 = nullptr;
    uint16_t *emb = nullptr, *x_mix = nullptr, *x_sc = nullptr;
  } mb[kMaxMb];
  uint16_t* fin0 = nullptr;
  void use(int b, int row0) {
    S = mb[b].S, part = mb[b].part, part2 = mb[b].part2;
    emb = mb[b].emb, x_mix = mb[b].x_mix, x_sc = mb[b].x_sc;
    fin = fin0 + static_cast<size_t>(row0) * D::kD;
  }
  uint16_t* kn_tmp = nullptr;  // [6144 * 3072] bf16: an MXFP8 matrix dequantised to KN for the GEMM
  float* ftmp = nullptr;       // [rows][3072] fp32
  void* gemm_ws = nullptr;
  size_t gemm_ws_n = 0;
  void* gdp_ws = nullptr;
  float* kn_scratch = nullptr;
  uint32_t* kn_ctr = nullptr;
  size_t kn_scratch_n = 0, kn_ctr_n = 0;

  void gemm_bf16(const uint16_t* w, int K, int N, int M, const uint16_t* x, int ldx, void* out, int ldo, bool out_f32) {
    gemm::Desc g;
    g.M = M, g.K = K, g.N = N, g.x = x, g.ldx = ldx, g.w = w, g.out = out, g.ldo = ldo;
    g.out_mode = out_f32 ? gemm::kF32 : gemm::kBf16;
    g.ws = gemm_ws, g.ws_bytes = gemm_ws_n;
    const std::string e = gemm::check(g);
    if (!e.empty()) throw std::runtime_error("Nano: gemm " + std::to_string(K) + "x" + std::to_string(N) + ": " + e);
    gemm::run(*q, g);
  }
  // BF16 KN projection: GEMV for decode rows, the DPAS GEMM for prefill chunks.
  void gemv_kn(const Kn& k, int M, const uint16_t* x, int ldx, void* out, int ldo, bool out_f32 = true) {
    if (M > D::kMaxM) return gemm_bf16(k.w, k.K, k.N, M, x, ldx, out, ldo, out_f32);
    gemv_kn::Desc d;
    d.M = M, d.K = k.K, d.N = k.N, d.x = x, d.ldx = ldx, d.w = k.w, d.out = out, d.out_f32 = out_f32, d.ldo = ldo;
    const auto c = gemv_kn::choose(M, k.K, k.N);
    const std::string e = gemv_kn::check(d, c);
    if (!e.empty()) throw std::runtime_error("Nano: gemv_kn " + std::to_string(k.K) + "x" + std::to_string(k.N) + ": " + e);
    if (gemv_kn::scratch_floats(d, c) > kn_scratch_n || gemv_kn::counter_words(d, c) > kn_ctr_n)
      throw std::runtime_error("Nano: gemv_kn scratch too small");
    gemv_kn::run(*q, d, c, kn_scratch, kn_ctr);
  }
  // MXFP8 projection: GEMV for decode rows; prefill dequantises the matrix to bf16 KN (exact) for
  // the BF16 GEMM, then applies the activation / the add with the GEMV epilogue's rounding points.
  void mx8(const Mx8& m, int M, const uint16_t* x, int ldx, void* y, int ldy, bool y_bf16, float act, const float* add) {
    if (M > D::kMaxM) {
      if ((act > 0.f && !y_bf16) || (add && y_bf16) || static_cast<size_t>(m.N) * m.K > kMx8TmpElems)
        throw std::runtime_error("Nano: unsupported prefill MXFP8 projection");
      mx8_to_kn_bf16(*q, m.w, m.s, m.N, m.K, kn_tmp, m.N);
      if (add) {
        gemm_bf16(kn_tmp, m.K, m.N, M, x, ldx, ftmp, m.N, true);
        if (ldy != m.N) throw std::runtime_error("Nano: prefill add needs ldy == N");
        nano_add_f32(*q, static_cast<size_t>(M) * m.N, ftmp, add, static_cast<float*>(y));
      } else {
        gemm_bf16(kn_tmp, m.K, m.N, M, x, ldx, y, ldy, !y_bf16);
        if (act > 0.f) {
          if (ldy != m.N) throw std::runtime_error("Nano: prefill activation needs ldy == N");
          nano_relu2_bf16(*q, static_cast<size_t>(M) * m.N, static_cast<uint16_t*>(y), act);
        }
      }
      return;
    }
    GemvMx8 d;
    d.M = M, d.K = m.K, d.N = m.N, d.x = x, d.ldx = ldx, d.w = m.w, d.s = m.s, d.y = y, d.ldy = ldy, d.y_bf16 = y_bf16;
    d.act_clamp = act, d.add = add;
    // One row at a time takes the XMX kernel too (its K split depends on N and K only), so a row's
    // sum has the same bits in a plain step and in a speculative verify step: speculation then never
    // changes the greedy output. Costs ~1-2 % of an M = 1 step against the SIMT kernel.
    GemvMx8 d2 = d;
    d2.M = std::max(M, 2);
    auto c = gemv_mx8_choose(d2);
    if (!c.xmx || !gemv_mx8_supported(d, c)) c = gemv_mx8_choose(d);
    if (!gemv_mx8_supported(d, c)) throw std::runtime_error("Nano: gemv_mx8 unsupported shape");
    gemv_mx8(*q, d, c);
  }
  void rms(int M, const float* xf, const float* xf2, float* sum_out, const uint16_t* xb, const uint16_t* w, uint16_t* out,
            int col0 = 0, int ncols = 0, int n = D::kD, int ldo = D::kD) {
    NanoNorm d;
    d.M = M, d.n = n, d.xf = xf, d.xf2 = xf2, d.sum_out = sum_out, d.xb = xb, d.ldx = n, d.w = w, d.out = out;
    d.ldo = ldo, d.col0 = col0, d.ncols = ncols;
    nano_rmsnorm(*q, d);
  }

  // In place: the bf16 KN in_proj region (57 MB) becomes W e4m3 [9216][3072] | S [9216][96] | the
  // bf16 tail [3072][48]. The pack file on disk is unchanged.
  uint8_t* qtmp = nullptr;
  void quantise_in_proj(Gdp& g) {
    constexpr size_t wb = static_cast<size_t>(kGdpProjQ) * D::kD, sb = wb / 32;
    constexpr size_t tail = static_cast<size_t>(D::kD) * (kGdpProj - kGdpProjQ) * 2;
    if (!qtmp) {
      qtmp = static_cast<uint8_t*>(sycl::aligned_alloc_device(256, wb + sb + tail, *q));
      if (!qtmp) throw std::runtime_error(rt::device_alloc_error("Nano", r, wb + sb + tail, false));
    }
    kn_bf16_to_mx8(*q, g.in_proj.w, kGdpProj, D::kD, kGdpProjQ, qtmp, qtmp + wb);
    q->ext_oneapi_memcpy2d(qtmp + wb + sb, (kGdpProj - kGdpProjQ) * 2, g.in_proj.w + kGdpProjQ, kGdpProj * 2,
                           (kGdpProj - kGdpProjQ) * 2, D::kD);
    uint8_t* region = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(g.in_proj.w));
    q->memcpy(region, qtmp, wb + sb + tail);
    q->wait();
    g.in_q = {region, region + wb, kGdpProjQ, D::kD};
    g.in_tail = {reinterpret_cast<const uint16_t*>(region + wb + sb), D::kD, kGdpProj - kGdpProjQ};
    g.in_proj = {};
  }

  // GDP core of this rank's 12 heads: in_proj (bf16) -> conv, delta rule, gated norm -> core [M][768].
  bool verify = false;  // keep the per-row GDP states (speculative verify step)
  void gdp_core(const Gdp& g, int M, const uint16_t* x) {
    if (g.in_q.w) {
      mx8(g.in_q, M, x, D::kD, proj, kGdpProj, true, 0.f, nullptr);
      gemv_kn(g.in_tail, M, x, D::kD, proj + kGdpProjQ, kGdpProj, false);
    } else {
      gemv_kn(g.in_proj, M, x, D::kD, proj, kGdpProj, false);
    }
    GdpArgs a{};
    a.qkv = proj, a.ld_qkv = kGdpProj;
    a.gate = proj + kGdpC, a.ld_gate = kGdpProj;
    a.a = proj + kGdpC + 768, a.ld_a = kGdpProj;
    a.bl = proj + kGdpC + 768 + kGdpHeads, a.ld_bl = kGdpProj;
    a.conv_w = g.conv, a.A_log = g.A_log, a.dt_bias = g.dt_bias, a.o_norm = g.o_norm;
    a.state = g.state, a.conv_state = g.conv_state;
    a.y = core, a.ld_y = kGdpCore;
    if (bs && M <= D::kMaxM) {  // a batch: every row continues a sequence of its own
      for (int m = 0; m < M; ++m) {
        GdpArgs b1 = a;
        const size_t o = static_cast<size_t>(m) * kGdpProj;
        b1.qkv = a.qkv + o, b1.gate = a.gate + o, b1.a = a.a + o, b1.bl = a.bl + o;
        b1.state = g.st[(*bs)[m]], b1.conv_state = g.cv[(*bs)[m]];
        b1.y = core + static_cast<size_t>(m) * kGdpCore;
        gdp_decode(*q, GdpShape{1, kGdpHeads}, b1);
      }
      return;
    }
    if (M > D::kMaxM) {
      a.workspace = gdp_ws;
      gdp_prefill(*q, GdpShape{M, kGdpHeads}, a);
    } else {
      if (verify && M > 1) a.state_all = g.state_all, a.conv_state_all = g.conv_all;
      gdp_decode(*q, GdpShape{M, kGdpHeads}, a);
    }
  }
  // Sparse MQA core of this rank's 8 query heads over the layer's cache -> core [M][2048].
  void mqa_core(const Mqa& a, int M, const uint16_t* x, int pos0, const int32_t* pos_d) {
    mx8(a.qkv, M, x, D::kD, qkvb, kMqaQkv, true, 0.f, nullptr);
    NanoNorm ln;
    ln.M = M, ln.n = D::kD, ln.xb = x, ln.ldx = D::kD, ln.w = a.iq_w, ln.bias = a.iq_b, ln.out = lnb, ln.ldo = D::kD;
    ln.eps = 1e-6f;
    nano_rmsnorm(*q, ln);
    mx8(a.idx_wq, M, lnb, D::kD, qi, 512, true, 0.f, nullptr);
    gemv_kn(a.idx_kw, M, x, D::kD, kiw, kIdxKw, false);
    NanoMqaInputs in;
    in.q = qkvb, in.ldq = kMqaQkv;
    in.k = qkvb + 2048, in.ldk = kMqaQkv;
    in.v = qkvb + 2304, in.ldv = kMqaQkv;
    in.qi = qi, in.ldqi = 512;
    in.ki = kiw, in.ldki = kIdxKw;
    in.wi = kiw + 128, in.ldwi = kIdxKw;
    in.k_norm_w = a.ik_w, in.k_norm_b = a.ik_b, in.eps = 1e-6f;
    if (bs && M <= D::kMaxM) {  // a batch: row m attends over its own slot's cache at its position
      for (int m = 0; m < M; ++m) {
        NanoMqaDecode d;
        d.T = 1, d.pos = pos_d + m, d.in = in, d.cache = a.caches[(*bs)[m]], d.scratch = mqa_dec_ws;
        d.in.q = qkvb + static_cast<size_t>(m) * kMqaQkv, d.in.k = d.in.q + 2048, d.in.v = d.in.q + 2304;
        d.in.qi = qi + static_cast<size_t>(m) * 512;
        d.in.ki = kiw + static_cast<size_t>(m) * kIdxKw, d.in.wi = d.in.ki + 128;
        d.out = core + static_cast<size_t>(m) * kMqaCore, d.ldo = kMqaCore;
        if (const char* e = nano_mqa_decode_check(d); e && *e) throw std::runtime_error(std::string("Nano: nano_mqa_decode: ") + e);
        nano_mqa_decode(*q, d);
      }
      return;
    }
    if (M <= D::kMaxM) {
      NanoMqaDecode d;
      d.T = M, d.pos = pos_d, d.in = in, d.cache = a.cache, d.scratch = mqa_dec_ws, d.out = core, d.ldo = kMqaCore;
      if (const char* e = nano_mqa_decode_check(d); e && *e) throw std::runtime_error(std::string("Nano: nano_mqa_decode: ") + e);
      nano_mqa_decode(*q, d);
    } else {
      NanoMqaPrefill d;
      d.T = M, d.pos0 = pos0, d.in = in, d.cache = a.cache, d.scratch = mqa_pf_ws, d.max_rows = rows;
      d.rows_per_pass = kPfRowsPerPass, d.out = core, d.ldo = kMqaCore;
      if (const char* e = nano_mqa_prefill_check(d); e && *e) throw std::runtime_error(std::string("Nano: nano_mqa_prefill: ") + e);
      nano_mqa_prefill(*q, d);
    }
  }
  NanoMqaCache new_cache(int cap, NanoKvFormat f) {
    NanoMqaCache c;
    c.capacity = cap, c.kv_format = f;
    const size_t row = f == NanoKvFormat::Fp8 ? kNanoKvRowFp8 : kNanoKvRowBf16;
    c.kv = static_cast<uint8_t*>(adev(static_cast<size_t>(cap) * row));
    c.ik = static_cast<uint8_t*>(adev(static_cast<size_t>(cap) * kNanoIdxDim));
    c.iks = static_cast<float*>(adev(static_cast<size_t>(cap) * 4));
    return c;
  }
  void* adev(size_t bytes) {  // 64-byte aligned device memory
    void* p = sycl::aligned_alloc_device(64, std::max<size_t>(bytes, 64), *q);
    if (!p) throw std::runtime_error(rt::device_alloc_error("Nano", r, bytes));
    owned.push_back(p);
    return p;
  }
  // Router + latent from x_sc, top-10, this rank's half of the routed experts -> lat_part [M][768].
  void routed(const Moe& m, int M, const uint16_t* xs, float* lat_part, Probes& pr) {
    gemv_kn(m.router, M, xs, D::kD, rout, kRouterN);
    NanoRoute ro;
    ro.M = M, ro.y = rout, ro.ldy = kRouterN, ro.bias = m.bias;
    ro.topk_w = topk_w, ro.topk_ids = topk_ids, ro.lat = lat;
    nano_route(*q, ro);
    pr(r, "router.topk_ids", D::kTopk, 'i', topk_ids);
    pr(r, "router.topk_weights", D::kTopk, 'f', topk_w);
    pr(r, "moe.latent_in", D::kLatent, 'b', lat);
    if (M > D::kMaxM) {  // prefill: rows grouped by expert, DPAS
      MoeMxfp4Shape ms{M, D::kLatent, 2048, D::kExperts, D::kTopk};
      MoeMxfp4Args ma{lat_part, lat, m.w1, m.s1, m.w2, m.s2, topk_w, topk_ids, static_cast<float*>(moe_pf_ws)};
      moe_mxfp4_prefill(*q, ms, ma);
      return;
    }
    for (int m0 = 0; m0 < M; m0 += D::kMaxM) {
      const int n = std::min(D::kMaxM, M - m0);
      MoeMxfp4Shape ms{n, D::kLatent, 2048, D::kExperts, D::kTopk};
      MoeMxfp4Args ma{lat_part + static_cast<size_t>(m0) * D::kLatent, lat + static_cast<size_t>(m0) * D::kLatent,
                      m.w1, m.s1, m.w2, m.s2, topk_w + m0 * D::kTopk, topk_ids + m0 * D::kTopk, moe_ws};
      moe_mxfp4_decode(*q, ms, ma);
    }
  }
  // From the all-reduced latent sum: RMSNorm -> this rank's K half of up_proj, plus the shared
  // expert of xf -> part2 (this rank's partial of the FFN output).
  void moe_out(const Moe& m, int M, const float* lat_sum, const uint16_t* xf) {
    rms(M, lat_sum, nullptr, nullptr, nullptr, m.lat_norm, latn, r * kLatHalf, kLatHalf, D::kLatent, kLatHalf);
    gemv_kn(m.up_proj, M, latn, kLatHalf, part2, D::kD);
    mx8(m.sh1, M, xf, D::kD, hid, m.sh1.N, true, 16.0f, nullptr);
    mx8(m.sh2, M, hid, m.sh1.N, part2, D::kD, false, 0.f, part2);
  }
};

Nano::Nano(rt::Cluster& cl, const std::string& pack_dir, const NanoOptions& opt) : cl_(cl), opt_(opt) {
  if (cl_.world() != 2) throw std::runtime_error("Nano: needs two ranks");
  const auto t0 = std::chrono::steady_clock::now();
  const std::string prefix = pack_dir + "/nano-95b-a7b.";
  if (opt_.capacity < 64 || opt_.capacity % 64 || opt_.capacity > kNanoMaxCapacity)
    throw std::runtime_error("Nano: capacity " + std::to_string(opt_.capacity) + " must be a multiple of 64 in 64.." +
                             std::to_string(kNanoMaxCapacity));
  if (opt_.slots < 1 || opt_.slots > D::kMaxM) throw std::runtime_error("Nano: slots must be 1..8");
  seqs_.resize(opt_.slots);
  s_ = &seqs_[0];
  if (opt_.prefill_chunk < 16 || opt_.prefill_chunk > 4096 || opt_.prefill_chunk % 8)
    throw std::runtime_error("Nano: prefill_chunk must be 16..4096, a multiple of 8");
  if (io::require_pack_set(pack_dir, "nano-95b-a7b") != 2) throw std::runtime_error("Nano: the packs must be for two cards");
  host_ = std::make_unique<rt::Weights>(cl_, prefix + "host.b70pack", -1);
  ar_ = std::make_unique<rt::AllReduce>(cl_, D::kMaxM * kPartW, kMtpSite + 4);
  par_ = std::make_unique<rt::AllReduce>(cl_, opt_.prefill_chunk * kPartW, kPfSites);
  const char* e_copy = std::getenv("CROCINFER_PF_COPY");
  const bool pf_copy = !e_copy || std::string(e_copy) != "0";
  if (const char* e = std::getenv("CROCINFER_PF_PAIR")) pf_pair_ = std::string(e) != "0";
  if (const char* e = std::getenv("CROCINFER_PF_MIN_SPLIT")) pf_min_split_ = std::max(D::kMaxM + 1, std::atoi(e));
  if (const char* e = std::getenv("CROCINFER_PF_MBS")) pf_mbs_ = std::clamp(std::atoi(e), 1, kMaxMb);
  if (!pf_pair_ || !pf_copy || opt_.prefill_chunk <= D::kMaxM) pf_mbs_ = 1;
  if (pf_copy && opt_.prefill_chunk > D::kMaxM)
    pcx_ = std::make_unique<rt::CopyExchange>(cl_, static_cast<size_t>(opt_.prefill_chunk) * kPartW * 4, 2 * kMaxMb);
  for (int r = 0; r < 2; ++r) rec_[r] = sycl::malloc_host<uint32_t>(D::kMaxM * kLmRecordWords, cl_.ctx);
  tok_host_ = sycl::malloc_host<int32_t>(D::kMaxM, cl_.ctx);
  in_host_ = static_cast<int32_t*>(sycl::malloc_host(kInWords * 4 + D::kMaxM * D::kD * 2, cl_.ctx));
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
      if (blocks_[b].gdp) {
        k.gdp = R->load_gdp(p);
        if (opt_.fp8_in_proj) R->quantise_in_proj(k.gdp);
        for (int s = 0; s < opt_.slots; ++s) {
          k.gdp.st.push_back(R->dev<float>(kGdpState));
          k.gdp.cv.push_back(R->dev<uint16_t>(3 * kGdpC));
          k.gdp.snap_st.push_back(R->dev<float>(kGdpState));
          k.gdp.snap_cv.push_back(R->dev<uint16_t>(3 * kGdpC));
        }
        k.gdp.state_all = R->dev<float>((D::kMaxM - 1) * kGdpState);
        k.gdp.conv_all = R->dev<uint16_t>((D::kMaxM - 1) * 3 * kGdpC);
      }
      else {
        k.mqa = R->load_mqa(p);
        for (int s = 0; s < opt_.slots; ++s) k.mqa.caches.push_back(R->new_cache(opt_.capacity, NanoKvFormat::Fp8));
      }
      if (blocks_[b].ffn == '.') continue;
      k.ffn_read = R->bf(p + "ffn_read"), k.ffn_write = R->bf(p + "ffn_write");
      k.ffn_retain = R->bf(p + "ffn_retain"), k.ffn_norm = R->bf(p + "ffn_norm");
      if (blocks_[b].ffn == 'E') {
        k.sc_read = R->bf(p + "sc_read");
        k.moe = R->load_moe(p);
      } else {
        k.ff1 = R->mx8w(p + "ff_w1"), k.ff2 = R->mx8w(p + "ff_w2");
      }
    }
    R->readout = R->bf("readout"), R->norm = R->bf("norm");
    R->lm_head = W.get("output", Layout::RowMajor, DType::BF16).as<uint16_t>();
    if (opt_.fp8_draft_head) {
      const size_t n = static_cast<size_t>(D::kVocabRank) * D::kD;
      uint8_t* w8 = static_cast<uint8_t*>(R->adev(n + n / 32));
      nano_nk_bf16_to_mx8(*R->q, R->lm_head, D::kVocabRank, D::kD, w8, w8 + n);
      R->lm_head_q = {w8, w8 + n, D::kVocabRank, D::kD};
    }
    auto& mt = R->mtp;
    mt.norm_e = R->bf("mtp.norm_e"), mt.norm_h = R->bf("mtp.norm_h"), mt.attn_norm = R->bf("mtp.attn_norm");
    mt.ffn_norm = R->bf("mtp.ffn_norm"), mt.out_norm = R->bf("mtp.out_norm");
    mt.linear = R->mx8w("mtp.linear");
    if (mt.linear.K != D::kD || mt.linear.N != D::kD) throw std::runtime_error("Nano: mtp.linear shape");
    mt.mqa = R->load_mqa("mtp.");
    for (int s = 0; s < opt_.slots; ++s)  // mtp.dsa.fp8_kv_cache is false
      mt.mqa.caches.push_back(R->new_cache(opt_.capacity, NanoKvFormat::Bf16));
    for (int s = 0; s < opt_.slots; ++s) R->snap_fins.push_back(R->dev<uint16_t>(D::kD));
    R->bind(0);
    mt.moe = R->load_moe("mtp.");

    const int M = std::max(D::kMaxM, opt_.prefill_chunk);
    R->rows = M;
    R->S = R->dev<float>(static_cast<size_t>(M) * 3 * D::kD);
    R->emb = R->dev<uint16_t>(M * D::kD);
    R->x_mix = R->dev<uint16_t>(M * D::kD);
    R->x_sc = R->dev<uint16_t>(M * D::kD);
    R->x_ffn = R->dev<uint16_t>(M * D::kD);
    R->core = R->dev<uint16_t>(M * kMqaCore);
    R->proj = R->dev<uint16_t>(M * kGdpProj);
    R->qkvb = R->dev<uint16_t>(M * kMqaQkv);
    R->lnb = R->dev<uint16_t>(M * D::kD);
    R->qi = R->dev<uint16_t>(M * 512);
    R->kiw = R->dev<uint16_t>(M * kIdxKw);
    R->in_dev = R->dev<int32_t>(kInWords);
    R->tok_dev = R->in_dev;
    R->pos_dev = R->in_dev + D::kMaxM;
    R->mtp_pos_dev = R->pos_dev;  // one call uses one of them
    R->ctl = reinterpret_cast<const uint32_t*>(R->in_dev + 2 * D::kMaxM);
    R->rows_dev = reinterpret_cast<const LmRowParams*>(R->in_dev + kRowWords);
    R->capacity = opt_.capacity;
    {
      const size_t dn = nano_mqa_decode_scratch_bytes(opt_.capacity);
      const size_t pn = nano_mqa_prefill_scratch_bytes(opt_.capacity, M, kPfRowsPerPass);
      R->mqa_dec_ws = R->adev(dn);
      R->mqa_pf_ws = R->adev(pn);
      R->mqa_pf_bytes = pn;
      const MoeMxfp4Shape ms{M, D::kLatent, 2048, D::kExperts, D::kTopk};
      if (!moe_mxfp4_prefill_supported(ms)) throw std::runtime_error("Nano: moe_mxfp4_prefill shape");
      R->moe_pf_bytes = moe_mxfp4_prefill_workspace_bytes(ms);
      R->moe_pf_ws = R->adev(R->moe_pf_bytes);
      R->q->memset(R->mqa_dec_ws, 0, dn);  // zeroed once: its histograms and counters self-clean
      R->q->memset(R->mqa_pf_ws, 0, pn);
    }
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
    R->fin0 = R->fin = R->dev<uint16_t>(static_cast<size_t>(pf_mbs_) * M * D::kD);
    R->mb[0] = {R->S, R->part, R->part2, R->emb, R->x_mix, R->x_sc};
    for (int m = 1; m < pf_mbs_; ++m) {
      auto& b1 = R->mb[m];
      b1.S = R->dev<float>(static_cast<size_t>(M) * 3 * D::kD);
      b1.part = R->dev<float>(M * kPartW);
      b1.part2 = R->dev<float>(M * D::kD);
      b1.emb = R->dev<uint16_t>(M * D::kD);
      b1.x_mix = R->dev<uint16_t>(M * D::kD);
      b1.x_sc = R->dev<uint16_t>(M * D::kD);
    }
    R->logits = R->dev<float>(static_cast<size_t>(D::kMaxM) * D::kVocabRank);
    R->cand_ws = R->dev<uint8_t>(lm_candidates_workspace_bytes(D::kMaxM, D::kVocabRank));
    R->sampled = R->dev<int32_t>(D::kMaxM);
    R->sflags = R->dev<uint32_t>(D::kMaxM);
    R->kn_tmp = R->dev<uint16_t>(kMx8TmpElems);
    R->ftmp = R->dev<float>(static_cast<size_t>(M) * D::kD);
    R->gemm_ws_n = gemm::workspace_bytes(M, 6144);
    R->gemm_ws = R->dev<uint8_t>(R->gemm_ws_n);
    R->gdp_ws = R->dev<uint8_t>(std::max<size_t>(gdp_prefill_workspace_bytes(GdpShape{M, kGdpHeads}), 64));
    R->hin = R->dev<uint16_t>(M * D::kD);
    R->m_in = R->dev<uint16_t>(M * D::kD);
    R->z = R->dev<float>(M * D::kD);
    R->rr = R->dev<float>(M * D::kD);
    R->m_out = R->dev<uint16_t>(M * D::kD);
    MoeMxfp4Shape ms{D::kMaxM, D::kLatent, 2048, D::kExperts, D::kTopk};
    R->moe_ws = static_cast<float*>(static_cast<void*>(R->dev<uint8_t>(moe_mxfp4_workspace_bytes(ms))));
    // gemv_kn scratch: the largest over the shapes used and every M
    const std::pair<int, int> shapes[] = {{D::kD, kRouterN}, {kLatHalf, D::kD}, {kGdpCore, D::kD}, {D::kD, kGdpProj},
                                          {D::kD, kIdxKw}, {D::kD, kGdpProj - kGdpProjQ}};
    for (int m = 1; m <= D::kMaxM; ++m)
      for (auto [K, N] : shapes) {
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
    if (R->qtmp) sycl::free(R->qtmp, cl_.ctx), R->qtmp = nullptr;
    ranks_.push_back(std::move(R));
  }
  for (int s = opt_.slots - 1; s >= 0; --s) select(s), reset();
  cl_.check_resident("NemoChonk Nano");
  load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Nano::~Nano() {
  for (auto& R : ranks_) {
    R->q->wait();
    for (void* p : R->owned) sycl::free(p, cl_.ctx);
  }
  for (auto* p : rec_) sycl::free(p, cl_.ctx);
  sycl::free(tok_host_, cl_.ctx);
  sycl::free(in_host_, cl_.ctx);
}

void Nano::reset() {
  // recurrent state only: the KV and indexer caches are positional (rows >= the position are
  // rewritten before they are read)
  for (auto& R : ranks_) {
    for (int b = 0; b < D::kBlocks; ++b)
      if (blocks_[b].gdp) {
        R->q->memset(R->blk[b].gdp.state, 0, kGdpState * 4);
        R->q->memset(R->blk[b].gdp.conv_state, 0, 3 * kGdpC * 2);
      }
    R->q->wait();
  }
  s_->pos = 0;
  s_->snap_pos = -1;
  s_->mtp_next = -1;
  s_->snap_fin = false;
  s_->last_rows = 1;
  s_->steps = 0;  // a request's seed then gives the same tokens every time
  if (fin_slot_ == cur_) fin_slot_ = -1;
}

void Nano::select(int slot) {
  if (slot < 0 || slot >= static_cast<int>(seqs_.size())) throw std::runtime_error("Nano: no slot " + std::to_string(slot));
  cur_ = slot;
  s_ = &seqs_[slot];
  for (auto& R : ranks_) R->bind(slot);
}

void Nano::mtp_fix(int32_t tok) {
  // the row pairs the slot's last final hidden with tok: not there after another slot ran
  if (!s_->mtp || s_->pos < 1 || s_->mtp_next == tok || fin_slot_ != cur_) return;
  mtp_step(&tok, 1, s_->pos - 1, MtpIn::Target, s_->last_rows - 1, nullptr);
  s_->mtp_next = tok;
}

void Nano::save_prefix() {
  for (auto& R : ranks_) {
    for (int b = 0; b < D::kBlocks; ++b)
      if (blocks_[b].gdp) {
        const auto& g = R->blk[b].gdp;
        R->q->memcpy(g.snap_state, g.state, kGdpState * 4);
        R->q->memcpy(g.snap_conv, g.conv_state, 3 * kGdpC * 2);
      }
  }
  s_->snap_fin = s_->pos > 0 && fin_slot_ == cur_;
  if (s_->snap_fin)
    for (auto& R : ranks_) R->q->memcpy(R->snap_fin, R->fin + static_cast<size_t>(s_->last_rows - 1) * D::kD, D::kD * 2);
  for (auto& R : ranks_) R->q->wait();
  s_->snap_pos = s_->pos;
  s_->snap_mtp_next = s_->mtp_next;
}

bool Nano::restore_prefix() {
  if (s_->snap_pos < 0) return false;
  for (auto& R : ranks_) {
    for (int b = 0; b < D::kBlocks; ++b)
      if (blocks_[b].gdp) {
        const auto& g = R->blk[b].gdp;
        R->q->memcpy(g.state, g.snap_state, kGdpState * 4);
        R->q->memcpy(g.conv_state, g.snap_conv, 3 * kGdpC * 2);
      }
  }
  if (s_->snap_pos > 0 && s_->snap_fin) {
    for (auto& R : ranks_) R->q->memcpy(R->fin, R->snap_fin, D::kD * 2);
    fin_slot_ = cur_;
  } else if (fin_slot_ == cur_) {
    fin_slot_ = -1;
  }
  for (auto& R : ranks_) R->q->wait();
  s_->pos = s_->snap_pos;
  s_->last_rows = 1;
  s_->mtp_next = s_->snap_mtp_next;
  return true;
}

void Nano::upload_positions(int pos0, int M, bool mtp) {
  int32_t p[D::kMaxM];
  for (int m = 0; m < M; ++m) p[m] = pos0 + m;
  for (auto& R : ranks_) R->q->memcpy(mtp ? R->mtp_pos_dev : R->pos_dev, p, M * 4);
  for (auto& R : ranks_) R->q->wait();  // p is on the stack
}

std::vector<Nano::Scratch> Nano::rank0_scratch() const {
  const Rank& R = *ranks_[0];
  return {{R.mqa_pf_ws, R.mqa_pf_bytes, true}, {R.moe_pf_ws, R.moe_pf_bytes, false}};
}

sycl::queue& Nano::rank0_queue() const { return *ranks_[0]->q; }

// Embedding rows from the host file mapping, or from an embedding span at the token's position.
void Nano::embed_rows(const int32_t* tokens, int M, int tok_pos0, uint16_t* out,
                      const std::vector<EmbedSpan>* spans) const {
  if (!spans) spans = &s_->spans;
  const uint16_t* table = host_->get("tok_embeddings").as<uint16_t>();
  for (int m = 0; m < M; ++m) {
    if (tokens[m] < 0 || tokens[m] >= D::kVocab) throw std::runtime_error("Nano: token out of range");
    const uint16_t* src = table + static_cast<size_t>(tokens[m]) * D::kD;
    const int p = tok_pos0 + m;
    for (const EmbedSpan& sp : *spans)
      if (p >= sp.pos && p < sp.pos + sp.count) src = sp.rows + static_cast<size_t>(p - sp.pos) * D::kD;
    std::memcpy(out + static_cast<size_t>(m) * D::kD, src, D::kD * 2);
  }
}

void Nano::upload_embeddings(const int32_t* tokens, int M, int tok_pos0) {
  std::vector<uint16_t> rows(static_cast<size_t>(M) * D::kD);
  embed_rows(tokens, M, tok_pos0, rows.data());
  for (auto& R : ranks_) R->q->memcpy(R->emb, rows.data(), rows.size() * 2);
  for (auto& R : ranks_) R->q->wait();  // `rows` is pageable host memory
}

void Nano::upload_inputs(const int32_t* tokens, int M, int pos0, const LmSampleParams* sp, int tok_pos0) {
  for (auto& R : ranks_) R->q->wait();  // in_host_ may still feed an earlier copy
  std::memset(in_host_, 0, kInWords * 4);
  uint16_t* rows = reinterpret_cast<uint16_t*>(in_host_ + kInWords);
  embed_rows(tokens, M, tok_pos0 < 0 ? pos0 : tok_pos0, rows);
  for (int m = 0; m < M; ++m) {
    in_host_[m] = tokens[m];
    in_host_[D::kMaxM + m] = pos0 + m;
  }
  const uint64_t seed = sp ? sp->seed : 0;
  in_host_[2 * D::kMaxM] = static_cast<int32_t>(static_cast<uint32_t>(s_->steps++));
  in_host_[2 * D::kMaxM + 1] = static_cast<int32_t>(static_cast<uint32_t>(seed));
  in_host_[2 * D::kMaxM + 2] = static_cast<int32_t>(static_cast<uint32_t>(seed >> 32));
  for (auto& R : ranks_) {
    R->q->memcpy(R->in_dev, in_host_, kInWords * 4);
    R->q->memcpy(R->emb, rows, static_cast<size_t>(M) * D::kD * 2);
  }
}

struct Nano::Graph {
  std::vector<float> key;
  std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>>
      exec;
};

void Nano::run_graph(bool eager, const std::vector<float>& key, const std::function<void()>& body) {
  namespace syclex = sycl::ext::oneapi::experimental;
  if (eager || !use_graphs_) {
    body();
    return;
  }
  Graph* g = nullptr;
  for (size_t i = 0; i < graphs_.size(); ++i)
    if (graphs_[i]->key == key) {
      g = graphs_[i].get();
      break;
    }
  if (!g) {
    if (graphs_.size() >= 256) graphs_.erase(graphs_.begin());  // bounded: every sampling setting records its own
    auto ng = std::make_unique<Graph>();
    ng->key = key;
    for (auto& R : ranks_) R->q->wait();
    std::vector<syclex::command_graph<syclex::graph_state::modifiable>> mg;
    for (auto& R : ranks_) mg.emplace_back(R->q->get_context(), R->q->get_device());
    for (size_t r = 0; r < ranks_.size(); ++r) mg[r].begin_recording(*ranks_[r]->q);
    body();
    for (size_t r = 0; r < ranks_.size(); ++r) mg[r].end_recording(*ranks_[r]->q);
    for (auto& m : mg) ng->exec.push_back(m.finalize());
    graphs_.push_back(std::move(ng));
    g = graphs_.back().get();
  }
  for (size_t r = 0; r < ranks_.size(); ++r) ranks_[r]->q->ext_oneapi_graph(g->exec[r]);
}

void Nano::allreduce(int r, int site, int M, const float* in, float* out, int n) {
  if (M <= D::kMaxM) {
    ar_->run(r, site, in, out, nullptr, n);
    return;
  }
  par_->run(r, pf_calls_[r]++ % kPfSites, in, out, nullptr, n);
  par_->end_step(r);
}

void Nano::prefill(const int32_t* tokens, int n, int32_t next) {
  if (n < 1) return;
  if (s_->pos + n > opt_.capacity) throw std::runtime_error("Nano: sequence exceeds capacity");
  if (s_->mtp && next < 0) throw std::runtime_error("Nano: prefill with the MTP layer needs the next token");
  mtp_fix(tokens[0]);
  fin_slot_ = cur_;  // from here on `fin` holds this slot's rows
  const int C = opt_.prefill_chunk;
  // Paired: passes of up to 2C rows as two micro-batches, so that one computes while the other's
  // partial crosses the link on the copy engines. Probes and core hooks take the kernel path, one
  // chunk at a time.
  const bool copy = pcx_ && !probe_ && !core_;
  const bool pair = copy && pf_mbs_ > 1;
  const char* e_short = std::getenv("CROCINFER_PF_SPLIT_SHORT");
  const bool split_short = !e_short || std::string(e_short) != "0";
  for (int i = 0; i < n;) {
    const int r = std::min(pair ? pf_mbs_ * C : C, n - i);
    const int32_t nx = i + r < n ? tokens[i + r] : next;
    if (r <= D::kMaxM) {  // decode-sized tail: the step kernels
      use_mb(0, 0);
      upload_embeddings(tokens + i, r, s_->pos);
      upload_positions(s_->pos, r, false);  // decode kernels read device positions
      for (int b = 0; b < D::kBlocks; ++b) run_block(b, r);
      ar_->end_step(0);  // the decode all-reduce sites: close the step (no head)
      ar_->end_step(1);
      if (s_->mtp) {
        std::vector<int32_t> t(tokens + i + 1, tokens + i + r);
        t.push_back(nx);
        mtp_step(t.data(), r, s_->pos, MtpIn::Target, 0, nullptr);
      }
      for (auto& R : ranks_) R->q->wait();
      ar_->check();
      s_->pos += r;
      s_->last_rows = r;
    } else {
      // A pass of more than C rows splits on the unpaired chunk grid (C rows at a time, then the
      // rest): long prompts give the same bits paired or not (unless a rest of at most 8 rows has to
      // join its neighbour). A shorter pass splits in halves once each has pf_min_split_ rows
      // (CROCINFER_PF_SPLIT_SHORT=0: never). One micro-batch alone gains nothing from the copy
      // engines and takes the kernel all-reduce.
      std::vector<int> mbs;
      if (pair && r > C) {
        int left = r;
        while (left > C) mbs.push_back(C), left -= C;
        if (left > D::kMaxM) {
          mbs.push_back(left);
        } else {  // too few rows for a micro-batch of their own: halve them with the last C
          mbs.back() = (C + left + 1) / 2;
          mbs.push_back(C + left - mbs.back());
        }
      } else if (pair && split_short && r >= 2 * pf_min_split_) {
        mbs = {(r + 1) / 2, r / 2};
      } else {
        mbs = {r};
      }
      prefill_pass(tokens + i, mbs, nx, copy && mbs.size() > 1);
    }
    i += r;
  }
  s_->mtp_next = s_->mtp ? next : -1;
}

// Per block the micro-batches take turns: A's phase A, B's phase A (while A's partial crosses), A's
// phase B (while B's crosses), B's phase B, then the next block's A starts with A's phase C. Every
// state and cache (GDP, conv, MQA KV and indexer) is written by A before B reads it, in queue order.
void Nano::prefill_pass(const int32_t* tokens, const std::vector<int>& ns, int32_t next, bool copy) {
  const int nmb = static_cast<int>(ns.size());
  std::vector<int> r0(nmb, 0);
  for (int m = 1; m < nmb; ++m) r0[m] = r0[m - 1] + ns[m - 1];
  const int rows = r0[nmb - 1] + ns[nmb - 1];
  for (int m = 0; m < nmb; ++m) {
    use_mb(m, r0[m]);
    upload_embeddings(tokens + r0[m], ns[m], s_->pos + r0[m]);
  }
  for (int b = 0; b < D::kBlocks; ++b) {
    for (int m = 0; m < nmb; ++m) {
      use_mb(m, r0[m]);
      if (b > 0) phase_c(b - 1, ns[m], copy, m);
      phase_a(b, ns[m], s_->pos + r0[m], copy, m);
    }
    for (int m = 0; m < nmb; ++m) {
      use_mb(m, r0[m]);
      phase_b(b, ns[m], copy, m);
    }
  }
  for (int m = 0; m < nmb; ++m) {
    use_mb(m, r0[m]);
    phase_c(D::kBlocks - 1, ns[m], copy, m);
  }
  use_mb(0, 0);
  if (s_->mtp)  // MTP rows: (token i + 1, the final hidden of row i), fin rows of the whole pass
    for (int m = 0; m < nmb; ++m) {
      std::vector<int32_t> t(tokens + r0[m] + 1, tokens + r0[m] + ns[m]);
      t.push_back(r0[m] + ns[m] < rows ? tokens[r0[m] + ns[m]] : next);
      mtp_step(t.data(), ns[m], s_->pos + r0[m], MtpIn::Target, r0[m], nullptr);
    }
  for (auto& R : ranks_) R->q->wait();
  if (pcx_) pcx_->wait();
  par_->check();
  ar_->check();
  s_->pos += rows;
  s_->last_rows = rows;
}

void Nano::spec_start(int32_t first, const SpecConfig& cfg, const LmSampleParams* sp) {
  if (!s_->mtp) throw std::runtime_error("Nano: spec_start needs set_mtp(true) before the prompt");
  if (s_->pos < 1) throw std::runtime_error("Nano: spec_start needs a prompt");
  if (fin_slot_ != cur_) throw std::runtime_error("Nano: spec_start needs a step() of this slot first");
  spec_cfg_ = cfg;
  spec_cfg_.drafts = std::clamp(cfg.drafts, 0, 3);
  spec_sample_ = sp && !sp->greedy();
  if (sp) spec_sp_ = *sp;
  spec_stats_ = {};
  pend_ = first;
  // MTP row pos - 1: (first, the last step's final hidden) -> the first draft
  mtp_step(&first, 1, s_->pos - 1, MtpIn::Target, s_->last_rows - 1, &d1_);
  s_->mtp_next = first;
  m_row_ = 0;
}

void Nano::spec_cycle(std::vector<int32_t>& out) {
  const int P = s_->pos;
  const int k = std::min(spec_cfg_.drafts, opt_.capacity - P - 1);
  int32_t toks[D::kMaxM];
  toks[0] = pend_;
  if (k >= 1) toks[1] = d1_;
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  for (int i = 2; i <= k; ++i)  // MTP depth i at position P + i - 2, from the previous depth's hidden
    mtp_step(&toks[i - 1], 1, P + i - 2, MtpIn::Draft, i == 2 ? m_row_ : 0, &toks[i]);
  const auto t1 = clk::now();
  const int M = k + 1;
  int32_t o[D::kMaxM];
  verify_rows_ = k;
  for (auto& R : ranks_) R->verify = true;
  step(toks, M, o, nullptr, spec_sample_ ? &spec_sp_ : nullptr);
  for (auto& R : ranks_) R->verify = false;
  verify_rows_ = 0;
  const auto t2 = clk::now();
  int j = 0;
  while (j < k && o[j] == toks[j + 1]) ++j;
  if (j < k) {  // roll the GDP states back to after row j
    for (auto& R : ranks_)
      for (int b = 0; b < D::kBlocks; ++b)
        if (blocks_[b].gdp) {
          const auto& g = R->blk[b].gdp;
          R->q->memcpy(g.state, g.state_all + static_cast<size_t>(j) * kGdpState, kGdpState * 4);
          R->q->memcpy(g.conv_state, g.conv_all + static_cast<size_t>(j) * 3 * kGdpC, 3 * kGdpC * 2);
        }
  }
  s_->pos = P + j + 1;
  for (int i = 0; i <= j; ++i) out.push_back(o[i]);
  // MTP rows P .. P + j, teacher-forced: (o_i, the target's hidden of row i); the last row's draft
  // starts the next cycle
  int32_t dr[D::kMaxM];
  mtp_step(o, j + 1, P, MtpIn::Target, 0, dr);
  const auto t3 = clk::now();
  spec_stats_.t_draft += std::chrono::duration<double>(t1 - t0).count();
  spec_stats_.t_verify += std::chrono::duration<double>(t2 - t1).count();
  spec_stats_.t_refill += std::chrono::duration<double>(t3 - t2).count();
  d1_ = dr[j];
  m_row_ = j;
  pend_ = o[j];
  s_->mtp_next = o[j];
  spec_stats_.cycles++;
  spec_stats_.drafted += k;
  spec_stats_.accepted += j;
  for (int i = 0; i < k && i <= j; ++i) {
    spec_stats_.depth_tried[i]++;
    if (i < j) spec_stats_.depth_ok[i]++;
  }
}

void Nano::run_block(int b, int M) {
  phase_a(b, M, s_->pos, false, 0);
  phase_b(b, M, false, 0);
  phase_c(b, M, false, 0);
}

void Nano::use_mb(int mb, int row0) {
  for (auto& R : ranks_) R->use(mb, row0);
}

// ---- phase A: reads, routed experts, mixer, all-reduce [mixer | latent] ----
void Nano::phase_a(int b, int M, int pos0, bool copy, int mb) {
  const Block& bk = blocks_[b];
  Probes pr{&probe_, ranks_[0]->q, b, M, {}};
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const auto& k = R->blk[b];
    const int r = R->r;
    NanoResidual rd;
    rd.M = M, rd.S = R->S;
    if (b == 0) rd.emb = R->emb;
    rd.read[0] = {k.attn_read, k.attn_norm, R->x_mix, D::kD};
    rd.nreads = 1;
    if (bk.ffn == 'E') rd.read[1] = {k.sc_read, k.moe.sc_norm, R->x_sc, D::kD}, rd.nreads = 2;
    // b > 0: the previous block's FFN write did these reads (fused), except after a block without
    // FFN, whose mixer write does not do the next block's reads.
    if (b == 0 || blocks_[b - 1].ffn == '.') nano_residual(q, rd);
    pr(r, "mixer_in", D::kD, 'b', R->x_mix);
    if (bk.ffn == 'E') pr(r, "shortcut_in", D::kD, 'b', R->x_sc);
    float* lat_part = R->part + M * D::kD;
    if (bk.ffn == 'E') R->routed(k.moe, M, R->x_sc, lat_part, pr);
    else q.memset(lat_part, 0, static_cast<size_t>(M) * D::kLatent * 4);
    if (!core_ || !core_(b, r, M, R->x_mix, R->core, q)) {
      if (bk.gdp) R->gdp_core(k.gdp, M, R->x_mix);
      else R->mqa_core(k.mqa, M, R->x_mix, pos0, R->pos_dev);
    }
    if (bk.gdp) R->gemv_kn(k.gdp.wo, M, R->core, kGdpCore, R->part, D::kD);
    else R->mx8(k.mqa.wo, M, R->core, kMqaCore, R->part, D::kD, false, 0.f, nullptr);
    if (copy) pcx_->send(r, 2 * mb, R->part, static_cast<size_t>(M) * kPartW * 4, q.ext_oneapi_submit_barrier());
    else allreduce(r, 2 * b, M, R->part, R->red, M * kPartW);
  }
  pr.flush();
  if (copy)
    for (auto& R : ranks_) pcx_->post(R->r, 2 * mb, static_cast<size_t>(M) * kPartW * 4);
}

// ---- phase B: mixer write + ffn read, FFN, all-reduce ----
void Nano::phase_b(int b, int M, bool copy, int mb) {
  const Block& bk = blocks_[b];
  Probes pr{&probe_, ranks_[0]->q, b, M, {}};
  float* lat_red = ranks_[0]->red + M * D::kD;
  for (auto& R : ranks_) {
    auto& q = *R->q;
    const auto& k = R->blk[b];
    const int r = R->r;
    if (copy) pcx_->reduce_f32(r, 2 * mb, R->part, R->red, M * kPartW);
    NanoResidual wr;
    wr.M = M, wr.S = R->S, wr.u = R->red, wr.ldu = D::kD, wr.write_logit = k.attn_write, wr.retain_logit = k.attn_retain;
    if (bk.ffn != '.') wr.read[0] = {k.ffn_read, k.ffn_norm, R->x_ffn, D::kD}, wr.nreads = 1;
    nano_residual(q, wr);
    pr(r, "mixer_out", D::kD, 'f', R->red);
    if (bk.ffn == '.') {
      pr(r, "streams_out", 3 * D::kD, 'f', R->S);
      continue;
    }
    pr(r, "streams_mid", 3 * D::kD, 'f', R->S);
    pr(r, "ffn_in", D::kD, 'b', R->x_ffn);
    if (bk.ffn == 'E') {
      pr(r, "moe.routed_latent", D::kLatent, 'f', lat_red);
      R->moe_out(k.moe, M, R->red + M * D::kD, R->x_ffn);
    } else {
      R->mx8(k.ff1, M, R->x_ffn, D::kD, R->hid, k.ff1.N, true, 16.0f, nullptr);
      R->mx8(k.ff2, M, R->hid, k.ff1.N, R->part2, D::kD, false, 0.f, nullptr);
    }
    if (copy) pcx_->send(r, 2 * mb + 1, R->part2, static_cast<size_t>(M) * D::kD * 4, q.ext_oneapi_submit_barrier());
    else allreduce(r, 2 * b + 1, M, R->part2, R->u, M * D::kD);
  }
  pr.flush();
  if (copy && bk.ffn != '.')
    for (auto& R : ranks_) pcx_->post(R->r, 2 * mb + 1, static_cast<size_t>(M) * D::kD * 4);
}

// ---- phase C: FFN write fused with the next block's reads (or the final readout) ----
void Nano::phase_c(int b, int M, bool copy, int mb) {
  if (blocks_[b].ffn == '.') return;
  Probes pr{&probe_, ranks_[0]->q, b, M, {}};
  for (auto& R : ranks_) {
    const auto& k = R->blk[b];
    if (copy) pcx_->reduce_f32(R->r, 2 * mb + 1, R->part2, R->u, M * D::kD);
    NanoResidual fw;
    fw.M = M, fw.S = R->S, fw.u = R->u, fw.ldu = D::kD, fw.write_logit = k.ffn_write, fw.retain_logit = k.ffn_retain;
    if (b + 1 < D::kBlocks) {
      const auto& n = R->blk[b + 1];
      fw.read[0] = {n.attn_read, n.attn_norm, R->x_mix, D::kD};
      fw.nreads = 1;
      if (blocks_[b + 1].ffn == 'E') fw.read[1] = {n.sc_read, n.moe.sc_norm, R->x_sc, D::kD}, fw.nreads = 2;
    } else {
      fw.read[0] = {R->readout, R->norm, R->fin, D::kD};
      fw.nreads = 1;
    }
    nano_residual(*R->q, fw);
    pr(R->r, "ffn_out", D::kD, 'f', R->u);
    pr(R->r, "streams_out", 3 * D::kD, 'f', R->S);
  }
  pr.flush();
}

void Nano::head(int M, const uint16_t* const* hidden, int32_t* out_tokens, float* logits, const LmSampleParams* sp_in) {
  for (auto& R : ranks_) {
    GemvBf16 g;
    g.M = M, g.K = D::kD, g.N = D::kVocabRank, g.x = hidden[R->r], g.ldx = D::kD, g.w = R->lm_head;
    g.y = R->logits, g.ldy = D::kVocabRank, g.y_bf16 = false, g.round_bf16 = false;
    gemv_bf16(*R->q, g);
  }
  if (logits) {  // checks: the full logits to the host, greedy there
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
    std::memcpy(logits, host.data(), host.size() * 4);
    return;
  }
  LmSampleParams sp;
  if (sp_in) sp = *sp_in;
  else sp.temperature = 0.0f;
  submit_head(M, nullptr, sp);
  finish(M, out_tokens);
}

void Nano::submit_head(int M, const uint16_t* const* hidden, const LmSampleParams& sp_in, bool draft) {
  if (hidden && draft && ranks_[0]->lm_head_q.w) {
    for (auto& R : ranks_) {
      GemvMx8 g;
      g.M = M, g.K = D::kD, g.N = D::kVocabRank, g.x = hidden[R->r], g.ldx = D::kD, g.w = R->lm_head_q.w;
      g.s = R->lm_head_q.s, g.y = R->logits, g.ldy = D::kVocabRank;
      const auto c = gemv_mx8_choose(g);
      if (!gemv_mx8_supported(g, c)) throw std::runtime_error("Nano: draft head gemv_mx8");
      gemv_mx8(*R->q, g, c);
    }
  } else if (hidden)
    for (auto& R : ranks_) {
      GemvBf16 g;
      g.M = M, g.K = D::kD, g.N = D::kVocabRank, g.x = hidden[R->r], g.ldx = D::kD, g.w = R->lm_head;
      g.y = R->logits, g.ldy = D::kVocabRank, g.y_bf16 = false, g.round_bf16 = false;
      gemv_bf16(*R->q, g);
    }
  LmSampleParams sp = sp_in;
  sp.step = 0, sp.seed = 0;  // both from the input block (one graph serves every step and seed)
  for (auto& R : ranks_) {
    sp.step_dev = R->ctl, sp.seed_dev = R->ctl + 1;
    sp.rows = R->bs ? R->rows_dev : nullptr;
    LmCandArgs ca;
    ca.M = M, ca.N = D::kVocabRank, ca.logits = R->logits, ca.ld = D::kVocabRank, ca.id_base = R->r * D::kVocabRank;
    ca.record = rec_[R->r], ca.workspace = R->cand_ws;
    lm_candidates(*R->q, ca, sp);
    // both records are in host USM once both ranks pass
    ar_->barrier(R->r, kMtpSite + 3);
  }
  for (auto& R : ranks_) {
    LmSampleParams spr = sp;
    spr.step_dev = R->ctl, spr.seed_dev = R->ctl + 1;
    spr.rows = R->bs ? R->rows_dev : nullptr;
    if (verify_rows_ > 0 && !sp.greedy()) spr.draft = R->tok_dev + 1, spr.n_draft = verify_rows_;  // row m's draft: token m + 1
    lm_sample(*R->q, M, rec_[0], rec_[1], spr, R->sampled, R->sflags);
    ar_->end_step(R->r);
  }
}

void Nano::finish(int M, int32_t* out_tokens) {
  if (out_tokens) ranks_[0]->q->memcpy(tok_host_, ranks_[0]->sampled, M * 4);
  for (auto& R : ranks_) R->q->wait();
  ar_->check();
  if (out_tokens) std::memcpy(out_tokens, tok_host_, M * 4);
}


void Nano::step(const int32_t* tokens, int M, int32_t* out_tokens, float* logits, const LmSampleParams* sp) {
  if (M < 1 || M > D::kMaxM) throw std::runtime_error("Nano: M must be 1..8");
  if (s_->pos + M > opt_.capacity) throw std::runtime_error("Nano: sequence exceeds capacity");
  LmSampleParams s;
  if (sp) s = *sp;
  else s.temperature = 0.0f;
  const bool verify_step = ranks_[0]->verify;
  if (!verify_step) mtp_fix(tokens[0]);  // the MTP row before this step pairs its hidden with tokens[0]
  fin_slot_ = cur_;
  upload_inputs(tokens, M, s_->pos, &s);
  s_->last_rows = M;
  const uint16_t* hid[2] = {ranks_[0]->fin, ranks_[1]->fin};
  if (logits) {
    submit_trunk(M, s);
    head(M, hid, out_tokens, logits, sp);
  } else {
    const bool verify = ranks_[0]->verify;
    run_graph(probe_ || core_,
              {0.f, float(M), float(verify), float(verify_rows_), s.temperature, s.top_p, float(s.top_k), s.min_p, float(cur_)},
              [&] {
                submit_trunk(M, s);
                submit_head(M, hid, s);
              });
    finish(M, out_tokens);
  }
  if (s_->mtp && !verify_step && M > 1)  // MTP rows of this step's rows but the last (its token comes later)
    mtp_step(tokens + 1, M - 1, s_->pos, MtpIn::Target, 0, nullptr);
  s_->pos += M;
  if (!verify_step) s_->mtp_next = -1;
}

void Nano::step_batch(const int* slots, const int32_t* tokens, int B, int32_t* out, const LmSampleParams* sp) {
  if (B < 1 || B > D::kMaxM) throw std::runtime_error("Nano: step_batch of 1..8 rows");
  if (probe_ || core_) throw std::runtime_error("Nano: step_batch runs without probes and core hooks");
  batch_.assign(slots, slots + B);
  for (int m = 0; m < B; ++m) {
    if (slots[m] < 0 || slots[m] >= static_cast<int>(seqs_.size())) throw std::runtime_error("Nano: step_batch slot");
    for (int j = 0; j < m; ++j)
      if (slots[j] == slots[m]) throw std::runtime_error("Nano: step_batch needs different slots");
    if (seqs_[slots[m]].pos + 1 > opt_.capacity) throw std::runtime_error("Nano: sequence exceeds capacity");
  }
  // inputs: tokens, positions, per-row sampling settings and embedding rows of every row's slot
  for (auto& R : ranks_) R->q->wait();  // in_host_ may still feed an earlier copy
  std::memset(in_host_, 0, kInWords * 4);
  uint16_t* rows = reinterpret_cast<uint16_t*>(in_host_ + kInWords);
  LmRowParams* rp = reinterpret_cast<LmRowParams*>(in_host_ + kRowWords);
  bool any_sample = false, need_sum = false;
  for (int m = 0; m < B; ++m) {
    Seq& q = seqs_[slots[m]];
    embed_rows(tokens + m, 1, q.pos, rows + static_cast<size_t>(m) * D::kD, &q.spans);
    in_host_[m] = tokens[m];
    in_host_[D::kMaxM + m] = q.pos;
    const LmSampleParams& p = sp[m];
    LmRowParams& r = rp[m];
    r.temperature = p.greedy() ? 0.0f : p.temperature;
    r.top_p = p.top_p, r.min_p = p.min_p, r.top_k = p.top_k;
    r.seed_lo = static_cast<uint32_t>(p.seed), r.seed_hi = static_cast<uint32_t>(p.seed >> 32);
    r.step = static_cast<uint32_t>(q.steps++);
    any_sample |= !p.greedy();
    need_sum |= !p.greedy() && p.top_k <= 0;
  }
  for (auto& R : ranks_) {
    R->q->memcpy(R->in_dev, in_host_, kInWords * 4);
    R->q->memcpy(R->emb, rows, static_cast<size_t>(B) * D::kD * 2);
  }
  // the scalar settings cover every row (lm_sample.h: LmSampleParams::rows)
  LmSampleParams all;
  all.temperature = any_sample ? 1.0f : 0.0f;
  all.top_k = need_sum ? 0 : 20;
  std::vector<float> key = {2.f, float(B), float(any_sample), float(need_sum)};
  for (int m = 0; m < B; ++m) key.push_back(float(slots[m]));
  const uint16_t* hid[2] = {ranks_[0]->fin, ranks_[1]->fin};
  for (auto& R : ranks_) R->bs = &batch_;
  fin_slot_ = -1;
  try {
    run_graph(false, key, [&] {
      submit_trunk(B, all);
      submit_head(B, hid, all);  // per-row settings while the ranks' bs is set
    });
  } catch (...) {
    for (auto& R : ranks_) R->bs = nullptr;
    throw;
  }
  for (auto& R : ranks_) R->bs = nullptr;
  finish(B, out);
  for (int m = 0; m < B; ++m) {
    Seq& q = seqs_[slots[m]];
    q.pos += 1;
    q.last_rows = 1;
    q.mtp_next = -1;
  }
}

void Nano::submit_trunk(int M, const LmSampleParams&) {
  for (int b = 0; b < D::kBlocks; ++b) run_block(b, M);
  if (blocks_.back().ffn == '.') {
    for (auto& R : ranks_) {
      NanoResidual rd;
      rd.M = M, rd.S = R->S, rd.read[0] = {R->readout, R->norm, R->fin, D::kD}, rd.nreads = 1;
      nano_residual(*R->q, rd);
    }
  }
  if (probe_) probe_(-1, "final.hidden", M, D::kD, 'b', ranks_[0]->fin, *ranks_[0]->q);
}

void Nano::mtp_step(const int32_t* tokens, int M, int pos0, MtpIn in, int src_row, int32_t* drafts,
                    const uint16_t* host_hidden, float* logits) {
  if (M < 1 || M > ranks_[0]->rows) throw std::runtime_error("Nano: mtp_step rows");
  if (pos0 < 0 || pos0 + M > opt_.capacity) throw std::runtime_error("Nano: mtp_step position");
  const bool head_on = drafts || logits;
  if (head_on && M > D::kMaxM) throw std::runtime_error("Nano: mtp_step drafts for at most 8 rows");
  mtp_pos0_ = pos0;
  if (in == MtpIn::Host && !host_hidden) throw std::runtime_error("Nano: mtp_step(Host) needs host_hidden");
  if (in == MtpIn::Target && fin_slot_ != cur_) throw std::runtime_error("Nano: mtp_step(Target) after another slot ran");
  LmSampleParams greedy;
  greedy.temperature = 0.0f;
  // MTP row m (position pos0 + m) embeds the token of position pos0 + m + 1
  if (M <= D::kMaxM) {
    upload_inputs(tokens, M, pos0, &greedy, pos0 + 1);
  } else {
    upload_embeddings(tokens, M, pos0 + 1);
  }
  if (in == MtpIn::Host) {
    if (M > D::kMaxM) throw std::runtime_error("Nano: mtp_step(Host) for at most 8 rows");
    for (auto& R : ranks_) R->q->memcpy(R->hin, host_hidden, static_cast<size_t>(M) * D::kD * 2);
    for (auto& R : ranks_) R->q->wait();
  }
  if (logits) {
    submit_mtp(M, in, src_row, pos0, false);
    const uint16_t* hid[2] = {ranks_[0]->m_out, ranks_[1]->m_out};
    head(M, hid, drafts, logits, nullptr);
    return;
  }
  run_graph(probe_ || core_ || M > D::kMaxM || in == MtpIn::Host,
            {1.f, float(M), float(int(in)), float(src_row), float(head_on), float(cur_)}, [&] {
              submit_mtp(M, in, src_row, pos0, head_on);
              if (head_on) {
                const uint16_t* hid[2] = {ranks_[0]->m_out, ranks_[1]->m_out};
                submit_head(M, hid, greedy, true);
              } else if (M <= D::kMaxM) {  // close the decode all-reduce step the head would have closed
                ar_->end_step(0);
                ar_->end_step(1);
              }
            });
  finish(M, head_on ? drafts : nullptr);
}

// The MTP layer on rows [0, M) up to its output hidden m_out (no head).
void Nano::submit_mtp(int M, MtpIn in, int src_row, int pos0, bool) {
  constexpr int b = D::kMtpBlock;
  Probes pr{&probe_, ranks_[0]->q, b, M, {}};
  // ---- z = [norm_e(embed) | norm_h(h)] @ mtp_linear: rank 0 holds the embedding half of K ----
  for (auto& R : ranks_) {
    const auto& mt = R->mtp;
    const uint16_t* h = (in == MtpIn::Target ? R->fin : in == MtpIn::Draft ? R->m_out : R->hin) +
                        static_cast<size_t>(src_row) * D::kD;
    if (R->r == 0) R->rms(M, nullptr, nullptr, nullptr, R->emb, mt.norm_e, R->m_in);
    else R->rms(M, nullptr, nullptr, nullptr, h, mt.norm_h, R->m_in);
    R->mx8(mt.linear, M, R->m_in, D::kD, R->part, D::kD, false, 0.f, nullptr);
    allreduce(R->r, kMtpSite, M, R->part, R->z, M * D::kD);
  }
  pr(0, "x", D::kD, 'f', ranks_[0]->z);
  pr.flush();
  // ---- attention + routed experts (shortcut: router reads z), one all-reduce ----
  for (auto& R : ranks_) {
    const auto& mt = R->mtp;
    auto& q = *R->q;
    R->rms(M, R->z, nullptr, nullptr, nullptr, mt.attn_norm, R->x_mix);
    R->rms(M, R->z, nullptr, nullptr, nullptr, mt.moe.sc_norm, R->x_sc);
    R->routed(mt.moe, M, R->x_sc, R->part + M * D::kD, pr);
    if (!core_ || !core_(b, R->r, M, R->x_mix, R->core, q)) R->mqa_core(mt.mqa, M, R->x_mix, pos0, R->mtp_pos_dev);
    R->mx8(mt.mqa.wo, M, R->core, kMqaCore, R->part, D::kD, false, 0.f, nullptr);
    allreduce(R->r, kMtpSite + 1, M, R->part, R->red, M * kPartW);
  }
  pr.flush();
  // ---- r = z + a, f = ffn_norm(r), m = routed + shared, out = out_norm(m + r) ----
  for (auto& R : ranks_) {
    const auto& mt = R->mtp;
    R->rms(M, R->z, R->red, R->rr, nullptr, mt.ffn_norm, R->x_ffn);
    pr(R->r, "moe.routed_latent", D::kLatent, 'f', R->red + M * D::kD);
    R->moe_out(mt.moe, M, R->red + M * D::kD, R->x_ffn);
    allreduce(R->r, kMtpSite + 2, M, R->part2, R->u, M * D::kD);
  }
  pr.flush();
  for (auto& R : ranks_) R->rms(M, R->u, R->rr, nullptr, nullptr, R->mtp.out_norm, R->m_out);
  pr(0, "hidden_out", D::kD, 'b', ranks_[0]->m_out);
  pr.flush();
}

}  // namespace crocinfer::model

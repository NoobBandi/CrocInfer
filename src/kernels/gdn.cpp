// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet core (conv1d + l2norm + gated delta rule + gated RMSNorm), see include/crocinfer/gdn.h.
//
// Work-group (key head kh, slice s of NS) owns state columns v0 .. v0 + VC (VC = 128 / NS) of
// both value heads 2 kh and 2 kh + 1 that read key head kh: NCOL = 2 VC columns. Lane l owns
// column col = l / LPC (LPC = 128 / NCOL lanes per column) and the k quads kl + LPC * j, so every
// state load and store is 16 contiguous bytes and the LPC lanes of a column read 128 B runs. The
// state stays in registers across all chunks. Per chunk of n <= 8 tokens:
//   A  conv + silu for the 256 q / k channels of the key head and the NCOL value channels
//      (8 channels per lane, 16-byte loads); beta / g of both value heads
//   B  partial sums: |q_t|^2, |k_t|^2; Gram dots k_i.q_t (i <= t), k_i.k_t (i < t); and
//      P_t = S^T k_t, Q_t = S^T q_t over each lane's k range -- all on the raw (unnormalised)
//      vectors, the l2 factors are applied when the partials are combined
//   C1 l2 factors, cumulative log decays c_t per value head
//   C2 combined, normalised and decayed: KQd[i][t] = e^{c_t - c_i} k_i.q_t, KKd[i][t],
//      PQ[col] = (e^{c_t} P_t, e^{c_t} Q_t)
//   D  one lane per column solves  d_t = beta_t (v_t - e^{c_t} P_t - sum_{i<t} KKd[i][t] d_i),
//      o_t = e^{c_t} Q_t + sum_{i<=t} KQd[i][t] d_i
//   E  state update token by token: S = e^{g_t} S + k_t d_t^T (the reference's order of operations)
// All cross-lane sums go through SLM; 6 barriers per chunk. Token loops stay rolled.
// Then one last-arriver step per key head: q / k conv state and the gated RMSNorm of both heads.
#include "crocinfer/gdn.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "gdn_chunk.h"
#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 128;
constexpr int kD = 128;   // head dim (key and value)
constexpr int kCh = 8;    // tokens per chunk
constexpr int kHpk = 2;   // value heads per key head (Qwen4: 32 / 16)

struct GdnParams {  // pointers carry the global qualifier in device code (see kcommon.h)
  const CROCINFER_GLOBAL uint16_t* qkv;
  const CROCINFER_GLOBAL uint16_t* z;
  const CROCINFER_GLOBAL uint16_t* a;
  const CROCINFER_GLOBAL uint16_t* b;
  const CROCINFER_GLOBAL uint16_t* conv_w;
  const CROCINFER_GLOBAL uint16_t* A_log;
  const CROCINFER_GLOBAL uint16_t* dt_bias;
  const CROCINFER_GLOBAL uint16_t* norm_w;
  CROCINFER_GLOBAL uint16_t* conv_state;
  CROCINFER_GLOBAL float* state;
  CROCINFER_GLOBAL uint16_t* out;
  CROCINFER_GLOBAL float* state_all;
  CROCINFER_GLOBAL uint16_t* conv_state_all;
  CROCINFER_GLOBAL uint32_t* ctr;
  CROCINFER_GLOBAL float* o_ws;
  CROCINFER_GLOBAL float* ss_ws;
  int ld_qkv, ld_z, ld_a, ld_b, ld_out;
  int T, Hk, Hv, NS, C;
  float eps;
  CROCINFER_GLOBAL uint64_t* ts;
  int dbg;  // CROCINFER_GDN_DBG: stop after stage 2 A ... 6 D; 9 no cross-group step; 14 no state traffic
};

// SLM float layout (offsets in floats). NCOL = state columns per work-group over both value heads.
template <int NCOL>
struct Slm {
  static constexpr int LPC = kWg / NCOL;
  static constexpr int QR = 0;                      // [8][128] raw q (conv + silu)
  static constexpr int KR = QR + kCh * kD;          // [8][128] raw k
  static constexpr int VV = KR + kCh * kD;          // [8][NCOL] v
  static constexpr int L2P = VV + kCh * NCOL;       // [16 lanes][16 vectors] |x|^2 partials (q_t, k_t)
  static constexpr int GP = L2P + 16 * 16;          // [16 lanes][64 dots] Gram partials
  static constexpr int PQP = GP + 16 * 64;          // [16 j][128 lanes] S^T k_t (j = 2t), S^T q_t (2t + 1)
  static constexpr int GB = PQP + NCOL * LPC * 16;  // [kHpk][2][8] g_t, beta_t
  static constexpr int INV = GB + kHpk * 16;        // [8] q factor (incl. 1/sqrt(128)), [8] k factor
  static constexpr int CT = INV + 16;               // [kHpk][3][8] c_t, e^{c_t}, e^{g_t}
  static constexpr int KQD = CT + kHpk * 24;        // [kHpk][8 i][8 t]
  static constexpr int KKD = KQD + kHpk * 64;       // [kHpk][8 i][8 t]
  static constexpr int PQ = KKD + kHpk * 64;        // [16 j][NCOL] e^{c_t} P_t (j = 2t), e^{c_t} Q_t
  static constexpr int DD = PQ + NCOL * 16;         // [8][NCOL] d_t
  static constexpr int OO = DD + kCh * NCOL;        // [8][NCOL] o_t (bf16-rounded)
  static constexpr int SIZE = OO + kCh * NCOL;
};

// Gram dot index -> (i, t, is_kq): 0..35 are k_i.q_t for i <= t, 36..63 are k_i.k_t for i < t.
inline void gram_pair(int di, int& i, int& t, bool& kq) {
  if (di < 36) {
    kq = true;
    t = 0;
    while ((t + 1) * (t + 2) / 2 <= di) ++t;
    i = di - t * (t + 1) / 2;
  } else {
    kq = false;
    const int dj = di - 36;
    t = 1;
    while (t * (t + 1) / 2 <= dj) ++t;
    i = dj - t * (t - 1) / 2;
  }
}

template <int NCOL>
struct GdnKernel {
  GdnParams p;
  sycl::local_accessor<float, 1> slm;
  sycl::local_accessor<sycl::uint4, 1> hist;  // [3][NG] old conv state, 8 bf16 per entry

  static constexpr int VC = NCOL / kHpk;       // columns per value head
  static constexpr int LPC = kWg / NCOL;       // lanes per column
  static constexpr int NQ = 32 / LPC;          // k quads per lane
  static constexpr int NG = (256 + NCOL) / 8;  // conv channel groups of 8
  static constexpr int NSC = 2 * kD / NCOL;     // = NS
  static constexpr int NP = (kWg - kHpk * kCh) / NG;  // conv lanes per channel group (token parts)
  static constexpr int kTpl = (kCh + NP - 1) / NP;    // tokens per conv lane at most

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  // Global conv channel of local channel lc (q 0..127, k 128..255, then the VC value channels of
  // each of the kHpk value heads).
  inline int chan(int lc, int kh, int v0) const {
    if (lc < kD) return kh * kD + lc;
    if (lc < 2 * kD) return p.Hk * kD + kh * kD + (lc - kD);
    const int u = lc - 2 * kD;
    return 2 * p.Hk * kD + (kh * kHpk + u / VC) * kD + v0 + u % VC;
  }
  inline sycl::uint4 conv_row(int tau, int gi, int cg) const {  // raw input of token tau, 8 channels
    if (tau < 0) return hist[(3 + tau) * NG + gi];
    return ld16(p.qkv + static_cast<size_t>(tau) * p.ld_qkv + cg);
  }
  inline sycl::uint4 conv_row_g(int tau, int cg) const {  // same, old state read from global memory
    // one load from a selected address: guarded loads make the compiler serialise them
    const CROCINFER_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + cg
                                             : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + cg;
    return ld16(ptr);
  }
  // conv state rows after token t (t = T - 1 is the live state) are inputs t - 2, t - 1, t
  inline void write_conv(int l, int kh, int v0, int g0, int g1) const {
    const int ng = g1 - g0;
    for (int e = l; e < 3 * ng; e += kWg) {
      const int j = e / ng, gi = g0 + e % ng, cg = chan(gi * 8, kh, v0);
      CROCINFER_GU4(p.conv_state + static_cast<size_t>(j) * p.C + cg) = conv_row(p.T - 3 + j, gi, cg);
    }
    if (p.conv_state_all)
      for (int e = l; e < 3 * ng * p.T; e += kWg) {
        const int t = e / (3 * ng), j = (e / ng) % 3, gi = g0 + e % ng, cg = chan(gi * 8, kh, v0);
        CROCINFER_GU4(p.conv_state_all + (static_cast<size_t>(t) * 3 + j) * p.C + cg) =
            conv_row(t - 2 + j, gi, cg);
      }
  }

  void operator()(sycl::nd_item<1> it) const {
    using S = Slm<NCOL>;
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    const int NS = p.NS;
    const int wg = static_cast<int>(it.get_group(0));
    const int kh = wg / NS, s = wg % NS;
    const int v0 = s * VC;
    const int l = static_cast<int>(it.get_local_id(0));
    const int col = l / LPC, kl = l % LPC;
    const int hh_l = col / VC, h_l = kh * kHpk + hh_l;  // value head of this lane's column
    auto stamp = [&](int i) {
      if (p.ts) {
        const uint64_t c = syclex::clock<syclex::clock_scope::sub_group>();
        if (l == 0) p.ts[static_cast<size_t>(wg) * 16 + i] = c;
      }
    };
    stamp(0);
    stamp(13);

    // Every global load of a stage is issued before any of its results is touched, without branches
    // between issue and use: the device compiler inserts a wait wherever a loaded register is
    // copied (a phi after an if, an SLM store), and a wait stalls every later instruction of the
    // thread. Loads also come back roughly in issue order, so the small inputs go first and the
    // state slice (consumed in stage B) last.
    const int ln = l % 16, sg = l / 16;
    // conv lanes: (channel group gi of 8, token part tp); the NP lanes of a group split the tokens
    const int gi = l % NG, tp = sycl::min(l / NG, NP - 1);
    const bool conv_lane0 = l < NG * NP;
    const int lc0 = gi * 8, cg = chan(lc0, kh, v0);
    // beta / g lanes: (value head bh, token in chunk bt); other lanes compute on clamped indices
    const int bl = sycl::max(l - (kWg - kHpk * kCh), 0);
    const int bh = bl / kCh, bt = bl % kCh, bhead = kh * kHpk + bh;
    const bool beta_lane = l >= kWg - kHpk * kCh;
    auto conv_range = [&](int t0, int& n, int& ta, int& tb) {
      n = sycl::min(kCh, p.T - t0);
      const int tpn = (n + NP - 1) / NP;
      ta = sycl::min(tp * tpn, n - 1), tb = sycl::min(n, tp * tpn + tpn);
    };
    sycl::uint4 wr[4], xr[kTpl + 3];  // 8 channels x 4 taps (one 64-byte run); rows ta - 3 .. tb - 1
    float bb, aa;
    auto load_chunk = [&](int t0) {
      int n, ta, tb;
      conv_range(t0, n, ta, tb);
#pragma unroll
      for (int r = 0; r < kTpl + 3; ++r)  // rows past the lane's range re-read its last row
        xr[r] = conv_row_g(t0 + sycl::min(ta - 3 + r, tb - 1), cg);
      const int btok = t0 + sycl::min(bt, n - 1);
      bb = bf16_to_float(p.b[static_cast<size_t>(btok) * p.ld_b + bhead]);
      aa = bf16_to_float(p.a[static_cast<size_t>(btok) * p.ld_a + bhead]);
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) wr[r] = ld16(p.conv_w + static_cast<size_t>(cg) * 4 + r * 8);
    load_chunk(0);
    const float alog = bf16_to_float(p.A_log[bhead]);
    const float dtb = bf16_to_float(p.dt_bias[bhead]);
    // old conv state (written back at the end): entries l and l + 128 of [3][NG]
    const int he0 = l, he1 = sycl::min(l + kWg, 3 * NG - 1);
    const sycl::uint4 hv0 = ld16(p.conv_state + static_cast<size_t>(he0 / NG) * p.C + chan((he0 % NG) * 8, kh, v0));
    const sycl::uint4 hv1 = ld16(p.conv_state + static_cast<size_t>(he1 / NG) * p.C + chan((he1 % NG) * 8, kh, v0));
    float st[NQ][4];
    CROCINFER_GLOBAL float* srow = p.state + (static_cast<size_t>(h_l) * kD + v0 + col % VC) * kD;
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      const sycl::float4 v = CROCINFER_CG4(srow + (kl + LPC * j) * 4);
      st[j][0] = v[0], st[j][1] = v[1], st[j][2] = v[2], st[j][3] = v[3];
    }
    stamp(14);
    const float A = -sycl::native::exp(alog);

    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(kD));
    CROCINFER_LOCAL float* dst0 = lc0 < kD       ? sm + S::QR + lc0
                            : lc0 < 2 * kD ? sm + S::KR + (lc0 - kD)
                                           : sm + S::VV + (lc0 - 2 * kD);
    const int ld = lc0 < 2 * kD ? kD : NCOL;
    for (int t0 = 0; t0 < p.T; t0 += kCh) {
      int n, ta, tb;
      conv_range(t0, n, ta, tb);
      // ---- A: conv + silu; beta, g --------------------------------------------------------------
      const bool conv_lane = conv_lane0 && tp * ((n + NP - 1) / NP) < n;
      if (t0 == 0) stamp(12);
#pragma unroll
      for (int j = 0; j < kTpl; ++j) {
        float x[4][8], y8[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) unpack8(xr[j + r], x[r]);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const uint32_t w01 = wr[c / 2][(c % 2) * 2], w23 = wr[c / 2][(c % 2) * 2 + 1];
          const float y = rbf(bf16_lo(w01) * x[0][c] + bf16_hi(w01) * x[1][c] + bf16_lo(w23) * x[2][c] +
                              bf16_hi(w23) * x[3][c]);
          y8[c] = rbf(y * fast_sigmoid(y));
        }
        if (conv_lane && ta + j < tb) {
          CROCINFER_LOCAL float* dst = dst0 + (ta + j) * ld;
          CROCINFER_L4(dst) = sycl::float4(y8[0], y8[1], y8[2], y8[3]);
          CROCINFER_L4(dst + 4) = sycl::float4(y8[4], y8[5], y8[6], y8[7]);
        }
      }
      {
        const float x = aa + dtb;
        const float sp = x > 20.f ? x : sycl::log1p(sycl::native::exp(x));  // F.softplus, threshold 20
        if (beta_lane && bt < n) {
          sm[S::GB + bh * 16 + bt] = A * sp;
          sm[S::GB + bh * 16 + kCh + bt] = rbf(fast_sigmoid(bb));
        }
      }
      if (t0 == 0) {
        hist[he0] = hv0;
        hist[he1] = hv1;
      }
      if (t0 == 0) stamp(11);
      slm_barrier(it);
      if (t0 == 0) stamp(2);
      if (p.dbg == 2) break;

      // ---- B: partial sums (16 lanes of a sub-group stride one vector: no SLM bank conflicts) -----
      if (2 * sg < 2 * n) {  // |x|^2: sub-group sg takes vectors 2 sg, 2 sg + 1
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int vi = 2 * sg + u;
          if (vi < 2 * n) {
            const CROCINFER_LOCAL float* x = sm + (vi < n ? S::QR + vi * kD : S::KR + (vi - n) * kD);
            float acc = 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m) acc += x[ln + 16 * m] * x[ln + 16 * m];
            sm[S::L2P + ln * 16 + vi] = acc;
          }
        }
      }
#pragma unroll 1
      for (int u = 0; u < 8; ++u) {  // Gram: sub-group sg takes dots 8 sg .. 8 sg + 7
        const int di = 8 * sg + u;
        int gi2, gt;
        bool kq;
        gram_pair(di, gi2, gt, kq);
        if (gt < n) {
          const CROCINFER_LOCAL float* x = sm + S::KR + gi2 * kD;
          const CROCINFER_LOCAL float* y = sm + (kq ? S::QR : S::KR) + gt * kD;
          float acc = 0.f;
#pragma unroll
          for (int m = 0; m < 8; ++m) acc += x[ln + 16 * m] * y[ln + 16 * m];
          sm[S::GP + ln * 64 + di] = acc;
        }
      }
#pragma unroll 1
      for (int t = 0; t < n; ++t) {  // S^T k_t, S^T q_t over this lane's k quads
        float pa = 0.f, qa = 0.f;
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
          const int k = (kl + LPC * j) * 4;
          const sycl::float4 kv = CROCINFER_CL4(sm + S::KR + t * kD + k);
          const sycl::float4 qv = CROCINFER_CL4(sm + S::QR + t * kD + k);
          pa += st[j][0] * kv[0] + st[j][1] * kv[1] + st[j][2] * kv[2] + st[j][3] * kv[3];
          qa += st[j][0] * qv[0] + st[j][1] * qv[1] + st[j][2] * qv[2] + st[j][3] * qv[3];
        }
        sm[S::PQP + (2 * t) * kWg + l] = pa;
        sm[S::PQP + (2 * t + 1) * kWg + l] = qa;
      }
      slm_barrier(it);
      if (t0 == 0) stamp(3);
      if (p.dbg == 3) break;

      // ---- C1: l2 factors, cumulative decays --------------------------------------------------
      if (l < 2 * n) {
        float acc = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) acc += sm[S::L2P + e * 16 + l];
        const float r = sycl::rsqrt(acc + 1e-6f);
        if (l < n)
          sm[S::INV + l] = r * inv_sqrt_d;
        else
          sm[S::INV + kCh + (l - n)] = r;
      } else if (l >= 64 && l < 64 + kHpk * kCh && (l - 64) % kCh < n) {
        const int hh = (l - 64) / kCh, t = (l - 64) % kCh;
        float c = 0.f;
        for (int j = 0; j <= t; ++j) c += sm[S::GB + hh * 16 + j];
        sm[S::CT + hh * 24 + t] = c;
        sm[S::CT + hh * 24 + kCh + t] = sycl::native::exp(c);
        sm[S::CT + hh * 24 + 2 * kCh + t] = sycl::native::exp(sm[S::GB + hh * 16 + t]);
      }
      slm_barrier(it);
      if (t0 == 0) stamp(4);
      if (p.dbg == 4) break;

      // ---- C2: normalised, decayed Gram matrices and S^T k, S^T q ------------------------------
      {
        const int hh = l / 64, di = l % 64;  // kHpk * 64 = 128 lanes
        int gi2, gt;
        bool kq;
        gram_pair(di, gi2, gt, kq);
        if (gt < n) {
          float raw = 0.f;
#pragma unroll
          for (int e = 0; e < 16; ++e) raw += sm[S::GP + e * 64 + di];
          const float fi = sm[S::INV + kCh + gi2];
          const float ft = kq ? sm[S::INV + gt] : sm[S::INV + kCh + gt];
          const float dec = sycl::native::exp(sm[S::CT + hh * 24 + gt] - sm[S::CT + hh * 24 + gi2]);
          sm[(kq ? S::KQD : S::KKD) + hh * 64 + gi2 * kCh + gt] = raw * fi * ft * dec;
        }
      }
      for (int e = l; e < NCOL * 2 * n; e += kWg) {
        const int j = e / NCOL, c = e % NCOL, t = j / 2;
        float acc = 0.f;
#pragma unroll
        for (int q = 0; q < LPC; ++q) acc += sm[S::PQP + j * kWg + c * LPC + q];
        const float f = (j & 1) ? sm[S::INV + t] : sm[S::INV + kCh + t];
        sm[S::PQ + j * NCOL + c] = acc * f * sm[S::CT + (c / VC) * 24 + kCh + t];
      }
      slm_barrier(it);
      if (t0 == 0) stamp(5);
      if (p.dbg == 5) break;

      // ---- D: per-column recurrence -----------------------------------------------------------
      if (l < NCOL) {
        const int c = l, hh = c / VC;
        const CROCINFER_LOCAL float* kkd = sm + S::KKD + hh * 64;
        const CROCINFER_LOCAL float* kqd = sm + S::KQD + hh * 64;
        float d[kCh];
#pragma unroll
        for (int t = 0; t < kCh; ++t) {
          if (t < n) {
            float cur = sm[S::PQ + (2 * t) * NCOL + c];
            float o = sm[S::PQ + (2 * t + 1) * NCOL + c];
#pragma unroll
            for (int i = 0; i < t; ++i) {
              cur += kkd[i * kCh + t] * d[i];
              o += kqd[i * kCh + t] * d[i];
            }
            d[t] = sm[S::GB + hh * 16 + kCh + t] * (sm[S::VV + t * NCOL + c] - cur);
            o += kqd[t * kCh + t] * d[t];
            const float ob = rbf(o);  // core_attn_out is bf16 in the reference
            sm[S::DD + t * NCOL + c] = d[t];
            sm[S::OO + t * NCOL + c] = ob;
            p.o_ws[(static_cast<size_t>(t0 + t) * p.Hv + kh * kHpk + hh) * kD + v0 + c % VC] = ob;
          }
        }
      }
      slm_barrier(it);
      if (t0 == 0) stamp(6);
      if (p.dbg == 6) break;

      // ---- E: state update, norm partials -------------------------------------------------------
#pragma unroll
      for (int t = 0; t < kCh; ++t) {
        if (t >= n) break;
        const float at = sm[S::CT + hh_l * 24 + 2 * kCh + t];
        const float dv = sm[S::DD + t * NCOL + col];
        const float fk = sm[S::INV + kCh + t];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
          const sycl::float4 kv = CROCINFER_CL4(sm + S::KR + t * kD + (kl + LPC * j) * 4);
#pragma unroll
          for (int e = 0; e < 4; ++e) st[j][e] = st[j][e] * at + (kv[e] * fk) * dv;
        }
        if (p.state_all) {
          CROCINFER_GLOBAL float* dstp = p.state_all + static_cast<size_t>(t0 + t) * p.Hv * kD * kD + (srow - p.state);
#pragma unroll
          for (int j = 0; j < NQ; ++j)
            CROCINFER_G4(dstp + (kl + LPC * j) * 4) = sycl::float4(st[j][0], st[j][1], st[j][2], st[j][3]);
        }
      }
      if (l < kHpk * kCh && l % kCh < n) {
        const int hh = l / kCh, t = l % kCh;
        float acc = 0.f;
        for (int c = 0; c < VC; ++c) {
          const float o = sm[S::OO + t * NCOL + hh * VC + c];
          acc += o * o;
        }
        p.ss_ws[(static_cast<size_t>(t0 + t) * p.Hv + kh * kHpk + hh) * NS + s] = acc;
      }
      if (t0 + kCh < p.T) load_chunk(t0 + kCh);  // next chunk's inputs (prefill)
      slm_barrier(it);
      if (t0 == 0) stamp(7);
    }

    // ---- cross-group step: the last of the NS groups of this key head writes the q / k conv state
    // (every group has read it by then) and applies the gated RMSNorm to both value heads.
    // The state is stored afterwards so that the release fence does not wait for it.
    if (p.dbg != 9 && p.dbg != 2) {
      write_conv(l, kh, v0, 2 * kD / 8, NG);  // own value channels
      stamp(8);
      const bool last = last_arriver(it, (uint32_t*)(p.ctr + static_cast<size_t>(kh) * kCtrStride), static_cast<uint32_t>(NS));
      stamp(9);
      if (last) {
        write_conv(l, kh, v0, 0, 2 * kD / 8);
        const float w = bf16_to_float(p.norm_w[l]);  // lane = column 0..127
        // blocks of 4 tokens x both heads: every load of a block is issued before any use
        for (int tb = 0; tb < p.T && p.dbg != 12; tb += 4) {
          float ss[8], o[8], zz[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int t = tb + e / kHpk, h = kh * kHpk + e % kHpk;
            ss[e] = 0.f, o[e] = 0.f, zz[e] = 0.f;
            if (t < p.T) {
              o[e] = p.o_ws[(static_cast<size_t>(t) * p.Hv + h) * kD + l];
              zz[e] = bf16_to_float(p.z[static_cast<size_t>(t) * p.ld_z + h * kD + l]);
              const CROCINFER_GLOBAL float* sp = p.ss_ws + (static_cast<size_t>(t) * p.Hv + h) * NSC;
#pragma unroll
              for (int q = 0; q < NSC; ++q) ss[e] += sp[q];
            }
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int t = tb + e / kHpk, h = kh * kHpk + e % kHpk;
            if (t < p.T) {
              const float rstd = sycl::rsqrt(ss[e] / kD + p.eps);
              const float y = rbf(w * rbf(o[e] * rstd)) * fast_sigmoid(zz[e]);
              p.out[static_cast<size_t>(t) * p.ld_out + h * kD + l] = float_to_bf16(y);
            }
          }
        }
      }
    }
    stamp(10);
    if (p.dbg == 14) return;
#pragma unroll
    for (int j = 0; j < NQ; ++j)
      CROCINFER_G4(srow + (kl + LPC * j) * 4) = sycl::float4(st[j][0], st[j][1], st[j][2], st[j][3]);
  }
};

template <int NCOL>
sycl::event launch(sycl::queue& q, const GdnParams& gp) {
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(Slm<NCOL>::SIZE), cg);
    sycl::local_accessor<sycl::uint4, 1> hist(sycl::range<1>(3 * ((256 + NCOL) / 8)), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(gp.Hk) * gp.NS * kWg, kWg), GdnKernel<NCOL>{gp, slm, hist});
  });
}

size_t counter_words(const GdnShape& s) { return static_cast<size_t>(s.Hk) * kCtrStride; }

}  // namespace

int gdn_channels(const GdnShape& s) { return 2 * s.Hk * kD + s.Hv * kD; }

bool gdn_supported(const GdnShape& s) {
  return s.T >= 1 && s.Hk >= 1 && s.Hv == kHpk * s.Hk && (s.NS == 2 || s.NS == 4 || s.NS == 8 || s.NS == 16);
}

size_t gdn_counter_bytes(const GdnShape& s) { return counter_words(s) * sizeof(uint32_t); }

size_t gdn_workspace_bytes(const GdnShape& s) {
  size_t b = (static_cast<size_t>(s.T) * s.Hv * kD + static_cast<size_t>(s.T) * s.Hv * s.NS) * sizeof(float);
  if (s.T > 8) b = std::max(b, gdn_chunk::workspace_bytes(s));  // prefill takes the chunked path
  return gdn_counter_bytes(s) + b;
}

sycl::event gdn_forward(sycl::queue& q, const GdnShape& s, const GdnArgs& a) {
  if (gdn_chunk::usable(s, a))
    return gdn_chunk::forward(q, s, a, static_cast<char*>(a.workspace) + gdn_counter_bytes(s));
  GdnParams gp{};
  gp.qkv = G(a.qkv), gp.z = G(a.z), gp.a = G(a.a), gp.b = G(a.b);
  gp.conv_w = G(a.conv_w), gp.A_log = G(a.A_log), gp.dt_bias = G(a.dt_bias), gp.norm_w = G(a.norm_w);
  gp.conv_state = G(a.conv_state), gp.state = G(a.state), gp.out = G(a.out);
  gp.state_all = G(a.state_all), gp.conv_state_all = G(a.conv_state_all);
  gp.ctr = G(static_cast<uint32_t*>(a.workspace));
  float* ws = reinterpret_cast<float*>(static_cast<char*>(a.workspace) + gdn_counter_bytes(s));
  gp.o_ws = G(ws);
  gp.ss_ws = G(ws + static_cast<size_t>(s.T) * s.Hv * kD);
  gp.ld_qkv = a.ld_qkv, gp.ld_z = a.ld_z, gp.ld_a = a.ld_a, gp.ld_b = a.ld_b, gp.ld_out = a.ld_out;
  gp.T = s.T, gp.Hk = s.Hk, gp.Hv = s.Hv, gp.NS = s.NS, gp.C = gdn_channels(s);
  gp.eps = s.eps;
  gp.ts = G(a.debug_ts);
  if (const char* e = std::getenv("CROCINFER_GDN_DBG")) gp.dbg = std::atoi(e);
  switch (s.NS) {
    case 2: return launch<128>(q, gp);
    case 4: return launch<64>(q, gp);
    case 8: return launch<32>(q, gp);
    default: return launch<16>(q, gp);
  }
}

}  // namespace crocinfer

namespace crocinfer {

// ---- decode path (T = 1..8: decode and speculative verify) -------------------------------------
namespace {

struct DecWs {  // float offsets in the decode workspace, every array per token
  int T, Hk, Hv;
  int qn(int t) const { return t * Hk * kD; }                    // [T][Hk][128] q * rq / sqrt(128)
  int kn(int t) const { return T * Hk * kD + t * Hk * kD; }      // [T][Hk][128] k * rk
  int vv(int t) const { return 2 * T * Hk * kD + t * Hv * kD; }  // [T][Hv][128] v
  int hp(int t) const { return 2 * T * Hk * kD + T * Hv * kD + t * Hv * 4; }  // [T][Hv][4]: e^g, beta, k.q
  int oo(int t) const { return 2 * T * Hk * kD + T * Hv * (kD + 4) + t * Hv * kD; }  // [T][Hv][128] o (bf16-rounded)
  int size() const { return 2 * T * Hk * kD + T * Hv * (2 * kD + 4); }
};

}  // namespace

size_t gdn_decode_workspace_bytes(const GdnShape& s) { return DecWs{s.T, s.Hk, s.Hv}.size() * sizeof(float); }

sycl::event gdn_decode(sycl::queue& q, const GdnShape& s, const GdnArgs& a, int lpc) {
  const DecWs W{s.T, s.Hk, s.Hv};
  const int C = gdn_channels(s), Hk = s.Hk, Hv = s.Hv, T = s.T;
  float* ws = static_cast<float*>(a.workspace);
  // ---- prep ----
  {
    const auto* qkv = G(a.qkv);
    const auto* cw = G(a.conv_w);
    auto* cs = G(a.conv_state);
    auto* call = G(a.conv_state_all);
    const auto* av = G(a.a);
    const auto* bv = G(a.b);
    const auto* alog = G(a.A_log);
    const auto* dtb = G(a.dt_bias);
    auto* w = G(ws);
    const int ldq = a.ld_qkv, lda = a.ld_a, ldb = a.ld_b;
    q.submit([&](sycl::handler& cg) {
      sycl::local_accessor<float, 1> sm(sycl::range<1>(2 * kD + 64), cg);
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(Hk) * 512, 512), [=](sycl::nd_item<1> it)
                                                                                  [[sycl::reqd_sub_group_size(16)]] {
        const int kh = it.get_group(0), l = it.get_local_id(0);
        // channel: q (kh*128 + l), k (Hk*128 + kh*128 + l-128), v of heads 2kh, 2kh+1
        const int ch = l < kD ? kh * kD + l
                       : l < 2 * kD ? Hk * kD + kh * kD + (l - kD)
                                    : 2 * Hk * kD + kh * 2 * kD + (l - 2 * kD);
        // rolling window of this channel's last three inputs (bf16 bits)
        uint16_t u0 = cs[ch], u1 = cs[C + ch], u2 = cs[2 * C + ch];
        const float w0 = bf16_to_float(cw[ch * 4]), w1 = bf16_to_float(cw[ch * 4 + 1]),
                    w2 = bf16_to_float(cw[ch * 4 + 2]), w3 = bf16_to_float(cw[ch * 4 + 3]);
        const int bh = kh * 2 + (l & 1);
        float al = 0.f, dt = 0.f;
        if (l >= 2 * kD && l < 2 * kD + 2) al = bf16_to_float(alog[bh]), dt = bf16_to_float(dtb[bh]);
        const int sg = l / 16, ln = l % 16;
        for (int t = 0; t < T; ++t) {
          const uint16_t xin = qkv[static_cast<size_t>(t) * ldq + ch];
          const float y = rbf(w0 * bf16_to_float(u0) + w1 * bf16_to_float(u1) + w2 * bf16_to_float(u2) +
                              w3 * bf16_to_float(xin));
          const float yv = rbf(y * fast_sigmoid(y));
          u0 = u1, u1 = u2, u2 = xin;
          if (call && t + 1 < T) {  // conv state after token t (the last one is the live state)
            CROCINFER_GLOBAL uint16_t* c = call + static_cast<size_t>(t) * 3 * C + ch;
            c[0] = u0, c[C] = u1, c[2 * C] = u2;
          }
          if (l < 2 * kD) sm[l] = yv;
          else w[W.vv(t) + (kh * 2) * kD + (l - 2 * kD)] = yv;
          it.barrier(sycl::access::fence_space::local_space);
          // sub-groups 0..7: |q|^2 partials, 8..15: |k|^2 partials, 16..23: k.q partials
          if (sg < 24) {
            const int part = sg % 8, kind = sg / 8;
            const int i = part * 16 + ln;
            const float a0 = kind == 1 ? sm[kD + i] : sm[i];
            const float b0 = kind == 0 ? sm[i] : sm[kD + i];
            const float sum = sycl::reduce_over_group(it.get_sub_group(), a0 * b0, sycl::plus<float>());
            if (ln == 0) sm[2 * kD + sg] = sum;
          }
          it.barrier(sycl::access::fence_space::local_space);
          float qq = 0.f, kk = 0.f, kq = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) qq += sm[2 * kD + i], kk += sm[2 * kD + 8 + i], kq += sm[2 * kD + 16 + i];
          const float rq = sycl::rsqrt(qq + 1e-6f) * (1.0f / sycl::sqrt(static_cast<float>(kD)));
          const float rk = sycl::rsqrt(kk + 1e-6f);
          if (l < kD) w[W.qn(t) + kh * kD + l] = sm[l] * rq;
          else if (l < 2 * kD) w[W.kn(t) + kh * kD + (l - kD)] = sm[l] * rk;
          else if (l < 2 * kD + 2) {
            const float ga = bf16_to_float(av[static_cast<size_t>(t) * lda + bh]);
            const float bb = bf16_to_float(bv[static_cast<size_t>(t) * ldb + bh]);
            const float x = ga + dt;
            const float sp = x > 20.f ? x : sycl::log1p(sycl::native::exp(x));
            const float g = -sycl::native::exp(al) * sp;
            w[W.hp(t) + bh * 4 + 0] = sycl::native::exp(g);
            w[W.hp(t) + bh * 4 + 1] = rbf(fast_sigmoid(bb));
            w[W.hp(t) + bh * 4 + 2] = kq * rq * rk;
          }
          it.barrier(sycl::access::fence_space::local_space);  // sm is reused by the next token
        }
        cs[ch] = u0;
        cs[C + ch] = u1;
        cs[2 * C + ch] = u2;
      });
    });
  }
  // ---- state ----
  {
    auto* st = G(a.state);
    auto* sall = G(a.state_all);
    auto* w = G(ws);
    const size_t snap = static_cast<size_t>(Hv) * kD * kD;
    auto run = [&](auto LPCc) {
      constexpr int LPC = decltype(LPCc)::value;
      constexpr int NQ = kD / 4 / LPC;  // float4 per lane
      constexpr int WG = 256;
      const size_t lanes = static_cast<size_t>(Hv) * kD * LPC;
      return q.parallel_for(sycl::nd_range<1>(lanes, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int gl = it.get_global_id(0);
        const int colg = gl / LPC, kl = gl % LPC;  // colg = h * 128 + v
        const int h = colg / kD, kh = h / 2;
        CROCINFER_GLOBAL float* row = st + static_cast<size_t>(colg) * kD;
        sycl::float4 sv[NQ];
#pragma unroll
        for (int j = 0; j < NQ; ++j) sv[j] = CROCINFER_CG4(row + (kl + LPC * j) * 4);
        auto sgp = it.get_sub_group();
        for (int t = 0; t < T; ++t) {
          sycl::float4 kv[NQ], qv[NQ];
#pragma unroll
          for (int j = 0; j < NQ; ++j) {
            const int k = (kl + LPC * j) * 4;
            kv[j] = CROCINFER_CG4(w + W.kn(t) + kh * kD + k);
            qv[j] = CROCINFER_CG4(w + W.qn(t) + kh * kD + k);
          }
          const float eg = w[W.hp(t) + h * 4], beta = w[W.hp(t) + h * 4 + 1], kq = w[W.hp(t) + h * 4 + 2];
          const float vt = w[W.vv(t) + colg];
          float pa = 0.f, qa = 0.f;
#pragma unroll
          for (int j = 0; j < NQ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) pa += sv[j][e] * kv[j][e], qa += sv[j][e] * qv[j][e];
#pragma unroll
          for (int x = 1; x < LPC; x <<= 1) {
            pa += sycl::permute_group_by_xor(sgp, pa, x);
            qa += sycl::permute_group_by_xor(sgp, qa, x);
          }
          const float d = beta * (vt - eg * pa);
          const float o = eg * qa + kq * d;
          if (kl == 0) w[W.oo(t) + colg] = rbf(o);
#pragma unroll
          for (int j = 0; j < NQ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) sv[j][e] = sv[j][e] * eg + kv[j][e] * d;
          if (sall && t + 1 < T) {  // state after token t (the last one is the live state)
            CROCINFER_GLOBAL float* srow = sall + t * snap + static_cast<size_t>(colg) * kD;
#pragma unroll
            for (int j = 0; j < NQ; ++j) CROCINFER_G4(srow + (kl + LPC * j) * 4) = sv[j];
          }
        }
#pragma unroll
        for (int j = 0; j < NQ; ++j) CROCINFER_G4(row + (kl + LPC * j) * 4) = sv[j];
      });
    };
    switch (lpc) {
      case 4: run(std::integral_constant<int, 4>{}); break;
      case 16: run(std::integral_constant<int, 16>{}); break;
      default: run(std::integral_constant<int, 8>{}); break;
    }
  }
  // ---- norm ----
  const auto* z = G(a.z);
  const auto* nw = G(a.norm_w);
  auto* out = G(a.out);
  const auto* w = G(static_cast<const float*>(ws));
  const int ld_z = a.ld_z, ld_out = a.ld_out;
  const float eps = s.eps;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * Hv * kD, kD), [=](sycl::nd_item<1> it)
                                                                                    [[sycl::reqd_sub_group_size(16)]] {
    const int grp = it.get_group(0), l = it.get_local_id(0);
    const int t = grp / Hv, h = grp % Hv;
    const float o = w[W.oo(t) + h * kD + l];
    const float zz = bf16_to_float(z[static_cast<size_t>(t) * ld_z + h * kD + l]);
    const float ss = sycl::reduce_over_group(it.get_group(), o * o, sycl::plus<float>());
    const float rstd = sycl::rsqrt(ss / kD + eps);
    const float y = rbf(bf16_to_float(nw[l]) * rbf(o * rstd)) * fast_sigmoid(zz);
    out[static_cast<size_t>(t) * ld_out + h * kD + l] = float_to_bf16(y);
  });
}

}  // namespace crocinfer

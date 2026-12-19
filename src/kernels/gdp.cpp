// SPDX-License-Identifier: Apache-2.0
// GDP decode / speculative verify (T = 1..8), see include/crocinfer/gdp.h.
//
// One work-group of 512 lanes per head; lane l owns state column v = l / 8 (of 64) and the k quads
// kl + 8 j (kl = l % 8, j < 4), so each state load / store is 16 bytes and the 8 lanes of a column
// read 128-byte runs. The state is read at the start (in flight during the prep) and written once.
//   conv    T x 88 tasks of 8 channels (q 16, k 48, v 24 groups per token) spread over the 512
//           lanes, one or two per lane: conv + silu of one token, raw values to SLM. Every load of
//           the kernel (state, conv rows and taps, a / bl, gate / o_norm) is issued up front: the
//           step is latency-bound, and a lane that did 32 channels took ~3 us to get through them
//   scalars sub-group t < T: the four squared norms of token t and the six dots k_i.k_j, k_j.q of
//           the raw vectors (sub-group sums), g, beta_j
//   state   per token, with S the state before the token, P_j = e^g S k_j and Q = e^g S q (one
//           4-value reduction over the column's 8 lanes; the l2 factors applied as scalars):
//             d_0 = b_0 (v_0 - P_0)
//             d_1 = b_1 (v_1 - P_1 - (k_0.k_1) d_0)
//             d_2 = b_2 (v_2 - P_2 - (k_0.k_2) d_0 - (k_1.k_2) d_1)
//             o   = Q + sum_j (k_j.q) d_j,      S = e^g S + sum_j d_j k_j^T
//           which is the reference's three sequential steps (S = e^g S; S += b_j (v_j - S k_j) k_j^T)
//           unrolled exactly
//   norm    sub-group 16 + t: z = o silu(gate), y = z rsqrt(mean z^2 + eps) o_norm
// The work-group is the only reader and writer of its head's state and conv channels, so the conv
// state is updated in place after the first barrier; no cross-group step and no workspace.
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "crocinfer/gdp.h"
#include "gdp_common.h"
#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;
using namespace gdp;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 512;
constexpr int kTm = kGdpMaxDecodeT;
constexpr int kGroups = kHeadCh / 8;  // 88 conv tasks per token

struct GdpDecParams {
  const CROCINFER_GLOBAL uint16_t* qkv;
  const CROCINFER_GLOBAL uint16_t* gate;
  const CROCINFER_GLOBAL uint16_t* a;
  const CROCINFER_GLOBAL uint16_t* bl;
  const CROCINFER_GLOBAL uint16_t* conv_w;
  const CROCINFER_GLOBAL uint16_t* A_log;
  const CROCINFER_GLOBAL uint16_t* dt_bias;
  const CROCINFER_GLOBAL uint16_t* o_norm;
  CROCINFER_GLOBAL float* state;
  CROCINFER_GLOBAL uint16_t* conv_state;
  CROCINFER_GLOBAL uint16_t* y;
  CROCINFER_GLOBAL float* state_all;
  CROCINFER_GLOBAL uint16_t* conv_state_all;
  int ld_qkv, ld_gate, ld_a, ld_bl, ld_y;
  int T, H, C;
  float eps;
};

// SLM in floats
constexpr int kQN = 0;                      // [8][128] raw q (conv + silu)
constexpr int kKN = kQN + kTm * kDk;        // [8][3][128] raw k
constexpr int kVV = kKN + kTm * kN * kDk;   // [8][3][64] v
constexpr int kSC = kVV + kTm * kN * kDv;   // [8][16] per token, see the scalars step
constexpr int kOO = kSC + kTm * 16;         // [8][64] o
constexpr int kSlm = kOO + kTm * kDv;
// kSC entries
constexpr int kEg = 0, kBeta = 1, kKK = 4, kKQ = 7, kRQ = 10, kRK = 11;

struct GdpDecodeKernel {
  GdpDecParams p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  // conv task (token t, channel group gi of the head): global channel and SLM destination
  inline void task(int k, int h, int& t, int& ch, int& dst) const {
    t = k / kGroups;
    const int gi = k % kGroups;
    if (gi < kDk / 8) {
      ch = q_ch(p.H, h) + gi * 8, dst = kQN + t * kDk + gi * 8;
    } else if (gi < (kDk + kN * kDk) / 8) {
      ch = k_ch(p.H, h, 0) + (gi - 16) * 8, dst = kKN + t * kN * kDk + (gi - 16) * 8;
    } else {
      ch = v_ch(p.H, h, 0) + (gi - 64) * 8, dst = kVV + t * kN * kDv + (gi - 64) * 8;
    }
  }
  // one input row of 8 channels: tau < 0 reads the conv state (one load from a selected address)
  inline sycl::uint4 row(int tau, int ch) const {
    const CROCINFER_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + ch
                                             : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + ch;
    return ld16(ptr);
  }
  inline void put_conv(CROCINFER_GLOBAL uint16_t* dst, int ch, const sycl::uint4* xr) const {  // rows t-2 .. t
#pragma unroll
    for (int j = 0; j < 3; ++j) CROCINFER_GU4(dst + static_cast<size_t>(j) * p.C + ch) = xr[1 + j];
  }

  void operator()(sycl::nd_item<1> it) const {
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    const int sg = static_cast<int>(sgp.get_group_linear_id()), ln = static_cast<int>(sgp.get_local_linear_id());
    const int h = static_cast<int>(it.get_group(0));
    const int T = p.T;

    // ---- every load up front: state slice, conv tasks, scalars, norm inputs -------------------------
    const int c = l >> 3, kl = l & 7;
    CROCINFER_GLOBAL float* srow = p.state + (static_cast<size_t>(h) * kDv + c) * kDk;
    sycl::float4 st[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) st[j] = CROCINFER_CG4(srow + (kl + 8 * j) * 4);
    const int ntask = T * kGroups;
    int tt[2], ch[2], dst[2];
    sycl::uint4 xr[2][4], wr[2][4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {  // tasks l and l + 512; a missing one repeats task 0 (not stored)
      const int k = l + u * kWg;
      task(k < ntask ? k : 0, h, tt[u], ch[u], dst[u]);
#pragma unroll
      for (int r = 0; r < 4; ++r) xr[u][r] = row(tt[u] - 3 + r, ch[u]);
#pragma unroll
      for (int r = 0; r < 4; ++r) wr[u][r] = ld16(p.conv_w + static_cast<size_t>(ch[u]) * 4 + r * 8);
    }
    const int ts = sycl::min(sg, T - 1);  // scalar lanes: token sg (lane 0: a, lanes 1..3: bl_j)
    const float av = bf16_to_float(p.a[static_cast<size_t>(ts) * p.ld_a + h]);
    const float bv = bf16_to_float(p.bl[static_cast<size_t>(ts) * p.ld_bl + h * kN + sycl::clamp(ln - 1, 0, kN - 1)]);
    const float alog = bf16_to_float(p.A_log[h]), dtb = bf16_to_float(p.dt_bias[h]);
    const int tn = sycl::clamp(sg - 2 * kTm, 0, T - 1), cl = (ln & 7) * 8;  // norm lanes: token sg - 16
    const sycl::uint4 gz = ld16(p.gate + static_cast<size_t>(tn) * p.ld_gate + h * kDv + cl);
    const sycl::uint4 gw = ld16(p.o_norm + h * kDv + cl);

    // ---- conv + silu ----------------------------------------------------------------------------------
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (l + u * kWg < ntask) {
        float x[8];
        conv8(wr[u], xr[u][0], xr[u][1], xr[u][2], xr[u][3], x);
        CROCINFER_L4(sm + dst[u]) = sycl::float4(x[0], x[1], x[2], x[3]);
        CROCINFER_L4(sm + dst[u] + 4) = sycl::float4(x[4], x[5], x[6], x[7]);
        if (p.conv_state_all && tt[u] + 1 < T) put_conv(p.conv_state_all + static_cast<size_t>(tt[u]) * 3 * p.C, ch[u], xr[u]);
      }
    }
    slm_barrier(it);
#pragma unroll
    for (int u = 0; u < 2; ++u)  // every lane has read the old conv state: write the new one
      if (l + u * kWg < ntask && tt[u] == T - 1) put_conv(p.conv_state, ch[u], xr[u]);

    // ---- per-token scalars: sub-group t < T ---------------------------------------------------------------
    if (sg < T) {
      const int t = sg, pos = ln * 8;
      float x[4][8];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const CROCINFER_LOCAL float* src = sm + (v == 0 ? kQN + t * kDk : kKN + (t * kN + v - 1) * kDk) + pos;
        const sycl::float4 a0 = CROCINFER_CL4(src), a1 = CROCINFER_CL4(src + 4);
        x[v][0] = a0[0], x[v][1] = a0[1], x[v][2] = a0[2], x[v][3] = a0[3];
        x[v][4] = a1[0], x[v][5] = a1[1], x[v][6] = a1[2], x[v][7] = a1[3];
      }
      float s[10];  // |q|^2, |k_j|^2, k0.k1, k0.k2, k1.k2, k_j.q
#pragma unroll
      for (int i = 0; i < 10; ++i) s[i] = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float q = x[0][e], k0 = x[1][e], k1 = x[2][e], k2 = x[3][e];
        s[0] += q * q, s[1] += k0 * k0, s[2] += k1 * k1, s[3] += k2 * k2;
        s[4] += k0 * k1, s[5] += k0 * k2, s[6] += k1 * k2;
        s[7] += k0 * q, s[8] += k1 * q, s[9] += k2 * q;
      }
#pragma unroll
      for (int i = 0; i < 10; ++i)
#pragma unroll
        for (int m = 1; m < 16; m <<= 1) s[i] += sycl::permute_group_by_xor(sgp, s[i], m);
      const float rq = sycl::rsqrt(s[0] + 1e-6f) * 0.08838834764831845f;  // 128^-0.5
      const float rk0 = sycl::rsqrt(s[1] + 1e-6f), rk1 = sycl::rsqrt(s[2] + 1e-6f), rk2 = sycl::rsqrt(s[3] + 1e-6f);
      CROCINFER_LOCAL float* sc = sm + kSC + t * 16;
      if (ln == 0) {
        sc[kEg] = sycl::exp(log_decay(av, alog, dtb));
        sc[kKK] = s[4] * rk0 * rk1, sc[kKK + 1] = s[5] * rk0 * rk2, sc[kKK + 2] = s[6] * rk1 * rk2;
        sc[kKQ] = s[7] * rk0 * rq, sc[kKQ + 1] = s[8] * rk1 * rq, sc[kKQ + 2] = s[9] * rk2 * rq;
        sc[kRQ] = rq, sc[kRK] = rk0, sc[kRK + 1] = rk1, sc[kRK + 2] = rk2;
      } else if (ln <= kN) {
        sc[kBeta + ln - 1] = gdp::sigmoid(bv);
      }
    }
    slm_barrier(it);

    // ---- state: tokens in order -------------------------------------------------------------------------
    const size_t snap = static_cast<size_t>(p.H) * kDv * kDk;
    for (int t = 0; t < T; ++t) {
      const CROCINFER_LOCAL float* qn = sm + kQN + t * kDk;
      const CROCINFER_LOCAL float* kn = sm + kKN + t * kN * kDk;
      sycl::float4 k0[4], k1[4], k2[4], qv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int o = (kl + 8 * j) * 4;
        k0[j] = CROCINFER_CL4(kn + o), k1[j] = CROCINFER_CL4(kn + kDk + o), k2[j] = CROCINFER_CL4(kn + 2 * kDk + o);
        qv[j] = CROCINFER_CL4(qn + o);
      }
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, pq = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          p0 += st[j][e] * k0[j][e], p1 += st[j][e] * k1[j][e];
          p2 += st[j][e] * k2[j][e], pq += st[j][e] * qv[j][e];
        }
#pragma unroll
      for (int x = 1; x < 8; x <<= 1) {
        p0 += sycl::permute_group_by_xor(sgp, p0, x);
        p1 += sycl::permute_group_by_xor(sgp, p1, x);
        p2 += sycl::permute_group_by_xor(sgp, p2, x);
        pq += sycl::permute_group_by_xor(sgp, pq, x);
      }
      const CROCINFER_LOCAL float* sc = sm + kSC + t * 16;
      const float eg = sc[kEg], rk0 = sc[kRK], rk1 = sc[kRK + 1], rk2 = sc[kRK + 2];
      const CROCINFER_LOCAL float* vv = sm + kVV + t * kN * kDv + c;
      const float d0 = sc[kBeta] * (vv[0] - eg * rk0 * p0);
      const float d1 = sc[kBeta + 1] * (vv[kDv] - eg * rk1 * p1 - sc[kKK] * d0);
      const float d2 = sc[kBeta + 2] * (vv[2 * kDv] - eg * rk2 * p2 - sc[kKK + 1] * d0 - sc[kKK + 2] * d1);
      const float o = eg * sc[kRQ] * pq + sc[kKQ] * d0 + sc[kKQ + 1] * d1 + sc[kKQ + 2] * d2;
      if (kl == 0) sm[kOO + t * kDv + c] = o;
      const float e0 = d0 * rk0, e1 = d1 * rk1, e2 = d2 * rk2;  // the raw k carry the l2 factors here
#pragma unroll
      for (int j = 0; j < 4; ++j) st[j] = st[j] * eg + k0[j] * e0 + k1[j] * e1 + k2[j] * e2;
      if (p.state_all && t + 1 < T) {
        CROCINFER_GLOBAL float* d = p.state_all + t * snap + (static_cast<size_t>(h) * kDv + c) * kDk;
#pragma unroll
        for (int j = 0; j < 4; ++j) CROCINFER_G4(d + (kl + 8 * j) * 4) = st[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) CROCINFER_G4(srow + (kl + 8 * j) * 4) = st[j];
    slm_barrier(it);

    // ---- gated RMSNorm: sub-group 16 + t, lanes 0..7 take 8 columns each ------------------------------
    if (sg >= 2 * kTm && sg < 2 * kTm + T) {
      const int t = sg - 2 * kTm;
      const sycl::float4 o0 = CROCINFER_CL4(sm + kOO + t * kDv + cl), o1 = CROCINFER_CL4(sm + kOO + t * kDv + cl + 4);
      float g8[8], w8[8], z[8];
      unpack8(gz, g8);
      unpack8(gw, w8);
      const float ov[8] = {o0[0], o0[1], o0[2], o0[3], o1[0], o1[1], o1[2], o1[3]};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        z[e] = ov[e] * silu(g8[e]);
        ss += z[e] * z[e];
      }
#pragma unroll
      for (int m = 1; m < 8; m <<= 1) ss += sycl::permute_group_by_xor(sgp, ss, m);  // lanes 8..15 repeat 0..7
      const float r = sycl::rsqrt(ss * (1.0f / kDv) + p.eps);
      if (ln < 8)
        CROCINFER_GU4(p.y + static_cast<size_t>(t) * p.ld_y + h * kDv + cl) =
            sycl::uint4(pack2(z[0] * r * w8[0], z[1] * r * w8[1]), pack2(z[2] * r * w8[2], z[3] * r * w8[3]),
                        pack2(z[4] * r * w8[4], z[5] * r * w8[5]), pack2(z[6] * r * w8[6], z[7] * r * w8[7]));
    }
  }
};

}  // namespace

bool gdp_decode_supported(const GdpShape& s) { return s.T >= 1 && s.T <= kGdpMaxDecodeT && s.H >= 1; }

sycl::event gdp_decode(sycl::queue& q, const GdpShape& s, const GdpArgs& a) {
  GdpDecParams p{};
  p.qkv = G(a.qkv), p.gate = G(a.gate), p.a = G(a.a), p.bl = G(a.bl);
  p.conv_w = G(a.conv_w), p.A_log = G(a.A_log), p.dt_bias = G(a.dt_bias), p.o_norm = G(a.o_norm);
  p.state = G(a.state), p.conv_state = G(a.conv_state), p.y = G(a.y);
  p.state_all = G(a.state_all), p.conv_state_all = G(a.conv_state_all);
  p.ld_qkv = a.ld_qkv, p.ld_gate = a.ld_gate, p.ld_a = a.ld_a, p.ld_bl = a.ld_bl, p.ld_y = a.ld_y;
  p.T = s.T, p.H = s.H, p.C = gdp_channels(s.H), p.eps = s.eps;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kSlm), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(s.H) * kWg, kWg), GdpDecodeKernel{p, slm});
  });
}

}  // namespace crocinfer

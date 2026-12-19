// SPDX-License-Identifier: Apache-2.0
// GDP decode / speculative verify (T = 1..8), see include/b70/gdp.h.
//
// One work-group of 512 lanes per head; lane l owns state column v = l / 8 (of 64) and the k quads
// kl + 8 j (kl = l % 8, j < 4), so each state load / store is 16 bytes and the 8 lanes of a column
// read 128-byte runs. The state is read at the start (in flight during the prep) and written once.
//   prep  sub-group t < T: the q, k_0, k_1, k_2 conv + silu of token t, lane = 8 positions of each
//         of the 4 vectors (32 channels, 16-byte loads), then 10 sub-group sums: the four squared
//         norms and the six dots k_i.k_j, k_j.q, so the Gram scalars need no SLM round
//         sub-group 8 + t: the 192 v channels of token t, g and beta_j
//         sub-group 16 + t: loads gate / o_norm for the norm (issued at the start)
//   state per token, with S the state before the token and P_j = e^g S k_j, Q = e^g S q (one
//         4-value reduction over the column's 8 lanes):
//           d_0 = b_0 (v_0 - P_0)
//           d_1 = b_1 (v_1 - P_1 - (k_0.k_1) d_0)
//           d_2 = b_2 (v_2 - P_2 - (k_0.k_2) d_0 - (k_1.k_2) d_1)
//           o   = Q + sum_j (k_j.q) d_j,      S = e^g S + sum_j d_j k_j^T
//         which is the reference's three sequential steps (S = e^g S; S += b_j (v_j - S k_j) k_j^T)
//         unrolled exactly
//   norm  sub-group 16 + t: z = o silu(gate), y = z rsqrt(mean z^2 + eps) o_norm
// The work-group is the only reader and writer of its head's state and conv channels, so the conv
// state is updated in place after one barrier; no cross-group step and no workspace.
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "b70/gdp.h"
#include "gdp_common.h"
#include "kcommon.h"

namespace b70 {
namespace {

using namespace kc;
using namespace gdp;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 512;
constexpr int kTm = kGdpMaxDecodeT;

struct GdpDecParams {
  const B70_GLOBAL uint16_t* qkv;
  const B70_GLOBAL uint16_t* gate;
  const B70_GLOBAL uint16_t* a;
  const B70_GLOBAL uint16_t* bl;
  const B70_GLOBAL uint16_t* conv_w;
  const B70_GLOBAL uint16_t* A_log;
  const B70_GLOBAL uint16_t* dt_bias;
  const B70_GLOBAL uint16_t* o_norm;
  B70_GLOBAL float* state;
  B70_GLOBAL uint16_t* conv_state;
  B70_GLOBAL uint16_t* y;
  B70_GLOBAL float* state_all;
  B70_GLOBAL uint16_t* conv_state_all;
  int ld_qkv, ld_gate, ld_a, ld_bl, ld_y;
  int T, H, C;
  float eps;
};

// SLM in floats
constexpr int kQN = 0;                      // [8][128] normalised q (times 128^-0.5)
constexpr int kKN = kQN + kTm * kDk;        // [8][3][128] normalised k
constexpr int kVV = kKN + kTm * kN * kDk;   // [8][3][64] v
constexpr int kSC = kVV + kTm * kN * kDv;   // [8][16]: e^g, b_0..2, k0k1, k0k2, k1k2, k0q, k1q, k2q
constexpr int kOO = kSC + kTm * 16;         // [8][64] o
constexpr int kSlm = kOO + kTm * kDv;

struct GdpDecodeKernel {
  GdpDecParams p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  // one input row of 8 channels: tau < 0 reads the conv state (one load from a selected address)
  inline sycl::uint4 row(int tau, int ch) const {
    const B70_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + ch
                                             : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + ch;
    return ld16(ptr);
  }
  // conv state after token t from the rows t-2 .. t of this lane's channels (xr[1..3])
  inline void put_conv(B70_GLOBAL uint16_t* dst, int ch, const sycl::uint4* xr) const {
#pragma unroll
    for (int j = 0; j < 3; ++j) B70_GU4(dst + static_cast<size_t>(j) * p.C + ch) = xr[1 + j];
  }
  inline void put_conv3(B70_GLOBAL uint16_t* dst, int ch, const sycl::uint4* r3) const {
#pragma unroll
    for (int j = 0; j < 3; ++j) B70_GU4(dst + static_cast<size_t>(j) * p.C + ch) = r3[j];
  }

  void operator()(sycl::nd_item<1> it) const {
    B70_LOCAL float* sm = (B70_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    const int sg = static_cast<int>(sgp.get_group_linear_id()), ln = static_cast<int>(sgp.get_local_linear_id());
    const int h = static_cast<int>(it.get_group(0));
    const int T = p.T, H = p.H;

    // ---- state slice: issued first, consumed after the prep ----------------------------------------
    const int c = l >> 3, kl = l & 7;
    B70_GLOBAL float* srow = p.state + (static_cast<size_t>(h) * kDv + c) * kDk;
    sycl::float4 st[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) st[j] = B70_CG4(srow + (kl + 8 * j) * 4);

    // ---- prep ---------------------------------------------------------------------------------------
    sycl::uint4 gz = {0, 0, 0, 0}, gw = {0, 0, 0, 0};  // norm lanes: gate and o_norm of 8 columns
    // the lanes of the last token keep their rows T-3 .. T-1: the new conv state, written once every
    // lane of the work-group has read the old one
    sycl::uint4 keep[4][3];
    int kch[4] = {0, 0, 0, 0}, nkeep = 0;
    if (sg < T) {  // q / k of token t = sg: lane ln takes positions 8 ln .. 8 ln + 7 of each vector
      const int t = sg, pos = ln * 8;
      int ch[4];
      ch[0] = q_ch(H, h) + pos;
#pragma unroll
      for (int j = 0; j < kN; ++j) ch[1 + j] = k_ch(H, h, j) + pos;
      sycl::uint4 wr[4][4], xr[4][4];
#pragma unroll
      for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int r = 0; r < 4; ++r) xr[v][r] = row(t - 3 + r, ch[v]);
#pragma unroll
      for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int r = 0; r < 4; ++r) wr[v][r] = ld16(p.conv_w + static_cast<size_t>(ch[v]) * 4 + r * 8);
      float x[4][8];
#pragma unroll
      for (int v = 0; v < 4; ++v) conv8(wr[v], xr[v][0], xr[v][1], xr[v][2], xr[v][3], x[v]);
      if (p.conv_state_all && t + 1 < T)
#pragma unroll
        for (int v = 0; v < 4; ++v) put_conv(p.conv_state_all + static_cast<size_t>(t) * 3 * p.C, ch[v], xr[v]);
      // sums: |q|^2, |k_j|^2, k0.k1, k0.k2, k1.k2, k_j.q
      float s[10];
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
      for (int i = 0; i < 10; ++i) s[i] = sycl::reduce_over_group(sgp, s[i], sycl::plus<float>());
      const float rq = sycl::rsqrt(s[0] + 1e-6f) * 0.08838834764831845f;  // 128^-0.5
      const float rk0 = sycl::rsqrt(s[1] + 1e-6f), rk1 = sycl::rsqrt(s[2] + 1e-6f), rk2 = sycl::rsqrt(s[3] + 1e-6f);
      const float f[4] = {rq, rk0, rk1, rk2};
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        B70_LOCAL float* dst = sm + (v == 0 ? kQN + t * kDk : kKN + (t * kN + v - 1) * kDk) + pos;
        B70_L4(dst) = sycl::float4(x[v][0], x[v][1], x[v][2], x[v][3]) * f[v];
        B70_L4(dst + 4) = sycl::float4(x[v][4], x[v][5], x[v][6], x[v][7]) * f[v];
      }
      if (ln == 0) {
        B70_LOCAL float* sc = sm + kSC + t * 16;
        sc[4] = s[4] * rk0 * rk1, sc[5] = s[5] * rk0 * rk2, sc[6] = s[6] * rk1 * rk2;
        sc[7] = s[7] * rk0 * rq, sc[8] = s[8] * rk1 * rq, sc[9] = s[9] * rk2 * rq;
      }
      if (t == T - 1) {
        nkeep = 4;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          kch[v] = ch[v];
#pragma unroll
          for (int j = 0; j < 3; ++j) keep[v][j] = xr[v][1 + j];
        }
      }
    } else if (sg >= kTm && sg < kTm + T) {  // v of token t: lane ln takes channel groups ln, ln + 16
      const int t = sg - kTm;
      const int g1 = sycl::min(ln + 16, kN * kDv / 8 - 1);  // lanes 8..15 repeat group 23 (not stored)
      const int ch0 = v_ch(H, h, 0) + ln * 8, ch1 = v_ch(H, h, 0) + g1 * 8;
      sycl::uint4 wr[2][4], xr[2][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) xr[0][r] = row(t - 3 + r, ch0), xr[1][r] = row(t - 3 + r, ch1);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        wr[0][r] = ld16(p.conv_w + static_cast<size_t>(ch0) * 4 + r * 8);
        wr[1][r] = ld16(p.conv_w + static_cast<size_t>(ch1) * 4 + r * 8);
      }
      // lane 8: g of token t; lanes 9..11: beta_j
      const int si = sycl::min(sycl::max(ln - 9, 0), kN - 1);
      const float av = bf16_to_float(p.a[static_cast<size_t>(t) * p.ld_a + h]);
      const float bv = bf16_to_float(p.bl[static_cast<size_t>(t) * p.ld_bl + h * kN + si]);
      const float al = bf16_to_float(p.A_log[h]), dt = bf16_to_float(p.dt_bias[h]);
      float x0[8], x1[8];
      conv8(wr[0], xr[0][0], xr[0][1], xr[0][2], xr[0][3], x0);
      conv8(wr[1], xr[1][0], xr[1][1], xr[1][2], xr[1][3], x1);
      const bool two = ln + 16 < kN * kDv / 8;
      B70_LOCAL float* vv = sm + kVV + t * kN * kDv;
      B70_L4(vv + ln * 8) = sycl::float4(x0[0], x0[1], x0[2], x0[3]);
      B70_L4(vv + ln * 8 + 4) = sycl::float4(x0[4], x0[5], x0[6], x0[7]);
      if (two) {
        B70_L4(vv + g1 * 8) = sycl::float4(x1[0], x1[1], x1[2], x1[3]);
        B70_L4(vv + g1 * 8 + 4) = sycl::float4(x1[4], x1[5], x1[6], x1[7]);
      }
      if (ln == 8) sm[kSC + t * 16] = sycl::exp(log_decay(av, al, dt));
      if (ln >= 9 && ln < 9 + kN) sm[kSC + t * 16 + 1 + si] = gdp::sigmoid(bv);
      if (p.conv_state_all && t + 1 < T) {
        B70_GLOBAL uint16_t* dst = p.conv_state_all + static_cast<size_t>(t) * 3 * p.C;
        put_conv(dst, ch0, xr[0]);
        if (two) put_conv(dst, ch1, xr[1]);
      }
      if (t == T - 1) {
        nkeep = two ? 2 : 1;
        kch[0] = ch0, kch[1] = ch1;
#pragma unroll
        for (int j = 0; j < 3; ++j) keep[0][j] = xr[0][1 + j], keep[1][j] = xr[1][1 + j];
      }
    } else if (sg >= 2 * kTm && sg < 2 * kTm + T && ln < 8) {  // norm lanes of token sg - 16
      const int t = sg - 2 * kTm;
      gz = ld16(p.gate + static_cast<size_t>(t) * p.ld_gate + h * kDv + ln * 8);
      gw = ld16(p.o_norm + h * kDv + ln * 8);
    }
    slm_barrier(it);
#pragma unroll
    for (int v = 0; v < 4; ++v)
      if (v < nkeep) put_conv3(p.conv_state, kch[v], keep[v]);

    // ---- state: tokens in order -------------------------------------------------------------------
    const size_t snap = static_cast<size_t>(H) * kDv * kDk;
    for (int t = 0; t < T; ++t) {
      const B70_LOCAL float* qn = sm + kQN + t * kDk;
      const B70_LOCAL float* kn = sm + kKN + t * kN * kDk;
      sycl::float4 k0[4], k1[4], k2[4], qv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int o = (kl + 8 * j) * 4;
        k0[j] = B70_CL4(kn + o), k1[j] = B70_CL4(kn + kDk + o), k2[j] = B70_CL4(kn + 2 * kDk + o);
        qv[j] = B70_CL4(qn + o);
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
      const B70_LOCAL float* sc = sm + kSC + t * 16;
      const float eg = sc[0];
      const B70_LOCAL float* vv = sm + kVV + t * kN * kDv + c;
      const float d0 = sc[1] * (vv[0] - eg * p0);
      const float d1 = sc[2] * (vv[kDv] - eg * p1 - sc[4] * d0);
      const float d2 = sc[3] * (vv[2 * kDv] - eg * p2 - sc[5] * d0 - sc[6] * d1);
      const float o = eg * pq + sc[7] * d0 + sc[8] * d1 + sc[9] * d2;
      if (kl == 0) sm[kOO + t * kDv + c] = o;
#pragma unroll
      for (int j = 0; j < 4; ++j) st[j] = st[j] * eg + k0[j] * d0 + k1[j] * d1 + k2[j] * d2;
      if (p.state_all && t + 1 < T) {
        B70_GLOBAL float* dst = p.state_all + t * snap + (static_cast<size_t>(h) * kDv + c) * kDk;
#pragma unroll
        for (int j = 0; j < 4; ++j) B70_G4(dst + (kl + 8 * j) * 4) = st[j];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) B70_G4(srow + (kl + 8 * j) * 4) = st[j];
    slm_barrier(it);

    // ---- gated RMSNorm: sub-group 16 + t, lanes 0..7 take 8 columns each ------------------------------
    if (sg >= 2 * kTm && sg < 2 * kTm + T) {
      const int t = sg - 2 * kTm;
      const int cl = sycl::min(ln, 7) * 8;
      const sycl::float4 o0 = B70_CL4(sm + kOO + t * kDv + cl), o1 = B70_CL4(sm + kOO + t * kDv + cl + 4);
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
      ss = sycl::reduce_over_group(sgp, ln < 8 ? ss : 0.f, sycl::plus<float>());
      const float r = sycl::rsqrt(ss * (1.0f / kDv) + p.eps);
      if (ln < 8)
        B70_GU4(p.y + static_cast<size_t>(t) * p.ld_y + h * kDv + cl) =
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

}  // namespace b70

// SPDX-License-Identifier: Apache-2.0
// Chunked gated delta rule for prefill: the math of include/crocinfer/gdn.h over chunks of 64 tokens.
//
// With cumulative log decays c_t inside a chunk (gamma_t = e^{c_t}), the state S0 before it, and
// q, k l2-normalised (q also / sqrt(128)), the recurrence S_t = e^{g_t} S_{t-1} + k_t d_t^T,
// d_t = beta_t (v_t - e^{g_t} S_{t-1}^T k_t), o_t = S_t^T q_t unrolls to
//   (I + L) D = B (V - Gamma K S0),   L[t][i] = beta_t e^{c_t - c_i} k_t.k_i   (i < t)
//   D = U - W S0,   U = (I + L)^-1 B V,   W = (I + L)^-1 B Gamma K
//   O = Gamma Q S0 + P D,   P[t][i] = e^{c_t - c_i} q_t.k_i   (i <= t)
//   S_64 = gamma_63 S0 + sum_i e^{c_63 - c_i} k_i d_i^T
// Every decay factor is e^{non-positive}: nothing overflows however strong the decay. Tokens past T
// in the last chunk are zero with g = beta = 0, so they change nothing.
//
// Three kernels, fp32 throughout; conv, silu, beta, o and the output are rounded to bf16 like the
// recurrent kernel and the reference:
//   intra : one work-group per (chunk, value head), all chunks at once: conv + silu of the chunk's
//           q / k / v channels, l2 factors, decays, the Gram matrices, P, and U / W by forward
//           substitution (one column per lane)
//   scan  : one work-group per (value head, 16 state columns), the chunks in order with the state
//           slice in registers: D, O (bf16-rounded, to o_ws), the state update
//   norm  : gated RMSNorm per (token, value head); the new conv state
//
// Workspace after the counters: o_ws [T][Hv][128] f32 | U, W [NC][Hv][64][128] f32 |
// P [NC][Hv][64][64] f32 | SC [NC][Hv][4][64] f32: gamma_t fq_t, e^{c_63 - c_t} fk_t, gamma_63 |
// QK [NC][Hk][2][64][128] bf16: conv outputs of q and k (zero past T).
#include "gdn_chunk.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "kcommon.h"

namespace crocinfer::gdn_chunk {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kD = 128;
constexpr int kC = 64;        // tokens per chunk
constexpr int kHpk = 2;       // value heads per key head
constexpr int kRow = kD + 8;  // bf16 SLM row pitch of the q / k / v tiles (16-byte skew per row)
constexpr int kVS = 16;       // state columns per scan work-group

struct Params {  // pointers carry the global qualifier in device code (see kcommon.h)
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
  CROCINFER_GLOBAL float* o_ws;
  CROCINFER_GLOBAL float* U;
  CROCINFER_GLOBAL float* W;
  CROCINFER_GLOBAL float* P;
  CROCINFER_GLOBAL float* SC;
  CROCINFER_GLOBAL uint16_t* QK;
  int ld_qkv, ld_z, ld_a, ld_b, ld_out;
  int T, Hk, Hv, C, NC;
  float eps;
};

struct Layout {
  size_t o, u, w, p, sc, qk, total;  // byte offsets after the counters
};

size_t al(size_t b) { return (b + 255) & ~size_t(255); }

Layout layout(const GdnShape& s) {
  const size_t NC = (static_cast<size_t>(s.T) + kC - 1) / kC;
  Layout L{};
  L.o = 0;
  L.u = al(L.o + static_cast<size_t>(s.T) * s.Hv * kD * 4);
  L.w = al(L.u + NC * s.Hv * kC * kD * 4);
  L.p = al(L.w + NC * s.Hv * kC * kD * 4);
  L.sc = al(L.p + NC * s.Hv * kC * kC * 4);
  L.qk = al(L.sc + NC * s.Hv * 4 * kC * 4);
  L.total = al(L.qk + NC * s.Hk * 2 * kC * kD * 2);
  return L;
}

// float_to_bf16 without a branch (the same bits): the NaN case as a select, so that unrolled
// conversions do not become divergent control flow
inline uint32_t bf16_bits(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  const uint32_t nan = (u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u);
  return (u & 0x7F800000u) == 0x7F800000u ? nan : r;
}
inline float rbf_s(float v) { return sycl::bit_cast<float>(bf16_bits(v) << 16); }
inline uint32_t pack2(float lo, float hi) { return bf16_bits(lo) | (bf16_bits(hi) << 16); }

// ---- intra: one work-group of 256 lanes per (chunk, value head) ---------------------------------
// SLM in floats: the q / k / v tiles (bf16, kRow pitch); L^T goes over the q tile once the Gram
// matrices are formed; then per-token vectors.
constexpr int kTileF = kC * kRow / 2;  // floats per bf16 tile
constexpr int kVecF = 3 * kTileF;
constexpr int kIntraSlm = kVecF + 6 * kC;
static_assert(kC * kC <= kTileF, "L^T must fit over the q tile");
constexpr int kIntraWg = 256;

struct IntraKernel {
  Params p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  void operator()(sycl::nd_item<1> it) const {
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    CROCINFER_LOCAL uint16_t* xs = (CROCINFER_LOCAL uint16_t*)sm;  // [3][64][kRow] q, k, v
    CROCINFER_LOCAL float* Lt = sm;                          // [64 i][64 t] = L[t][i], over the q tile
    CROCINFER_LOCAL float* gv = sm + kVecF;                  // g_t
    CROCINFER_LOCAL float* bv = gv + kC;                     // beta_t
    CROCINFER_LOCAL float* cv = bv + kC;                     // c_t
    CROCINFER_LOCAL float* fq = cv + kC;                     // q factor (l2, 1 / sqrt(128))
    CROCINFER_LOCAL float* fk = fq + kC;                     // k factor
    CROCINFER_LOCAL float* gm = fk + kC;                     // gamma_t
    const int l = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int c = wg / p.Hv, h = wg % p.Hv, kh = h / kHpk;
    const int t0 = c * kC, n = sycl::min(kC, p.T - t0);
    const size_t ch = static_cast<size_t>(c) * p.Hv + h;

    // ---- conv + silu: lane = (channel group of 8, part of 13 tokens); q, k, v channel groups 48
    if (l < 48 * 5) {
      const int gi = l % 48, part = l / 48;
      const int tile = gi / 16, col = (gi % 16) * 8;
      const int cg = tile == 0 ? kh * kD + col : tile == 1 ? p.Hk * kD + kh * kD + col : 2 * p.Hk * kD + h * kD + col;
      const int ta = part * 13;
      sycl::uint4 wr[4], xr[16];
#pragma unroll
      for (int r = 0; r < 4; ++r) wr[r] = ld16(p.conv_w + static_cast<size_t>(cg) * 4 + r * 8);
#pragma unroll
      for (int r = 0; r < 16; ++r) {  // rows ta - 3 .. ta + 12; past T re-read row T - 1 (outputs zeroed)
        const int tau = sycl::min(t0 + ta - 3 + r, p.T - 1);
        const CROCINFER_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + cg
                                                 : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + cg;
        xr[r] = ld16(ptr);
      }
      CROCINFER_LOCAL uint16_t* dst = xs + tile * kC * kRow + col;
      CROCINFER_GLOBAL uint16_t* gdst = p.QK + ((static_cast<size_t>(c) * p.Hk + kh) * 2 + tile) * kC * kD + col;
      const bool to_global = tile < 2 && h % kHpk == 0;  // one of the two value heads stores q / k
#pragma unroll
      for (int j = 0; j < 13; ++j) {
        const int tt = ta + j;
        if (tt < kC) {
          float x[4][8], y8[8];
#pragma unroll
          for (int r = 0; r < 4; ++r) unpack8(xr[j + r], x[r]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const uint32_t w01 = wr[e / 2][(e % 2) * 2], w23 = wr[e / 2][(e % 2) * 2 + 1];
            const float y = rbf_s(bf16_lo(w01) * x[0][e] + bf16_hi(w01) * x[1][e] + bf16_lo(w23) * x[2][e] +
                                bf16_hi(w23) * x[3][e]);
            y8[e] = tt < n ? y * fast_sigmoid(y) : 0.f;
          }
          const sycl::uint4 pk(pack2(y8[0], y8[1]), pack2(y8[2], y8[3]), pack2(y8[4], y8[5]), pack2(y8[6], y8[7]));
          *reinterpret_cast<CROCINFER_LOCAL sycl::uint4*>(dst + tt * kRow) = pk;
          if (to_global) CROCINFER_GU4(gdst + tt * kD) = pk;
        }
      }
    }
    if (l < kC) {  // g, beta of token l (zero past T)
      float g = 0.f, beta = 0.f;
      if (l < n) {
        const float A = -sycl::native::exp(bf16_to_float(p.A_log[h]));
        const float x = bf16_to_float(p.a[static_cast<size_t>(t0 + l) * p.ld_a + h]) + bf16_to_float(p.dt_bias[h]);
        const float sp = x > 20.f ? x : sycl::log1p(sycl::native::exp(x));  // F.softplus, threshold 20
        g = A * sp;
        beta = rbf_s(fast_sigmoid(bf16_to_float(p.b[static_cast<size_t>(t0 + l) * p.ld_b + h])));
      }
      gv[l] = g;
      bv[l] = beta;
    }
    slm_barrier(it);

    // ---- l2 factors (two lanes per vector: q rows 0..63, then k rows), cumulative decays --------
    {
      const int vi = l / 2, half = l % 2;
      const CROCINFER_LOCAL uint16_t* row = xs + vi * kRow + half * 64;  // the k tile follows the q tile
      float acc = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float f[8];
        unpack8(*reinterpret_cast<const CROCINFER_LOCAL sycl::uint4*>(row + e * 8), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += f[i] * f[i];
      }
      acc += sycl::permute_group_by_xor(it.get_sub_group(), acc, 1);
      if (half == 0) {
        const float r = sycl::rsqrt(acc + 1e-6f);
        if (vi < kC)
          fq[vi] = r * (1.0f / sycl::sqrt(static_cast<float>(kD)));
        else
          fk[vi - kC] = r;
      }
    }
    if (l < kC) {
      float cs = 0.f;
      for (int j = 0; j <= l; ++j) cs += gv[j];
      cv[l] = cs;
      gm[l] = sycl::native::exp(cs);
    }
    slm_barrier(it);

    // ---- Gram matrices on 4 x 4 blocks: k_t.k_i and q_t.k_i (raw vectors) --------------------------
    const int bt = l / 16, bi = l % 16;
    float gk[16], gq[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) gk[e] = 0.f, gq[e] = 0.f;
    if (bi <= bt) {
      const CROCINFER_LOCAL uint16_t* qt = xs + 4 * bt * kRow;
      const CROCINFER_LOCAL uint16_t* kt = xs + kC * kRow + 4 * bt * kRow;
      const CROCINFER_LOCAL uint16_t* ki = xs + kC * kRow + 4 * bi * kRow;
#pragma unroll 2
      for (int s = 0; s < 32; ++s) {
        const int e = ((s + bi) & 31) * 4;  // rotated per lane: no SLM bank conflicts
        float aq[4][4], ak[4][4], bk[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const sycl::uint2 vq = *reinterpret_cast<const CROCINFER_LOCAL sycl::uint2*>(qt + r * kRow + e);
          const sycl::uint2 vk = *reinterpret_cast<const CROCINFER_LOCAL sycl::uint2*>(kt + r * kRow + e);
          const sycl::uint2 vi = *reinterpret_cast<const CROCINFER_LOCAL sycl::uint2*>(ki + r * kRow + e);
          aq[r][0] = bf16_lo(vq[0]), aq[r][1] = bf16_hi(vq[0]), aq[r][2] = bf16_lo(vq[1]), aq[r][3] = bf16_hi(vq[1]);
          ak[r][0] = bf16_lo(vk[0]), ak[r][1] = bf16_hi(vk[0]), ak[r][2] = bf16_lo(vk[1]), ak[r][3] = bf16_hi(vk[1]);
          bk[r][0] = bf16_lo(vi[0]), bk[r][1] = bf16_hi(vi[0]), bk[r][2] = bf16_lo(vi[1]), bk[r][3] = bf16_hi(vi[1]);
        }
#pragma unroll
        for (int rt = 0; rt < 4; ++rt)
#pragma unroll
          for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
              gk[rt * 4 + ri] += ak[rt][x] * bk[ri][x];
              gq[rt * 4 + ri] += aq[rt][x] * bk[ri][x];
            }
      }
    }
    slm_barrier(it);  // the q tile is dead from here: L^T goes over it

    {  // P (zero above the diagonal) to global, L^T to SLM
      CROCINFER_GLOBAL float* Pg = p.P + ch * kC * kC;
#pragma unroll
      for (int rt = 0; rt < 4; ++rt) {
        const int t = 4 * bt + rt;
        float pv[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
          const int i = 4 * bi + ri;
          pv[ri] = 0.f;
          if (i <= t) {
            const float dec = sycl::native::exp(cv[t] - cv[i]);
            pv[ri] = dec * fq[t] * fk[i] * gq[rt * 4 + ri];
            if (i < t) Lt[i * kC + t] = bv[t] * (dec * fk[t] * fk[i] * gk[rt * 4 + ri]);
          }
        }
        CROCINFER_G4(Pg + t * kC + 4 * bi) = sycl::float4(pv[0], pv[1], pv[2], pv[3]);
      }
    }
    if (l < kC) {  // per-token factors for the scan
      CROCINFER_GLOBAL float* sc = p.SC + ch * 4 * kC;
      sc[l] = gm[l] * fq[l];
      sc[kC + l] = sycl::native::exp(cv[kC - 1] - cv[l]) * fk[l];
      if (l == 0) sc[2 * kC] = gm[kC - 1];
    }
    slm_barrier(it);

    // ---- forward substitution (I + L) X = R, one column per lane: U (value channels), W (key) ----
    {
      const bool isu = l < kD;
      const int col = l % kD;
      const CROCINFER_LOCAL uint16_t* src = xs + (isu ? 2 : 1) * kC * kRow + col;
      float X[kC];
#pragma unroll
      for (int t = 0; t < kC; ++t) {
        const float x = bf16_to_float(src[t * kRow]);
        X[t] = isu ? bv[t] * x : bv[t] * (gm[t] * fk[t] * x);
      }
#pragma unroll
      for (int t = 0; t < kC - 1; ++t) {  // right-looking: X_t is final, update every later row
#pragma unroll
        for (int u = (t + 1) / 4 * 4; u < kC; u += 4) {
          const sycl::float4 l4 = CROCINFER_CL4(Lt + t * kC + u);
#pragma unroll
          for (int x = 0; x < 4; ++x)
            if (u + x > t) X[u + x] -= l4[x] * X[t];
        }
      }
      CROCINFER_GLOBAL float* dst = (isu ? p.U : p.W) + ch * kC * kD + col;
#pragma unroll
      for (int t = 0; t < kC; ++t) dst[t * kD] = X[t];
    }
  }
};

// ---- scan: one work-group of 128 lanes per (value head, 16 state columns) -----------------------
// Lane (sub-group sg, lane ln) holds S[k = 16 sg + j][v = v0 + ln], j < 16. SLM: per-sub-group
// partial sums red[2][8][16 t][16 v] (D and O of 16 tokens at a time), D and the S0 part of O for
// the chunk [64][16].
constexpr int kScanWg = 128;
constexpr int kRedF = 2 * 8 * 16 * kVS;
constexpr int kScanSlm = kRedF + 2 * kC * kVS;

struct ScanKernel {
  Params p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  void operator()(sycl::nd_item<1> it) const {
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    CROCINFER_LOCAL float* red = sm;
    CROCINFER_LOCAL float* dsm = sm + kRedF;
    CROCINFER_LOCAL float* osm = dsm + kC * kVS;
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    // sub-group id, not l / 16: the compiler must see that kb is uniform, so that the W / Q / K / P
    // rows below are scalar loads used as scalar operands (no per-FMA broadcast)
    const int ln = static_cast<int>(sgp.get_local_linear_id()), sg = static_cast<int>(sgp.get_group_linear_id());
    const int kb = sg * 16;
    const int wg = static_cast<int>(it.get_group(0));
    const int h = wg / (kD / kVS), v0 = (wg % (kD / kVS)) * kVS, kh = h / kHpk;

    float st[16];
    CROCINFER_GLOBAL float* srow = p.state + (static_cast<size_t>(h) * kD + v0 + ln) * kD + kb;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const sycl::float4 v = CROCINFER_CG4(srow + 4 * j);
      st[4 * j] = v[0], st[4 * j + 1] = v[1], st[4 * j + 2] = v[2], st[4 * j + 3] = v[3];
    }

    float wv[16], qv[16];  // W / Q rows k = kb + ln of the current 16-token block
    uint16_t kq[16];       // K rows of the current block of the state update
    {
      const CROCINFER_GLOBAL float* W0 = p.W + static_cast<size_t>(h) * kC * kD + kb + ln;
      const CROCINFER_GLOBAL uint16_t* Q0 = p.QK + static_cast<size_t>(kh) * 2 * kC * kD + kb + ln;
#pragma unroll
      for (int u = 0; u < 16; ++u) wv[u] = W0[u * kD], qv[u] = bf16_to_float(Q0[u * kD]);
    }
    for (int c = 0; c < p.NC; ++c) {
      const size_t ch = static_cast<size_t>(c) * p.Hv + h;
      const CROCINFER_GLOBAL float* Ug = p.U + ch * kC * kD + v0;
      const CROCINFER_GLOBAL float* Wg = p.W + ch * kC * kD + kb + ln;
      const CROCINFER_GLOBAL float* Pg = p.P + ch * kC * kC;
      const CROCINFER_GLOBAL float* sc = p.SC + ch * 4 * kC;
      const CROCINFER_GLOBAL uint16_t* Qg = p.QK + (static_cast<size_t>(c) * p.Hk + kh) * 2 * kC * kD + kb + ln;
      const CROCINFER_GLOBAL uint16_t* Kg = Qg + kC * kD;
      const int t0 = c * kC, n = sycl::min(kC, p.T - t0);

      // Loads are issued well before their use (each global round trip is ~1 us, and only a few
      // threads per EU are there to hide it): U / gamma_t fq_t of this lane's reduction outputs and
      // the lane's P rows now, K rows one block ahead.
      const int m = sg / 4, e = l % 64;  // reduction: sub-groups 0..3 D, 4..7 the S0 part of O
      float uq[16];                       // U (m = 0) or gamma_t fq_t (m = 1) of the 16 outputs
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int t = 16 * (i / 4) + e / 16 + 4 * (i % 4);
        uq[i] = m == 0 ? Ug[t * kD + e % 16] : sc[t];
      }
      float pv[8][4];  // P[t][16 r + ln], t = sg + 8 u
#pragma unroll
      for (int u = 0; u < 8; ++u)
#pragma unroll
        for (int r = 0; r < 4; ++r) pv[u][r] = Pg[(sg + 8 * u) * kC + 16 * r + ln];
      float skv[4];  // e^{c_63 - c_t} fk_t, t = 16 r + ln
#pragma unroll
      for (int r = 0; r < 4; ++r) skv[r] = sc[kC + 16 * r + ln];
      const float gC = sc[2 * kC];

      // D = U - W S0 and the S0 part of O, 16 tokens at a time. Lane ln loads row k = kb + ln of
      // W / Q for 16 tokens (coalesced); the products take them by sub-group broadcast.
#pragma unroll
      for (int tb = 0; tb < kC; tb += 16) {
        float pd[16], po[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          pd[u] = 0.f, po[u] = 0.f;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            pd[u] += sycl::group_broadcast(sgp, wv[u], j) * st[j];
            po[u] += sycl::group_broadcast(sgp, qv[u], j) * st[j];
          }
        }
        if (tb + 16 < kC) {  // next block's rows: in flight during the reduction below
#pragma unroll
          for (int u = 0; u < 16; ++u) wv[u] = Wg[(tb + 16 + u) * kD], qv[u] = bf16_to_float(Qg[(tb + 16 + u) * kD]);
        } else {  // the first K block of the state update
#pragma unroll
          for (int u = 0; u < 16; ++u) kq[u] = Kg[u * kD];
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          red[(sg * 16 + u) * 16 + ln] = pd[u];
          red[((8 + sg) * 16 + u) * 16 + ln] = po[u];
        }
        slm_barrier(it);
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
          const int idx = e + 64 * q4, u = idx / 16, vv = idx % 16, t = tb + u;
          float s = 0.f;
#pragma unroll
          for (int g = 0; g < 8; ++g) s += red[((m * 8 + g) * 16 + u) * 16 + vv];
          const float x = uq[(tb / 16) * 4 + q4];
          if (m == 0)
            dsm[t * kVS + vv] = x - s;
          else
            osm[t * kVS + vv] = x * s;
        }
        slm_barrier(it);
      }

      // O = Gamma Q S0 + P D (P is zero above the diagonal), bf16-rounded like core_attn_out
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int t = sg + 8 * u;
        float acc = osm[t * kVS + ln];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (16 * r <= t) {
#pragma unroll
            for (int j = 0; j < 16; ++j) acc += sycl::group_broadcast(sgp, pv[u][r], j) * dsm[(16 * r + j) * kVS + ln];
          }
        }
        if (t < n) p.o_ws[(static_cast<size_t>(t0 + t) * p.Hv + h) * kD + v0 + ln] = rbf_s(acc);
      }

      // S = gamma_63 S0 + sum_t (e^{c_63 - c_t} k_t) d_t^T; K rows one block ahead, and the next
      // chunk's first W / Q block during the last one
#pragma unroll
      for (int j = 0; j < 16; ++j) st[j] *= gC;
#pragma unroll
      for (int tb = 0; tb < kC; tb += 16) {
        float kv[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) kv[u] = bf16_to_float(kq[u]) * sycl::group_broadcast(sgp, skv[tb / 16], u);
        if (tb + 16 < kC) {
#pragma unroll
          for (int u = 0; u < 16; ++u) kq[u] = Kg[(tb + 16 + u) * kD];
        } else if (c + 1 < p.NC) {
          const size_t nch = static_cast<size_t>(c + 1) * p.Hv + h;
          const CROCINFER_GLOBAL float* Wn = p.W + nch * kC * kD + kb + ln;
          const CROCINFER_GLOBAL uint16_t* Qn = p.QK + (static_cast<size_t>(c + 1) * p.Hk + kh) * 2 * kC * kD + kb + ln;
#pragma unroll
          for (int u = 0; u < 16; ++u) wv[u] = Wn[u * kD], qv[u] = bf16_to_float(Qn[u * kD]);
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float d = dsm[(tb + u) * kVS + ln];
#pragma unroll
          for (int j = 0; j < 16; ++j) st[j] += sycl::group_broadcast(sgp, kv[u], j) * d;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
      CROCINFER_G4(srow + 4 * j) = sycl::float4(st[4 * j], st[4 * j + 1], st[4 * j + 2], st[4 * j + 3]);
  }
};

// ---- norm: one sub-group per (token, value head); the first lanes also write the conv state -----
constexpr int kNormWg = 128;

struct NormKernel {
  Params p;

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  void operator()(sycl::nd_item<1> it) const {
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    const int ln = l % 16, sg = l / 16;
    const size_t gl = it.get_global_id(0);
    const int ng = p.C / 8;
    if (gl < static_cast<size_t>(3 * ng)) {  // conv state rows = inputs T - 3 .. T - 1
      const int j = static_cast<int>(gl / ng), cg = static_cast<int>(gl % ng) * 8;
      CROCINFER_GU4(p.conv_state + static_cast<size_t>(j) * p.C + cg) =
          ld16(p.qkv + static_cast<size_t>(p.T - 3 + j) * p.ld_qkv + cg);
    }
    const int pair = static_cast<int>(it.get_group(0)) * (kNormWg / 16) + sg;  // t * Hv + h
    if (pair >= p.T * p.Hv) return;
    const int t = pair / p.Hv, h = pair % p.Hv;
    const CROCINFER_GLOBAL float* o = p.o_ws + static_cast<size_t>(pair) * kD + ln * 8;
    const sycl::float4 o0 = CROCINFER_CG4(o), o1 = CROCINFER_CG4(o + 4);
    const float ov[8] = {o0[0], o0[1], o0[2], o0[3], o1[0], o1[1], o1[2], o1[3]};
    float zf[8];
    unpack8(ld16(p.z + static_cast<size_t>(t) * p.ld_z + h * kD + ln * 8), zf);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += ov[i] * ov[i];
    ss = sycl::reduce_over_group(sgp, ss, sycl::plus<float>());
    const float rstd = sycl::rsqrt(ss / kD + p.eps);
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float w = bf16_to_float(p.norm_w[ln * 8 + i]);
      y[i] = rbf_s(w * rbf_s(ov[i] * rstd)) * fast_sigmoid(zf[i]);
    }
    CROCINFER_GU4(p.out + static_cast<size_t>(t) * p.ld_out + h * kD + ln * 8) =
        sycl::uint4(pack2(y[0], y[1]), pack2(y[2], y[3]), pack2(y[4], y[5]), pack2(y[6], y[7]));
  }
};

}  // namespace

bool usable(const GdnShape& s, const GdnArgs& a) {
  const char* e = std::getenv("CROCINFER_GDN_CHUNKED");  // "0": the recurrent kernel (read per call)
  const bool off = e && std::strcmp(e, "0") == 0;
  return !off && s.T > 8 && s.Hv == kHpk * s.Hk && !a.state_all && !a.conv_state_all && !a.debug_ts;
}

size_t workspace_bytes(const GdnShape& s) { return layout(s).total; }

sycl::event forward(sycl::queue& q, const GdnShape& s, const GdnArgs& a, void* ws) {
  const Layout L = layout(s);
  char* w = static_cast<char*>(ws);
  Params p{};
  p.qkv = G(a.qkv), p.z = G(a.z), p.a = G(a.a), p.b = G(a.b);
  p.conv_w = G(a.conv_w), p.A_log = G(a.A_log), p.dt_bias = G(a.dt_bias), p.norm_w = G(a.norm_w);
  p.conv_state = G(a.conv_state), p.state = G(a.state), p.out = G(a.out);
  p.o_ws = G(reinterpret_cast<float*>(w + L.o));
  p.U = G(reinterpret_cast<float*>(w + L.u));
  p.W = G(reinterpret_cast<float*>(w + L.w));
  p.P = G(reinterpret_cast<float*>(w + L.p));
  p.SC = G(reinterpret_cast<float*>(w + L.sc));
  p.QK = G(reinterpret_cast<uint16_t*>(w + L.qk));
  p.ld_qkv = a.ld_qkv, p.ld_z = a.ld_z, p.ld_a = a.ld_a, p.ld_b = a.ld_b, p.ld_out = a.ld_out;
  p.T = s.T, p.Hk = s.Hk, p.Hv = s.Hv, p.C = gdn_channels(s);
  p.NC = (s.T + kC - 1) / kC;
  p.eps = s.eps;
  // explicit dependencies: also correct on an out-of-order queue
  sycl::event e1 = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kIntraSlm), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.NC) * p.Hv * kIntraWg, kIntraWg), IntraKernel{p, slm});
  });
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e1);
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kScanSlm), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.Hv) * (kD / kVS) * kScanWg, kScanWg), ScanKernel{p, slm});
  });
  const size_t pairs_wg = (static_cast<size_t>(p.T) * p.Hv + kNormWg / 16 - 1) / (kNormWg / 16);
  const size_t conv_wg = (static_cast<size_t>(3) * p.C / 8 + kNormWg - 1) / kNormWg;
  const size_t nwg = std::max(pairs_wg, conv_wg);
  sycl::event e3 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e2);
    cg.parallel_for(sycl::nd_range<1>(nwg * kNormWg, kNormWg), NormKernel{p});
  });
  if (std::getenv("CROCINFER_GDN_CHUNK_PROF")) {  // instrumentation: device time of each kernel (profiling queue)
    e3.wait();
    auto us = [](const sycl::event& e) {
      return (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
              e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
    };
    std::fprintf(stderr, "gdn_chunk T=%d: intra %.1f us, scan %.1f us, norm %.1f us\n", s.T, us(e1), us(e2), us(e3));
  }
  return e3;
}

}  // namespace crocinfer::gdn_chunk

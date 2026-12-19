// SPDX-License-Identifier: Apache-2.0
// GDP prefill: the recurrence of include/crocinfer/gdp.h in chunked WY / UT form over the expanded step
// sequence (token t = steps 3t, 3t+1, 3t+2; the decay sits on the first step, q on the last).
//
// A chunk is 16 tokens = 48 steps. With S0 the state before the chunk ([v][k]), step keys k_i
// (normalised), values v_i, betas b_i, token decays g_t and the step log decay G_i = sum of g over
// the chunk's tokens up to step i's token:
//   (I + diag(b) L) D = diag(b) (V - diag(e^G) K S0^T),   L_ij = e^(G_i - G_j) k_i.k_j  (i > j)
//   D = U - W S0^T,  U = (I + diag(b) L)^-1 diag(b) V,  W = (I + diag(b) L)^-1 diag(b) diag(e^G) K
//   o_t = e^(G_t) S0 q_t + sum_(i <= 3t+2) P_ti d_i,      P_ti = e^(G_t - G_i) q_t.k_i
//   S   = e^(G_last) S0 + sum_i e^(G_last - G_i) d_i k_i^T
// Every decay factor is the exponential of a direct sum of non-positive g over a token range (a
// [16][17] table per chunk), never a difference of prefix sums: Nano's first layer has decays down
// to g = -3e4 next to g = -1e-7 in the same head, and a difference of cumulative sums would lose all
// digits of the small ones.
//
// Three kernels per pass of up to 1024 tokens (the workspace does not grow past one pass):
//   intra : one work-group per (chunk, head), all chunks of the pass at once: conv + silu of the
//           chunk's q / k / v channels (fp32 in SLM), l2 factors, the decay table, the Gram blocks
//           (L and P), U and W by forward substitution (one column per lane), Q e^G and
//           K e^(G_last - G) for the scan
//   scan  : one work-group per (head, 16 state columns), the chunks in order with the state slice
//           in registers: D, o (to the workspace), the state update
//   norm  : gated RMSNorm per (token, head); after the last pass also the new conv state
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>

#include "crocinfer/gdp.h"
#include "gdp_common.h"
#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;
using namespace gdp;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kTC = 16;            // tokens per chunk
constexpr int kSC = kTC * kN;      // steps per chunk (48)
constexpr int kPass = 1024;        // tokens per pass
constexpr int kE = kTC + 1;        // decay table pitch

// per (chunk, head) record in the workspace, in floats
constexpr int kRecU = 0;                   // [48][64]  U
constexpr int kRecW = kRecU + kSC * kDv;   // [48][128] W
constexpr int kRecQ = kRecW + kSC * kDk;   // [16][128] e^(G_t) q_t
constexpr int kRecK = kRecQ + kTC * kDk;   // [48][128] e^(G_last - G_i) k_i
constexpr int kRecP = kRecK + kSC * kDk;   // [16][48]  P (zero above step 3t+2)
constexpr int kRecG = kRecP + kTC * kSC;   // [16]: [0] = e^(G_last)
constexpr int kRec = kRecG + 16;

struct GdpPfParams {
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
  CROCINFER_GLOBAL float* rec;  // [NC][H][kRec]
  CROCINFER_GLOBAL float* o;    // [Tp][H][64]
  int ld_qkv, ld_gate, ld_a, ld_bl, ld_y;
  int T, H, C;
  int t0, Tp, NC;  // this pass: first token, tokens, chunks
  int last;        // the last pass: write the conv state
  float eps;
};

// ---- intra: one work-group of 256 lanes per (chunk, head) -----------------------------------------
constexpr int kIWg = 256;
constexpr int kIQ = 0;                 // [16][128] q (normalised in place)
constexpr int kIK = kIQ + kTC * kDk;   // [48][128] k (normalised in place)
constexpr int kIV = kIK + kSC * kDk;   // [48][64]  v
constexpr int kIL = kIV + kSC * kDv;   // [48 j][48 i] b_i L_ij (i > j)
constexpr int kIG = kIL + kSC * kSC;   // [16] g
constexpr int kIB = kIG + kTC;         // [48] beta
constexpr int kIE = kIB + kSC;         // [16 a][17]: [a][b + 1] = exp(sum g_(b+1 .. a)), b = -1 .. a
constexpr int kISlm = kIE + kTC * kE;

struct GdpIntraKernel {
  GdpPfParams p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  void operator()(sycl::nd_item<1> it) const {
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    const int sg = static_cast<int>(sgp.get_group_linear_id()), ln = static_cast<int>(sgp.get_local_linear_id());
    const int wg = static_cast<int>(it.get_group(0));
    const int H = p.H, cc = wg / H, h = wg % H;
    const int t0 = p.t0 + cc * kTC, n = sycl::min(kTC, p.T - t0);
    CROCINFER_GLOBAL float* rec = p.rec + (static_cast<size_t>(cc) * H + h) * kRec;
    CROCINFER_LOCAL float* E = sm + kIE;

    // ---- conv + silu: lane = (channel group of 8 of the head's 88, half of the chunk's tokens) --------
    constexpr int kGroups = kHeadCh / 8;
    if (l < 2 * kGroups) {
      const int gi = l % kGroups, half = l / kGroups;
      int ch, dst, pitch;
      if (gi < kDk / 8) {
        ch = q_ch(H, h) + gi * 8, dst = kIQ + gi * 8, pitch = kDk;
      } else if (gi < (kDk + kN * kDk) / 8) {
        const int j = (gi - 16) / 16, pos = ((gi - 16) % 16) * 8;
        ch = k_ch(H, h, j) + pos, dst = kIK + j * kDk + pos, pitch = kN * kDk;
      } else {
        const int j = (gi - 64) / 8, pos = ((gi - 64) % 8) * 8;
        ch = v_ch(H, h, j) + pos, dst = kIV + j * kDv + pos, pitch = kN * kDv;
      }
      const int tb = half * 8;
      sycl::uint4 wr[4], xr[11];
#pragma unroll
      for (int r = 0; r < 11; ++r) {  // rows past T re-read row T - 1 (their outputs are zeroed)
        const int tau = sycl::min(t0 + tb - 3 + r, p.T - 1);
        const CROCINFER_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + ch
                                                 : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + ch;
        xr[r] = ld16(ptr);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) wr[r] = ld16(p.conv_w + static_cast<size_t>(ch) * 4 + r * 8);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float y[8];
        conv8(wr, xr[j], xr[j + 1], xr[j + 2], xr[j + 3], y);
        const float keep = tb + j < n ? 1.f : 0.f;
        CROCINFER_LOCAL float* d = sm + dst + (tb + j) * pitch;
        CROCINFER_L4(d) = sycl::float4(y[0], y[1], y[2], y[3]) * keep;
        CROCINFER_L4(d + 4) = sycl::float4(y[4], y[5], y[6], y[7]) * keep;
      }
    } else if (l >= 192 && l < 192 + kTC) {  // g of token l - 192 (0 past T)
      const int tt = l - 192, tok = t0 + sycl::min(tt, n - 1);
      const float g = log_decay(bf16_to_float(p.a[static_cast<size_t>(tok) * p.ld_a + h]), bf16_to_float(p.A_log[h]),
                                bf16_to_float(p.dt_bias[h]));
      sm[kIG + tt] = tt < n ? g : 0.f;
    } else if (l >= 192 + kTC) {  // beta of step l - 208 (0 past T)
      const int i = l - 192 - kTC, tt = i / kN, j = i % kN, tok = t0 + sycl::min(tt, n - 1);
      const float b = gdp::sigmoid(bf16_to_float(p.bl[static_cast<size_t>(tok) * p.ld_bl + h * kN + j]));
      sm[kIB + i] = tt < n ? b : 0.f;
    }
    slm_barrier(it);

    // ---- l2 factors: 4 lanes per vector (16 q rows, then 48 k rows); the decay table ----------------
    {
      const int vec = l >> 2, part = l & 3;
      CROCINFER_LOCAL float* x = sm + (vec < kTC ? kIQ + vec * kDk : kIK + (vec - kTC) * kDk) + part * 32;
      sycl::float4 v[8];
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = CROCINFER_CL4(x + 4 * i);
        acc += v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2] + v[i][3] * v[i][3];
      }
      acc += sycl::permute_group_by_xor(sgp, acc, 1);
      acc += sycl::permute_group_by_xor(sgp, acc, 2);
      const float f = sycl::rsqrt(acc + 1e-6f) * (vec < kTC ? 0.08838834764831845f : 1.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) CROCINFER_L4(x + 4 * i) = v[i] * f;
    }
    if (sg == kIWg / 16 - 1) {  // lane ln: start b = ln - 1 (b = -1: from the chunk start)
      const int b = ln - 1;
      float acc = 0.f;
#pragma unroll
      for (int a = 0; a < kTC; ++a) {
        if (a > b) acc += sm[kIG + a];
        if (a >= b) E[a * kE + ln] = sycl::exp(acc);
      }
      if (ln == kTC - 1) E[(kTC - 1) * kE + kTC] = 1.f;  // b = 15
    }
    slm_barrier(it);

    // ---- scan inputs: Q e^(G_t), K e^(G_last - G_i) ------------------------------------------------
    {
      const int row = l >> 2, part = l & 3;
      const CROCINFER_LOCAL float* src;
      CROCINFER_GLOBAL float* dst;
      float f;
      if (row < kTC) {
        f = E[row * kE], src = sm + kIQ + row * kDk, dst = rec + kRecQ + row * kDk;
      } else {
        const int i = row - kTC;
        f = E[(kTC - 1) * kE + i / kN + 1], src = sm + kIK + i * kDk, dst = rec + kRecK + i * kDk;
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) CROCINFER_G4(dst + part * 32 + 4 * m) = CROCINFER_CL4(src + part * 32 + 4 * m) * f;
    }
    // ---- Gram blocks of 4 x 4, two lanes per block (64 dims each): 78 blocks k_i.k_j (i >= j by
    // block), then the 48 blocks q_t.k_i (those wholly past step 3t+2 are zero) --------------------------
    {
      const int bidx = l >> 1, half = l & 1;
      constexpr int kKK = (kSC / 4) * (kSC / 4 + 1) / 2;  // 78
      bool kk = bidx < kKK, valid = true;
      int ar = 0, bc = 0;
      if (kk) {
        int bi = 0;
        while ((bi + 1) * (bi + 2) / 2 <= bidx) ++bi;
        ar = 4 * bi, bc = 4 * (bidx - bi * (bi + 1) / 2);
      } else {
        const int qb = sycl::min(bidx - kKK, (kTC / 4) * (kSC / 4) - 1), tb = qb / (kSC / 4), sb = qb % (kSC / 4);
        ar = 4 * tb, bc = 4 * sb;
        valid = bidx - kKK < (kTC / 4) * (kSC / 4) && sb <= 3 * tb + 2;
      }
      float acc[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) acc[e] = 0.f;
      if (valid) {
        const CROCINFER_LOCAL float* A = sm + (kk ? kIK : kIQ) + ar * kDk;
        const CROCINFER_LOCAL float* B = sm + kIK + bc * kDk;
#pragma unroll 4
        for (int s = 0; s < 16; ++s) {
          const int d = half * 64 + ((s + bidx) & 15) * 4;  // rotated per block: fewer bank conflicts
          sycl::float4 av[4], bv[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) av[r] = CROCINFER_CL4(A + r * kDk + d), bv[r] = CROCINFER_CL4(B + r * kDk + d);
#pragma unroll
          for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int rj = 0; rj < 4; ++rj)
              acc[ri * 4 + rj] += av[ri][0] * bv[rj][0] + av[ri][1] * bv[rj][1] + av[ri][2] * bv[rj][2] +
                                  av[ri][3] * bv[rj][3];
        }
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) acc[e] += sycl::permute_group_by_xor(sgp, acc[e], 1);
      if (bidx < kKK + (kTC / 4) * (kSC / 4)) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {  // half 0: rows 0, 1 of the block; half 1: rows 2, 3
          const int ri = half * 2 + rr, i = ar + ri;
          if (kk) {
#pragma unroll
            for (int rj = 0; rj < 4; ++rj) {
              const int j = bc + rj;
              if (i > j) sm[kIL + j * kSC + i] = sm[kIB + i] * E[(i / kN) * kE + j / kN + 1] * acc[ri * 4 + rj];
            }
          } else {
            float pv[4];
#pragma unroll
            for (int rj = 0; rj < 4; ++rj) {
              const int j = bc + rj;
              pv[rj] = valid && j <= kN * i + 2 ? E[i * kE + j / kN + 1] * acc[ri * 4 + rj] : 0.f;
            }
            CROCINFER_G4(rec + kRecP + i * kSC + bc) = sycl::float4(pv[0], pv[1], pv[2], pv[3]);
          }
        }
      }
    }
    slm_barrier(it);

    // ---- forward substitution, one column per lane: U (64 v columns), W (128 k columns) ---------------
    if (l < kDv + kDk) {
      const bool isu = l < kDv;
      const int col = isu ? l : l - kDv;
      float X[kSC];
#pragma unroll
      for (int i = 0; i < kSC; ++i)
        X[i] = sm[kIB + i] * (isu ? sm[kIV + i * kDv + col] : E[(i / kN) * kE] * sm[kIK + i * kDk + col]);
#pragma unroll
      for (int t = 0; t < kSC - 1; ++t) {  // right-looking: X_t is final, update every later row
#pragma unroll
        for (int u = (t + 1) / 4 * 4; u < kSC; u += 4) {
          const sycl::float4 l4 = CROCINFER_CL4(sm + kIL + t * kSC + u);
#pragma unroll
          for (int x = 0; x < 4; ++x)
            if (u + x > t) X[u + x] -= l4[x] * X[t];
        }
      }
      CROCINFER_GLOBAL float* dst = rec + (isu ? kRecU : kRecW) + col;
      const int pitch = isu ? kDv : kDk;
#pragma unroll
      for (int i = 0; i < kSC; ++i) dst[i * pitch] = X[i];
    } else if (l == kIWg - 1) {
      rec[kRecG] = E[(kTC - 1) * kE];
    }
  }
};

// ---- scan: one work-group of 128 lanes per (head, 16 state columns) --------------------------------
// Lane (sub-group sg, lane ln) holds S[v = v0 + ln][k = 16 sg + j], j < 16. The W / Q / K / P rows are
// loaded one element per lane (64 contiguous bytes per sub-group) and used by sub-group broadcast.
constexpr int kSWg = 128;
constexpr int kVS = 16;
constexpr int kRows = kSC + kTC;  // 64 reduced rows per chunk: 48 of W S0, 16 of Q S0
constexpr int kSRed = 0;                          // [8 sg][64 rows][16]
constexpr int kSD = kSRed + 8 * kRows * kVS;       // [48][16] D
constexpr int kSO = kSD + kSC * kVS;               // [16][16] e^G Q S0
constexpr int kSSlm = kSO + kTC * kVS;

struct GdpScanKernel {
  GdpPfParams p;
  sycl::local_accessor<float, 1> slm;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<256u>};
  }

  void operator()(sycl::nd_item<1> it) const {
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)slm.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto sgp = it.get_sub_group();
    const int l = static_cast<int>(it.get_local_id(0));
    // sub-group id, not l / 16: the compiler must see that kb is uniform (scalar row loads)
    const int sg = static_cast<int>(sgp.get_group_linear_id()), ln = static_cast<int>(sgp.get_local_linear_id());
    const int wg = static_cast<int>(it.get_group(0));
    const int H = p.H, h = wg / (kDv / kVS), v0 = (wg % (kDv / kVS)) * kVS, kb = sg * 16;

    float st[16];
    CROCINFER_GLOBAL float* srow = p.state + (static_cast<size_t>(h) * kDv + v0 + ln) * kDk + kb;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const sycl::float4 v = CROCINFER_CG4(srow + 4 * j);
      st[4 * j] = v[0], st[4 * j + 1] = v[1], st[4 * j + 2] = v[2], st[4 * j + 3] = v[3];
    }
    float rv[16];  // rows of the next block (prefetched)
    {
      const CROCINFER_GLOBAL float* R = p.rec + static_cast<size_t>(h) * kRec + kRecW + kb + ln;
#pragma unroll
      for (int u = 0; u < 16; ++u) rv[u] = R[u * kDk];
    }
    for (int c = 0; c < p.NC; ++c) {
      const CROCINFER_GLOBAL float* rec = p.rec + (static_cast<size_t>(c) * H + h) * kRec;
      const int tc = c * kTC, n = sycl::min(kTC, p.Tp - tc);
      // U of this lane's combine outputs, P rows of its two tokens: in flight during the products
      const int col = l & 15, r0 = l >> 4;
      float uu[6];
#pragma unroll
      for (int m = 0; m < 6; ++m) uu[m] = rec[kRecU + (r0 + 8 * m) * kDv + v0 + col];
      float pv[2][3];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int r = 0; r < 3; ++r) pv[u][r] = rec[kRecP + (sg + 8 * u) * kSC + 16 * r + ln];

      // ---- W S0 (3 blocks of 16 steps) and Q S0 (16 tokens): partial sums over this lane's 16 k ----
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        float acc[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          acc[u] = 0.f;
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[u] += sycl::group_broadcast(sgp, rv[u], j) * st[j];
        }
        {  // next block: W rows, then Q rows, then the first K rows of the update
          const CROCINFER_GLOBAL float* R = blk < 2 ? rec + kRecW + (16 * (blk + 1)) * kDk
                                    : blk == 2 ? rec + kRecQ
                                               : rec + kRecK;
#pragma unroll
          for (int u = 0; u < 16; ++u) rv[u] = R[u * kDk + kb + ln];
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) sm[kSRed + (sg * kRows + 16 * blk + u) * kVS + ln] = acc[u];
      }
      slm_barrier(it);
      // ---- combine: D = U - W S0, O1 = e^G Q S0 (lane: column col, rows r0 + 8 m) --------------------
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int r = r0 + 8 * m;
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) s += sm[kSRed + (g * kRows + r) * kVS + col];
        if (m < 6)
          sm[kSD + r * kVS + col] = uu[m] - s;
        else
          sm[kSO + (r - kSC) * kVS + col] = s;
      }
      slm_barrier(it);
      // ---- o_t = O1_t + sum_i P_ti d_i (tokens sg, sg + 8) ------------------------------------------
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int t = sg + 8 * u;
        float acc = sm[kSO + t * kVS + ln];
#pragma unroll
        for (int r = 0; r < 3; ++r)
#pragma unroll
          for (int j = 0; j < 16; ++j) acc += sycl::group_broadcast(sgp, pv[u][r], j) * sm[kSD + (16 * r + j) * kVS + ln];
        if (t < n) p.o[(static_cast<size_t>(tc + t) * H + h) * kDv + v0 + ln] = acc;
      }
      // ---- S = e^(G_last) S0 + sum_i (e^(G_last - G_i) k_i) d_i^T -------------------------------------
      const float gC = rec[kRecG];
#pragma unroll
      for (int j = 0; j < 16; ++j) st[j] *= gC;
#pragma unroll
      for (int blk = 0; blk < 3; ++blk) {
        float kv[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) kv[u] = rv[u];
        {  // next K block, or the next chunk's first W block
          const CROCINFER_GLOBAL float* R = blk < 2 ? rec + kRecK + (16 * (blk + 1)) * kDk
                                              : p.rec + (static_cast<size_t>(sycl::min(c + 1, p.NC - 1)) * H + h) * kRec + kRecW;
#pragma unroll
          for (int u = 0; u < 16; ++u) rv[u] = R[u * kDk + kb + ln];
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float d = sm[kSD + (16 * blk + u) * kVS + ln];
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

// ---- norm: 8 lanes per (token, head), 8 columns each; the conv state after the last pass ----------
constexpr int kNWg = 128;

struct GdpNormKernel {
  GdpPfParams p;

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  void operator()(sycl::nd_item<1> it) const {
    auto sgp = it.get_sub_group();
    const size_t gl = it.get_global_id(0);
    if (p.last && gl < static_cast<size_t>(p.C / 8)) {  // rows T-3 .. T-1 of [old conv state; qkv]
      const int cg = static_cast<int>(gl) * 8;
      sycl::uint4 r[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int tau = p.T - 3 + j;
        const CROCINFER_GLOBAL uint16_t* ptr = tau < 0 ? p.conv_state + static_cast<size_t>(3 + tau) * p.C + cg
                                                 : p.qkv + static_cast<size_t>(tau) * p.ld_qkv + cg;
        r[j] = ld16(ptr);
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) CROCINFER_GU4(p.conv_state + static_cast<size_t>(j) * p.C + cg) = r[j];
    }
    const int npair = p.Tp * p.H;
    const int pr = static_cast<int>(gl / 8), part = static_cast<int>(gl % 8);
    const int pc = sycl::min(pr, npair - 1);
    const int tl = pc / p.H, h = pc % p.H, t = p.t0 + tl;
    const CROCINFER_GLOBAL float* o = p.o + static_cast<size_t>(pc) * kDv + part * 8;
    const sycl::float4 o0 = CROCINFER_CG4(o), o1 = CROCINFER_CG4(o + 4);
    float g8[8], w8[8], z[8];
    unpack8(ld16(p.gate + static_cast<size_t>(t) * p.ld_gate + h * kDv + part * 8), g8);
    unpack8(ld16(p.o_norm + h * kDv + part * 8), w8);
    const float ov[8] = {o0[0], o0[1], o0[2], o0[3], o1[0], o1[1], o1[2], o1[3]};
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      z[e] = ov[e] * silu(g8[e]);
      ss += z[e] * z[e];
    }
#pragma unroll
    for (int x = 1; x < 8; x <<= 1) ss += sycl::permute_group_by_xor(sgp, ss, x);
    const float r = sycl::rsqrt(ss * (1.0f / kDv) + p.eps);
    if (pr < npair)
      CROCINFER_GU4(p.y + static_cast<size_t>(t) * p.ld_y + h * kDv + part * 8) =
          sycl::uint4(pack2(z[0] * r * w8[0], z[1] * r * w8[1]), pack2(z[2] * r * w8[2], z[3] * r * w8[3]),
                      pack2(z[4] * r * w8[4], z[5] * r * w8[5]), pack2(z[6] * r * w8[6], z[7] * r * w8[7]));
  }
};

size_t al256(size_t b) { return (b + 255) & ~size_t(255); }
int pass_tokens(int T) { return std::min(T, kPass); }
int pass_chunks(int T) { return (pass_tokens(T) + kTC - 1) / kTC; }
size_t rec_bytes(const GdpShape& s) { return al256(static_cast<size_t>(pass_chunks(s.T)) * s.H * kRec * sizeof(float)); }

}  // namespace

size_t gdp_prefill_workspace_bytes(const GdpShape& s) {
  return rec_bytes(s) + al256(static_cast<size_t>(pass_tokens(s.T)) * s.H * kDv * sizeof(float));
}

sycl::event gdp_prefill(sycl::queue& q, const GdpShape& s, const GdpArgs& a) {
  GdpPfParams p{};
  p.qkv = G(a.qkv), p.gate = G(a.gate), p.a = G(a.a), p.bl = G(a.bl);
  p.conv_w = G(a.conv_w), p.A_log = G(a.A_log), p.dt_bias = G(a.dt_bias), p.o_norm = G(a.o_norm);
  p.state = G(a.state), p.conv_state = G(a.conv_state), p.y = G(a.y);
  p.rec = G(static_cast<float*>(a.workspace));
  p.o = G(reinterpret_cast<float*>(static_cast<char*>(a.workspace) + rec_bytes(s)));
  p.ld_qkv = a.ld_qkv, p.ld_gate = a.ld_gate, p.ld_a = a.ld_a, p.ld_bl = a.ld_bl, p.ld_y = a.ld_y;
  p.T = s.T, p.H = s.H, p.C = gdp_channels(s.H), p.eps = s.eps;
  sycl::event ev;
  bool first = true;
  for (int t0 = 0; t0 < s.T; t0 += kPass) {
    p.t0 = t0, p.Tp = std::min(kPass, s.T - t0), p.NC = (p.Tp + kTC - 1) / kTC;
    p.last = t0 + p.Tp == s.T;
    // explicit dependencies: also correct on an out-of-order queue
    sycl::event e1 = q.submit([&](sycl::handler& cg) {
      if (!first) cg.depends_on(ev);
      sycl::local_accessor<float, 1> slm(sycl::range<1>(kISlm), cg);
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.NC) * p.H * kIWg, kIWg), GdpIntraKernel{p, slm});
    });
    sycl::event e2 = q.submit([&](sycl::handler& cg) {
      cg.depends_on(e1);
      sycl::local_accessor<float, 1> slm(sycl::range<1>(kSSlm), cg);
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.H) * (kDv / kVS) * kSWg, kSWg), GdpScanKernel{p, slm});
    });
    const size_t lanes = std::max(static_cast<size_t>(p.Tp) * p.H * 8, p.last ? static_cast<size_t>(p.C / 8) : 0);
    ev = q.submit([&](sycl::handler& cg) {
      cg.depends_on(e2);
      cg.parallel_for(sycl::nd_range<1>((lanes + kNWg - 1) / kNWg * kNWg, kNWg), GdpNormKernel{p});
    });
    first = false;
  }
  return ev;
}

}  // namespace crocinfer

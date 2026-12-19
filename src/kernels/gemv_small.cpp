// SPDX-License-Identifier: Apache-2.0
// Small-shape decode GEMV, see include/crocinfer/gemv_small.h.
#include "crocinfer/gemv_small.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace crocinfer::gemv_small {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;

template <typename T>
using dev_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

// ---- numerics (same as the persistent runtime) ----------------------------------------------

// e4m3 byte pair (bits 0-7 and 8-15 of w) -> two fp16 bit patterns holding value * 2^-8.
inline uint32_t e4m3x2_to_half2_bits(uint32_t w) {
  return ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
}
// 16 e4m3 bytes -> 16 floats (times 2^-8); the 256 is folded into the block scale.
inline void decode16(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = v[i];
    auto lo = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w));
    auto hi = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w >> 16));
    f[4 * i + 0] = static_cast<float>(lo[0]);
    f[4 * i + 1] = static_cast<float>(lo[1]);
    f[4 * i + 2] = static_cast<float>(hi[0]);
    f[4 * i + 3] = static_cast<float>(hi[1]);
  }
}
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }
inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint32_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (finite inputs)
  return u >> 16;
}
inline float round_bf16(float v) { return bf16_to_float(static_cast<uint16_t>(float_to_bf16(v))); }
inline sycl::uint4 ld16(const void* p) { return *reinterpret_cast<const sycl::uint4*>(p); }

// Fences as raw LSC instructions (see persistent.cpp): release_lanes() waits until this thread's
// global stores are performed in L2; acquire_l1() invalidates the Xe-core's L1.
inline void release_lanes() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.none.gpu" ::: "memory");
#endif
}
inline void acquire_l1() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.invalidate.gpu" ::: "memory");
#endif
}

constexpr int kCtrStride = 64;  // uint32 between counters: 256 B, one L2 line each (same-line atomics serialise)

struct KParams {
  const uint16_t* x;
  const uint8_t* w;
  const float* scale;
  void* out;
  const uint16_t* gamma;
  const uint16_t* res;
  float* part;
  uint32_t* cnt;
  int ldx, ldo, ldr, out_f32, out_round;
  int K, N, bn, nb, ks, nd, reduce, scol;
  float eps;
  uint64_t* ts;  // CROCINFER_GS_DBG & 16: per work-group phase timestamps [nwg][8] (sub-group clock)
  int dbg;  // timing experiments (CROCINFER_GS_DBG): 1 loads only, 2 no work-group reduction, 4 no cross-WG step
};

inline void store_out(const KParams& p, int m, int n, float v) {
  const size_t i = static_cast<size_t>(m) * p.ldo + n;
  if (p.res != nullptr) {
    v = round_bf16(v) + bf16_to_float(p.res[static_cast<size_t>(m) * p.ldr + n]);
    static_cast<uint16_t*>(p.out)[i] = static_cast<uint16_t>(float_to_bf16(v));
  } else if (p.out_f32) {
    static_cast<float*>(p.out)[i] = p.out_round ? round_bf16(v) : v;
  } else {
    static_cast<uint16_t*>(p.out)[i] = static_cast<uint16_t>(float_to_bf16(v));
  }
}

// Sum the ks partial slices of column block nbi in slice order and store y (whole work-group).
// part layout [nb][ks][M][BN]. P lanes per output each take every P-th slice (in order), then a
// fixed butterfly: deterministic for a given (ks, WGS, M, BN). Loads go out 8 at a time.
template <int M, int WGS>
inline void final_sum(const sycl::nd_item<1>& it, const KParams& p, int nbi) {
  const int lid = static_cast<int>(it.get_local_id(0));
  const int BN = p.bn, O = M * BN, ks = p.ks;
  int P = 1;
  while (P < 16 && 2 * P <= ks && 2 * P * O <= WGS) P *= 2;
  const int pj = lid % P;
  auto sg = it.get_sub_group();
  const float* base = p.part + static_cast<size_t>(nbi) * ks * O;
  for (int o0 = 0; o0 < O; o0 += WGS / P) {
    const int o = o0 + lid / P, oc = sycl::min(o, O - 1);
    const float* src = base + oc;
    float s = 0.f;
    int q = pj;
    for (; q + 7 * P < ks; q += 8 * P) {
      float v[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) v[u] = src[static_cast<size_t>(q + u * P) * O];
#pragma unroll
      for (int u = 0; u < 8; ++u) s += v[u];
    }
    for (; q < ks; q += P) s += src[static_cast<size_t>(q) * O];
    for (int x = P >> 1; x > 0; x >>= 1) s += sycl::permute_group_by_xor(sg, s, x);
    if (pj == 0 && o < O) store_out(p, o / BN, nbi * BN + o % BN, s);
  }
}

constexpr unsigned grf_for(int M, int RPL, int CW) {
  return (RPL * CW / 4 + M * CW + M * RPL + 40) > 120 ? 256u : 128u;
}

// SLM floats: lane-group partials of one token row [S][BN] (S * BN <= WGS * CW), then norm
// partials and 1/rms.
constexpr int slm_red(int M, int WGS, int CW) { return (void)M, WGS * CW; }
constexpr int slm_norm(int M, int WGS) { return (WGS / 16) * M * 4 + M * 4; }

template <int M, int WGS, int RPL, int CW>
struct GemvSmallKernel {
  KParams p;
  sycl::local_accessor<float, 1> slm_acc;
  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              sycl::ext::intel::experimental::grf_size<grf_for(M, RPL, CW)>};
  }
  void operator()(sycl::nd_item<1> it) const {
    float* slm = slm_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto grp = it.get_group();
    auto sg = it.get_sub_group();
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int LPR = p.bn / CW, RG = WGS / LPR, BK = RG * RPL;
    const int nbi = wg % p.nb, ksi = wg / p.nb;
    const int c = lid % LPR, r = lid / LPR;
    const int k0 = ksi * BK + r * RPL;
    const int n = nbi * p.bn + c * CW;
    constexpr int V = CW / 16;
    const bool stamp = (p.dbg & 16) && lid == 0;
    auto ts = [&](int i) {
      if (p.dbg & 16) {
        const uint64_t t = syclex::clock<syclex::clock_scope::sub_group>();
        if (stamp) p.ts[static_cast<size_t>(wg) * 8 + i] = t;
      }
    };
    ts(0);

    // 1. every weight load of this lane, before anything uses one
    sycl::uint4 wv[RPL][V];
    const uint8_t* wp = p.w + static_cast<size_t>(k0) * p.N + n;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int v = 0; v < V; ++v) wv[i][v] = ld16(wp + static_cast<size_t>(i) * p.N + 16 * v);
    // 2. the lane's scales (x 256 for the decode's 2^-8): its block scale (RPL rows inside one
    // 128-row block, CW columns inside one block), or its CW column scales
    float scv[CW];
    if (p.scol) {
#pragma unroll
      for (int j = 0; j < CW; j += 4) {
        const sycl::float4 t = *reinterpret_cast<const sycl::float4*>(p.scale + n + j);
#pragma unroll
        for (int e = 0; e < 4; ++e) scv[j + e] = t[e] * 256.0f;
      }
    } else {
      const float sb = p.scale[static_cast<size_t>(k0 >> 7) * (p.N >> 7) + (n >> 7)] * 256.0f;
#pragma unroll
      for (int j = 0; j < CW; ++j) scv[j] = sb;
    }
    // 3. its x slice, RPL bf16 per token row
    constexpr int XQ = RPL / 8 > 0 ? RPL / 8 : 1;  // uint4 per row (RPL = 4: half of one)
    uint32_t xw[M][RPL / 2];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint16_t* xp = p.x + static_cast<size_t>(m) * p.ldx + k0;
      if constexpr (RPL >= 8) {
#pragma unroll
        for (int u = 0; u < XQ; ++u) {
          const sycl::uint4 t = ld16(xp + 8 * u);
#pragma unroll
          for (int e = 0; e < 4; ++e) xw[m][4 * u + e] = t[e];
        }
      } else {
        const sycl::uint2 t = *reinterpret_cast<const sycl::uint2*>(xp);
        xw[m][0] = t[0];
        xw[m][1] = t[1];
      }
    }
    float xv[M][RPL];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int i = 0; i < RPL / 2; ++i) {
        xv[m][2 * i] = bf16_lo(xw[m][i]);
        xv[m][2 * i + 1] = bf16_hi(xw[m][i]);
      }
    if (p.dbg & 16) {  // wait for the weights (xor of all words) to time their arrival
      uint32_t a = 0;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int v = 0; v < V; ++v) a ^= wv[i][v][0] ^ wv[i][v][3];
      if (a == 0x9E3779B9u) static_cast<uint32_t*>(p.out)[1] = a;
      ts(1);
    }
    if (p.dbg & 1) {  // experiment: the loads alone
      uint32_t a = sycl::bit_cast<uint32_t>(scv[0]);
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int v = 0; v < V; ++v) a ^= wv[i][v][0] ^ wv[i][v][1] ^ wv[i][v][2] ^ wv[i][v][3];
#pragma unroll
      for (int m = 0; m < M; ++m) a ^= sycl::bit_cast<uint32_t>(xv[m][0]);
      if (a == 0x9E3779B9u) static_cast<uint32_t*>(p.out)[0] = a;
      return;
    }
    // 4. fused input RMSNorm: 1/rms per token row and norm group over the whole row (from L2)
    if (p.nd != 0) {
      float* npart = slm + slm_red(M, WGS, CW);
      float* invs = npart + (WGS / 16) * M * 4;
      const int nd = p.nd;
      float ss[M][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int g = 0; g < 4; ++g) ss[m][g] = 0.f;
#pragma unroll 4
      for (int ci = lid; ci < p.K / 8; ci += WGS) {
        const int g = ci * 8 / nd;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const sycl::uint4 t = ld16(p.x + static_cast<size_t>(m) * p.ldx + ci * 8);
          float a = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) a += bf16_lo(t[e]) * bf16_lo(t[e]) + bf16_hi(t[e]) * bf16_hi(t[e]);
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) ss[m][gg] += gg == g ? a : 0.f;
        }
      }
      const int sgi = static_cast<int>(sg.get_group_linear_id());
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float t = sycl::reduce_over_group(sg, ss[m][g], sycl::plus<float>());
          if (sg.get_local_linear_id() == 0) npart[(sgi * M + m) * 4 + g] = t;
        }
      sycl::group_barrier(grp);
      if (lid < M * 4) {
        float tot = 0.f;
        for (int j = 0; j < WGS / 16; ++j) tot += npart[j * M * 4 + lid];
        invs[lid] = sycl::rsqrt(tot / static_cast<float>(nd) + p.eps);
      }
      sycl::group_barrier(grp);
      const int g = k0 / nd;
      uint32_t gw[RPL / 2];
      const uint16_t* gp = p.gamma + k0;
      if constexpr (RPL >= 8) {
#pragma unroll
        for (int u = 0; u < XQ; ++u) {
          const sycl::uint4 t = ld16(gp + 8 * u);
#pragma unroll
          for (int e = 0; e < 4; ++e) gw[4 * u + e] = t[e];
        }
      } else {
        const sycl::uint2 t = *reinterpret_cast<const sycl::uint2*>(gp);
        gw[0] = t[0];
        gw[1] = t[1];
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float inv = invs[m * 4 + g];
#pragma unroll
        for (int i = 0; i < RPL / 2; ++i) {
          xv[m][2 * i] = round_bf16(xv[m][2 * i] * inv * bf16_lo(gw[i]));
          xv[m][2 * i + 1] = round_bf16(xv[m][2 * i + 1] * inv * bf16_hi(gw[i]));
        }
      }
    }
    // 5. the lane's dot products, then its block scale
    float acc[M][CW];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < CW; ++j) acc[m][j] = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int v = 0; v < V; ++v) {
        float wf[16];
        decode16(wv[i][v], wf);
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[m][16 * v + j] = sycl::fma(xv[m][i], wf[j], acc[m][16 * v + j]);
      }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < CW; ++j) acc[m][j] *= scv[j];

    ts(2);
    if (p.dbg & 2) {  // experiment: no reduction at all
      float a = 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < CW; ++j) a += acc[m][j];
      if (a == 1234.5f) static_cast<float*>(p.out)[0] = a;
      return;
    }
    // 6. sum the row groups of the work-group: first the 16 / LPR row groups inside a sub-group
    // (butterfly), then the S = RG / RGS sub-group sets through SLM.
    const int RGS = LPR >= 16 ? 1 : 16 / LPR;
    for (int x = LPR; x < 16; x <<= 1)
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < CW; ++j) acc[m][j] += sycl::permute_group_by_xor(sg, acc[m][j], x);
    // One token row at a time, so the SLM area stays S * BN <= WGS * CW floats.
    const int S = RG / RGS, s = r / RGS;
    float* red = slm;
    const int BN = p.bn;
    int P = 1;
    while (P < 16 && 2 * P <= S && 2 * P * BN <= WGS) P *= 2;
    const int pj = lid % P;
    const bool split = p.ks > 1;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if (m > 0) sycl::group_barrier(grp);  // readers of the previous row are done
      if (r % RGS == 0) {
#pragma unroll
        for (int j = 0; j < CW; j += 4)
          *reinterpret_cast<sycl::float4*>(red + s * BN + c * CW + j) =
              sycl::float4(acc[m][j], acc[m][j + 1], acc[m][j + 2], acc[m][j + 3]);
      }
      sycl::group_barrier(grp);
      for (int o0 = 0; o0 < BN; o0 += WGS / P) {
        const int col = o0 + lid / P, cc = sycl::min(col, BN - 1);
        float t = 0.f;
        for (int q = pj; q < S; q += P) t += red[q * BN + cc];
        for (int x = P >> 1; x > 0; x >>= 1) t += sycl::permute_group_by_xor(sg, t, x);
        if (pj == 0 && col < BN) {
          if (!split)
            store_out(p, m, nbi * BN + col, t);
          else if (p.reduce == static_cast<int>(Reduce::Atomic))
            dev_atomic<float>(static_cast<float*>(p.out)[static_cast<size_t>(m) * p.ldo + nbi * BN + col]).fetch_add(t);
          else
            p.part[(static_cast<size_t>(nbi) * p.ks + ksi) * (M * BN) + m * BN + col] = t;
        }
      }
    }
    ts(3);
    if (!split || p.reduce != static_cast<int>(Reduce::LastArriver) || (p.dbg & 4)) return;

    // 7. last arriver of the column block sums the slices
    release_lanes();
    sycl::group_barrier(grp);
    ts(4);
    uint32_t last = 0;
    if (lid == 0) {
      dev_atomic<uint32_t> ctr(p.cnt[static_cast<size_t>(nbi) * kCtrStride]);
      const uint32_t old = ctr.fetch_add(1u);
      last = old == static_cast<uint32_t>(p.ks - 1) ? 1u : 0u;
      if (last) ctr.store(0u);  // ready for the next launch
    }
    last = sycl::group_broadcast(grp, last, 0);
    ts(5);
    if (!last) return;
    if (sg.get_group_linear_id() == 0) acquire_l1();
    sycl::group_barrier(grp);
    final_sum<M, WGS>(it, p, nbi);
    ts(6);
  }
};

template <int M, int WGS>
struct SumKernel {  // TwoKernel reduction: one work-group per column block
  KParams p;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    final_sum<M, WGS>(it, p, static_cast<int>(it.get_group(0)));
  }
};

template <int M, int WGS, int RPL, int CW>
sycl::event launch(sycl::queue& q, const KParams& kp, int nwg, std::vector<sycl::event>* evs) {
  auto e = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_red(M, WGS, CW) + slm_norm(M, WGS)), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * WGS, WGS), GemvSmallKernel<M, WGS, RPL, CW>{kp, slm});
  });
  if (evs) evs->push_back(e);
  if (kp.ks > 1 && kp.reduce == static_cast<int>(Reduce::TwoKernel)) {
    e = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kp.nb) * WGS, WGS), SumKernel<M, WGS>{kp});
    if (evs) evs->push_back(e);
  }
  return e;
}


// ---- XMX path (ESIMD: one work-item = one hardware thread) ------------------------------------
//
// A thread owns NC columns x KT rows. Its weights arrive as 2D block loads of 32 rows x 16
// columns (NC / 16 blocks per message) with the u8 VNNI transform: dword (g, n) holds rows
// 4g .. 4g + 3 of column n. Each dword becomes two fp16 pairs in 5 integer ops -- rows (4g, 4g + 2)
// and (4g + 1, 4g + 3), w * 2^-8 exactly -- a valid DPAS B operand for the K order "even rows, then
// odd rows" of every 16-row chunk; A (x as fp16) uses the same order. DPAS (8 x M x 16, fp32
// accumulate) does the multiply and the K reduction; each 128-row block's sum is multiplied by its
// scale (x 256).
// A work-group is T threads on consecutive K ranges of one column group; their sums are added in
// SLM in thread order. The work-group's sum is the output (K = T * KT), or one of ks partial
// slices [ks][M][N] that the last arriving work-group, a second kernel or the consumer adds in
// slice order.
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// Block load / store of N elements in pieces of at most 256 B: larger single block_store calls
// were observed to write only part of the data.
template <typename T, int N>
inline esimd::simd<T, N> bld(const T* p) SYCL_ESIMD_FUNCTION {
  constexpr int C = (256 / sizeof(T)) < N ? (256 / sizeof(T)) : N;
  esimd::simd<T, N> v;
#pragma unroll
  for (int i = 0; i < N; i += C) v.template select<C, 1>(i) = esimd::block_load<T, C>(p + i);
  return v;
}
template <typename T, int N>
inline void bst(T* p, esimd::simd<T, N> v) SYCL_ESIMD_FUNCTION {
  constexpr int C = (256 / sizeof(T)) < N ? (256 / sizeof(T)) : N;
#pragma unroll
  for (int i = 0; i < N; i += C) esimd::block_store<T, C>(p + i, v.template select<C, 1>(i));
}
// N floats, L1 bypassed (data written by other Xe-cores in this kernel).
template <int N>
inline esimd::simd<float, N> ld_uc(const float* p) SYCL_ESIMD_FUNCTION {
  constexpr int C = N < 64 ? N : 64;
  esimd::simd<float, N> v;
#pragma unroll
  for (int i = 0; i < N; i += C)
    v.template select<C, 1>(i) = esimd::block_load<float, C>(
        p + i, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                 esimd::cache_hint_L2<esimd::cache_hint::cached>});
  return v;
}
template <int N>
inline void slm_st(uint32_t off, esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  constexpr int C = N < 64 ? N : 64;
#pragma unroll
  for (int i = 0; i < N; i += C) esimd::slm_block_store<float, C>(off + 4 * i, v.template select<C, 1>(i));
}
template <int N>
inline esimd::simd<float, N> slm_ld(uint32_t off) SYCL_ESIMD_FUNCTION {
  constexpr int C = N < 64 ? N : 64;
  esimd::simd<float, N> v;
#pragma unroll
  for (int i = 0; i < N; i += C) v.template select<C, 1>(i) = esimd::slm_block_load<float, C>(off + 4 * i);
  return v;
}
template <int N>
inline esimd::simd<float, N> bf16_round_v(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  u = ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16;
  return u.template bit_cast_view<float>();
}

constexpr int kXmaxT = 16;  // threads per work-group

struct XParams {
  const uint16_t* x;
  const float* xp;  // x as partial slices (deferred producer), or nullptr
  const uint8_t* w;
  const float* scale;
  void* out;
  const uint16_t* res;
  const uint16_t* gamma;
  float* part;
  uint32_t* cnt;
  size_t xp_stride;
  int ldx, ldo, ldr, out_f32, K, N, ncg, T, ks, reduce, dbg, nd, xp_parts, xp_round, out_round;
  int Mr;  // token rows present (PAD variants: <= the kernel's M; rows Mr.. are not stored)
  float eps;
};

template <int M, int NC, bool PAD>
inline void xmx_store(const XParams& p, esimd::simd<float, M * NC> y, int n0) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if constexpr (PAD)
      if (m >= p.Mr) break;
    esimd::simd<float, NC> row = y.template select<NC, 1>(m * NC);
    if (p.out_f32) {
      if (p.out_round) row = bf16_round_v<NC>(row);
      bst<float, NC>(static_cast<float*>(p.out) + static_cast<size_t>(m) * p.ldo + n0, row);
      continue;
    }
    if (p.res != nullptr) {
      esimd::simd<uint32_t, NC> r = bld<uint16_t, NC>(p.res + static_cast<size_t>(m) * p.ldr + n0);
      r <<= 16;
      row = bf16_round_v<NC>(row) + r.template bit_cast_view<float>().read();
    }
    esimd::simd<uint32_t, NC> u = row.template bit_cast_view<uint32_t>();
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;  // bf16, round to nearest even
    esimd::simd<uint16_t, NC> o = u;
    bst<uint16_t, NC>(static_cast<uint16_t*>(p.out) + static_cast<size_t>(m) * p.ldo + n0, o);
  }
}

// Sum the ks slices [ks][M][N] of column group cg in slice order and store y.
template <int M, int NC, bool PAD>
inline void xmx_final(const XParams& p, int cg) SYCL_ESIMD_FUNCTION {
  const int n0 = cg * NC;
  const size_t ss = static_cast<size_t>(M) * p.N;
  esimd::simd<float, M * NC> s = 0.f;
  constexpr int U = M * NC <= 64 ? 8 : M * NC <= 256 ? 4 : 2;
  int q = 0;
  for (; q + U <= p.ks; q += U) {
    esimd::simd<float, M * NC> v[U];
#pragma unroll
    for (int j = 0; j < U; ++j)
#pragma unroll
      for (int m = 0; m < M; ++m)
        v[j].template select<NC, 1>(m * NC) = ld_uc<NC>(p.part + (q + j) * ss + static_cast<size_t>(m) * p.N + n0);
#pragma unroll
    for (int j = 0; j < U; ++j) s += v[j];
  }
  for (; q < p.ks; ++q)
#pragma unroll
    for (int m = 0; m < M; ++m)
      s.template select<NC, 1>(m * NC) += ld_uc<NC>(p.part + q * ss + static_cast<size_t>(m) * p.N + n0);
  xmx_store<M, NC, PAD>(p, s, n0);
}

// SCOL: per-column scales; PAD: M rows run for Mr < M present (x rows clamped, extra rows not
// stored). Both are template parameters: as runtime branches they cost 0.1-0.5 us per call.
template <int M, int NC, int KT, bool SCOL, bool PAD>
struct XmxKernel {
  XParams p;
  auto get(syclex::properties_tag) const {
    return syclex::properties{sycl::ext::intel::experimental::grf_size<(NC * KT >= 4096 || M == 8 ? 256u : 128u)>};
  }
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int E = M * NC;
    // SLM: [T][E] work-group sums, then [T][M][4] norm partials
    esimd::slm_init<kXmaxT * E * 4 + kXmaxT * M * 16>();
    const int t = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int cg = wg % p.ncg, kw = wg / p.ncg;
    const int n0 = cg * NC, k0 = (kw * p.T + t) * KT;
    constexpr int NB = NC / 16, NL = KT / 32, NS = KT > 128 ? KT / 128 : 1;
    // 1. every weight load first (kept as dwords: a select on bit_cast_view<uint32_t>().read() of
    // the u8 vector was observed to apply its offset in bytes)
    esimd::simd<uint32_t, NC * 8> raw[NL];
#pragma unroll
    for (int l = 0; l < NL; ++l) {
      esimd::simd<uint8_t, NC * 32> v =
          esimd::load_2d<uint8_t, 16, 32, NB, false, true>(p.w, p.N - 1, p.K - 1, p.N - 1, n0, k0 + 32 * l);
      raw[l] = v.template bit_cast_view<uint32_t>();
    }
    // 2. scales: per 128-row block (x 256 for the decode's 2^-8), or per column (applied to the
    // thread's sum; the 256 stays in sc)
    float sc[NS];
    esimd::simd<float, NC> scv;
    if constexpr (SCOL) {
#pragma unroll
      for (int j = 0; j < NS; ++j) sc[j] = 256.0f;
      scv = bld<float, NC>(p.scale + n0);
    } else {
#pragma unroll
      for (int j = 0; j < NS; ++j) sc[j] = p.scale[static_cast<size_t>((k0 >> 7) + j) * (p.N >> 7) + (n0 >> 7)] * 256.0f;
    }
    // 3. x slice (fp32): stored bf16, or the in-order sum of a deferred producer's slices. With PAD,
    // rows Mr.. repeat row Mr - 1 (valid memory; their results are never stored).
    esimd::simd<float, KT> xf[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int mr = m;
      if constexpr (PAD) mr = m < p.Mr ? m : p.Mr - 1;
      if (p.xp != nullptr) {
        const float* src = p.xp + static_cast<size_t>(mr) * p.ldx + k0;
        esimd::simd<float, KT> a = bld<float, KT>(src);
        for (int q = 1; q < p.xp_parts; ++q) a += bld<float, KT>(src + q * p.xp_stride);
        xf[m] = p.xp_round ? bf16_round_v<KT>(a) : a;
      } else {
        esimd::simd<uint32_t, KT> u = bld<uint16_t, KT>(p.x + static_cast<size_t>(mr) * p.ldx + k0);
        u <<= 16;
        xf[m] = u.template bit_cast_view<float>().read();
      }
    }
    // 4. fused input RMSNorm: 1/rms per row and group from the whole row (L2), threads of the
    // work-group take 256-element pieces; x = bf16(x * inv * gamma)
    if (p.nd != 0) {
      esimd::simd<float, M * 4> ss = 0.f;
      for (int j = t; j < p.K / 256; j += p.T) {
        const int g = j * 256 / p.nd;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          if constexpr (PAD)
            if (m >= p.Mr) break;
          esimd::simd<uint32_t, 256> u = bld<uint16_t, 256>(p.x + static_cast<size_t>(m) * p.ldx + j * 256);
          u <<= 16;
          esimd::simd<float, 256> f = u.template bit_cast_view<float>().read();
          f = f * f;
          ss[m * 4 + g] += esimd::reduce<float>(f, std::plus<>());
        }
      }
      const uint32_t nbase = kXmaxT * E * 4;
      esimd::slm_block_store<float, M * 4>(nbase + t * M * 16, ss);
      esimd::barrier();
      esimd::simd<float, M * 4> tot = 0.f;
      for (int j = 0; j < p.T; ++j) tot += esimd::slm_block_load<float, M * 4>(nbase + j * M * 16);
      esimd::simd<float, M * 4> inv = esimd::rsqrt(tot / static_cast<float>(p.nd) + p.eps);
      esimd::simd<uint32_t, KT> gu = bld<uint16_t, KT>(p.gamma + k0);
      gu <<= 16;
      esimd::simd<float, KT> gf = gu.template bit_cast_view<float>().read();
      const int g = k0 / p.nd;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float iv = inv[m * 4 + g];
        xf[m] = bf16_round_v<KT>(xf[m] * iv * gf);
      }
    }
    esimd::simd<sycl::half, KT> xh[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xh[m] = xf[m];
    if (p.dbg & 1) {  // experiment: the loads alone
      uint32_t a = sycl::bit_cast<uint32_t>(sc[0]);
#pragma unroll
      for (int l = 0; l < NL; ++l) a ^= raw[l][0];
      if (a == 0x9E3779B9u) static_cast<uint32_t*>(p.out)[0] = a;
      return;
    }
    // 5. decode + DPAS per 16-column block, scale per 128-row block
    esimd::simd<float, E> y;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      esimd::simd<float, M * 16> acc = 0.f;
#pragma unroll
      for (int sblk = 0; sblk < NS; ++sblk) {
        esimd::simd<float, M * 16> c = 0.f;
        constexpr int LPS = NL / NS;  // 32-row loads per scale block
#pragma unroll
        for (int ll = 0; ll < LPS; ++ll)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int l = sblk * LPS + ll;
            esimd::simd<uint32_t, 64> d = raw[l].template select<64, 1>(b * 128 + h * 64);
            esimd::simd<uint32_t, 128> B;
            B.template select<64, 1>(0) = ((d << 8) & 0x80008000u) | ((d << 7) & 0x3F803F80u);
            B.template select<64, 1>(64) = (d & 0x80008000u) | ((d >> 1) & 0x3F803F80u);
            esimd::simd<sycl::half, M * 16> A;
#pragma unroll
            for (int m = 0; m < M; ++m) {
              A.template select<8, 1>(m * 16) = xh[m].template select<8, 2>(32 * l + 16 * h);
              A.template select<8, 1>(m * 16 + 8) = xh[m].template select<8, 2>(32 * l + 16 * h + 1);
            }
            c = xmx::dpas<8, M, float, float, sycl::half, sycl::half>(c, B.template bit_cast_view<sycl::half>().read(), A);
          }
        acc += c * sc[sblk];
      }
#pragma unroll
      for (int m = 0; m < M; ++m) y.template select<16, 1>(m * NC + b * 16) = acc.template select<16, 1>(m * 16);
    }
    if constexpr (SCOL) {
#pragma unroll
      for (int m = 0; m < M; ++m) y.template select<NC, 1>(m * NC) *= scv;
    }
    if (p.dbg & 2) {
      if (y[0] == 1234.5f) static_cast<float*>(p.out)[0] = y[1];
      return;
    }
    // 6. work-group sum in thread order (thread 0 continues)
    if (p.T > 1) {
      slm_st<E>(t * E * 4, y);
      esimd::barrier();
      if (t != 0) return;
      y = slm_ld<E>(0);
      for (int j = 1; j < p.T; ++j) y += slm_ld<E>(j * E * 4);
    }
    if (p.ks == 1) {
      xmx_store<M, NC, PAD>(p, y, n0);
      return;
    }
    // 7. partial slice kw, then (LastArriver) the last work-group of the column group sums them
#pragma unroll
    for (int m = 0; m < M; ++m)
      bst<float, NC>(p.part + (static_cast<size_t>(kw) * M + m) * p.N + n0, y.template select<NC, 1>(m * NC));
    if (p.reduce != static_cast<int>(Reduce::LastArriver) || (p.dbg & 4)) return;
    if (!(p.dbg & 64))  // release: the partial is in L2 before the counter moves (64: experiment, off)
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
    esimd::simd<uint32_t, 1> off = static_cast<uint32_t>(cg * kCtrStride * 4);
    esimd::simd<uint32_t, 1> one = 1u;
    esimd::simd<uint32_t, 1> old = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(p.cnt, off, one);
    if (old[0] != static_cast<uint32_t>(p.ks - 1)) return;
    esimd::simd<uint32_t, 1> zero = 0u;
    esimd::atomic_update<esimd::atomic_op::store, uint32_t, 1>(p.cnt, off, zero);  // ready for the next launch
    if (p.dbg & 128) {  // experiment: store without loading the partials
      xmx_store<M, NC, PAD>(p, y, n0);
      return;
    }
    xmx_final<M, NC, PAD>(p, cg);
  }
};

template <int M, int NC, bool PAD>
struct XmxSumKernel {  // TwoKernel reduction: one thread per column group
  XParams p;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int cg = static_cast<int>(it.get_global_id(0));
    if (cg < p.ncg) xmx_final<M, NC, PAD>(p, cg);
  }
};

template <int M, int NC, int KT, bool SCOL, bool PAD>
sycl::event launch_xmx(sycl::queue& q, const XParams& xp, std::vector<sycl::event>* evs) {
  const size_t nwg = static_cast<size_t>(xp.ncg) * xp.ks;
  auto e = q.parallel_for(sycl::nd_range<1>(nwg * xp.T, xp.T), XmxKernel<M, NC, KT, SCOL, PAD>{xp});
  if (evs) evs->push_back(e);
  if (xp.ks > 1 && xp.reduce == static_cast<int>(Reduce::TwoKernel)) {
    const size_t m = (static_cast<size_t>(xp.ncg) + 7) / 8 * 8;
    e = q.parallel_for(sycl::nd_range<1>(m, 8), XmxSumKernel<M, NC, PAD>{xp});
    if (evs) evs->push_back(e);
  }
  return e;
}

template <int V>
using ic = std::integral_constant<int, V>;

// Instantiated variants. Block scales: M = 1, 2, 4 and every (nc, kt) (the engine's decode and
// verify widths, and the tuning sweep). Per-column scales: M = 1, 2, 4, 8 exactly, 3 as 4 and
// 5..7 as 8 with PAD, kt <= 128. (An exact M = 3 kernel, DPAS repeat count 3, page-faulted on the
// B70: not instantiated.)
template <typename F>
auto dispatch_xmx(int M, int nc, int kt, bool scol, F&& f) {
  auto by_kt = [&](auto mc, auto nc_, auto sc_, auto pad_) {
    switch (kt) {
      case 32: return f(mc, nc_, ic<32>{}, sc_, pad_);
      case 64: return f(mc, nc_, ic<64>{}, sc_, pad_);
      case 128: return f(mc, nc_, ic<128>{}, sc_, pad_);
      default:
        if constexpr (decltype(nc_)::value <= 32 && !decltype(sc_)::value) return f(mc, nc_, ic<256>{}, sc_, pad_);
        else return f(mc, nc_, ic<128>{}, sc_, pad_);  // rejected by check()
    }
  };
  auto by_nc = [&](auto mc, auto sc_, auto pad_) {
    switch (nc) {
      case 16: return by_kt(mc, ic<16>{}, sc_, pad_);
      case 32: return by_kt(mc, ic<32>{}, sc_, pad_);
      default: return by_kt(mc, ic<64>{}, sc_, pad_);
    }
  };
  using F0 = std::false_type;
  using T1 = std::true_type;
  if (!scol) {
    if (M == 1) return by_nc(ic<1>{}, F0{}, F0{});
    if (M == 2) return by_nc(ic<2>{}, F0{}, F0{});
    return by_nc(ic<4>{}, F0{}, F0{});  // M = 4 (others rejected by check())
  }
  switch (M) {
    case 1: return by_nc(ic<1>{}, T1{}, F0{});
    case 2: return by_nc(ic<2>{}, T1{}, F0{});
    case 3: return by_nc(ic<4>{}, T1{}, T1{});
    case 4: return by_nc(ic<4>{}, T1{}, F0{});
    case 8: return by_nc(ic<8>{}, T1{}, F0{});
    default: return by_nc(ic<8>{}, T1{}, T1{});
  }
}

template <typename F>
auto dispatch(int M, int wgs, int rpl, int cw, F&& f) {
  auto by_rpl = [&](auto mc, auto wc, auto cc) {
    switch (rpl) {
      case 4: return f(mc, wc, ic<4>{}, cc);
      case 8: return f(mc, wc, ic<8>{}, cc);
      case 16: return f(mc, wc, ic<16>{}, cc);
      default: return f(mc, wc, ic<32>{}, cc);
    }
  };
  auto by_wgs = [&](auto mc, auto cc) {
    switch (wgs) {
      case 64: return by_rpl(mc, ic<64>{}, cc);
      case 128: return by_rpl(mc, ic<128>{}, cc);
      case 256: return by_rpl(mc, ic<256>{}, cc);
      default: return by_rpl(mc, ic<512>{}, cc);
    }
  };
  if (M == 1) return cw == 32 ? by_wgs(ic<1>{}, ic<32>{}) : by_wgs(ic<1>{}, ic<16>{});
  if (M == 2) return by_wgs(ic<2>{}, ic<16>{});
  return by_wgs(ic<4>{}, ic<16>{});
}

// ---- decomposition kernels -----------------------------------------------------------------

template <int BPL, int NL>
struct LoadKernel {
  const uint8_t* p;
  const float* s;
  uint32_t ns, L;
  uint32_t* sink;
  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              sycl::ext::intel::experimental::grf_size<(NL * BPL > 256 ? 256u : 128u)>};
  }
  void operator()(sycl::nd_item<1> it) const {
    const uint32_t g = static_cast<uint32_t>(it.get_global_id(0));
    constexpr int V = BPL / 16;
    sycl::uint4 v[NL][V];
#pragma unroll
    for (int i = 0; i < NL; ++i)
#pragma unroll
      for (int u = 0; u < V; ++u) v[i][u] = ld16(p + (static_cast<size_t>(i) * L + g) * BPL + 16 * u);
    uint32_t a = g < ns ? sycl::bit_cast<uint32_t>(s[g]) : 0u;
#pragma unroll
    for (int i = 0; i < NL; ++i)
#pragma unroll
      for (int u = 0; u < V; ++u) a ^= v[i][u][0] ^ v[i][u][1] ^ v[i][u][2] ^ v[i][u][3];
    if (a == 0x9E3779B9u) sink[0] = a;
  }
};

template <int BPL>
sycl::event load_bpl(sycl::queue& q, const uint8_t* p, int nl, const float* s, uint32_t ns, const LoadCfg& c,
                     uint32_t* sink) {
  const sycl::nd_range<1> r(static_cast<size_t>(c.nwg) * c.wgs, c.wgs);
  const uint32_t L = static_cast<uint32_t>(c.nwg) * c.wgs;
  switch (nl) {
    case 1: return q.parallel_for(r, LoadKernel<BPL, 1>{p, s, ns, L, sink});
    case 2: return q.parallel_for(r, LoadKernel<BPL, 2>{p, s, ns, L, sink});
    case 4: return q.parallel_for(r, LoadKernel<BPL, 4>{p, s, ns, L, sink});
    case 8: return q.parallel_for(r, LoadKernel<BPL, 8>{p, s, ns, L, sink});
    case 16: return q.parallel_for(r, LoadKernel<BPL, 16>{p, s, ns, L, sink});
    default: return q.parallel_for(r, LoadKernel<BPL, 32>{p, s, ns, L, sink});
  }
}

struct EmptyKernel {
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1>) const {}
};

}  // namespace

int rows_per_wg(const Config& c) { return c.xmx ? c.kt * c.tpw : c.wgs / (c.bn / c.cw) * c.rpl; }
int k_slices(const Desc& d, const Config& c) { return d.K / rows_per_wg(c); }
static int col_groups(const Desc& d, const Config& c) { return d.N / (c.xmx ? c.nc : c.bn); }
int num_wgs(const Desc& d, const Config& c) { return col_groups(d, c) * k_slices(d, c); }

int padded_m(const Desc& d, const Config& c) {
  if (!c.xmx || !d.scale_per_col) return d.M;
  return d.M == 3 ? 4 : d.M <= 4 ? d.M : 8;
}

std::string check(const Desc& d, const Config& c) {
  if (c.xmx) {
    if (d.scale_per_col ? (d.M < 1 || d.M > 8) : (d.M != 1 && d.M != 2 && d.M != 4))
      return "M must be 1, 2 or 4 (block scales) or 1 .. 8 (per-column scales)";
    if (d.scale_per_col && c.kt > 128) return "per-column scales: kt <= 128";
    if ((d.xp != nullptr || c.reduce == Reduce::Defer) && padded_m(d, c) != d.M)
      return "deferred slices need an unpadded M";
    if (c.nc != 16 && c.nc != 32 && c.nc != 64) return "nc";
    if (c.kt != 32 && c.kt != 64 && c.kt != 128 && !(c.kt == 256 && c.nc <= 32)) return "kt";
    if (c.tpw < 1 || c.tpw > kXmaxT) return "tpw";
    if (d.N % c.nc != 0 || d.N < 64 || d.K % 32 != 0) return "N/K alignment";
    if (!d.scale_per_col && (d.N % 128 != 0 || d.K % 128 != 0)) return "block scales need N, K % 128";
    if (d.K % (c.kt * c.tpw) != 0) return "K % (kt * tpw)";
    if (d.norm_gamma != nullptr && (d.norm_d % 256 != 0 || d.K % d.norm_d != 0 || d.K / d.norm_d > 4 ||
                                    d.norm_d % c.kt != 0 || d.xp != nullptr))
      return "norm_d";
    if (d.xp != nullptr && d.xp_parts < 1) return "xp_parts";
    if (d.residual != nullptr && d.out_f32) return "residual needs bf16 out";
    if (c.reduce == Reduce::Atomic) return "xmx: no atomic reduction";
    if (c.reduce == Reduce::Defer && d.residual != nullptr) return "defer: no residual";
    if (reinterpret_cast<uintptr_t>(d.w) % 64 != 0) return "w must be 64 B aligned";
    return "";
  }
  if (d.M != 1 && d.M != 2 && d.M != 4) return "M must be 1, 2 or 4";
  if (d.xp != nullptr || c.reduce == Reduce::Defer) return "simt: no deferred slices";
  if (c.wgs != 64 && c.wgs != 128 && c.wgs != 256 && c.wgs != 512) return "wgs";
  if (c.rpl != 4 && c.rpl != 8 && c.rpl != 16 && c.rpl != 32) return "rpl";
  if (c.cw != 16 && !(c.cw == 32 && d.M == 1)) return "cw (32 only for M = 1)";
  if (c.bn < c.cw || c.bn % c.cw != 0 || c.bn / c.cw > c.wgs || (c.wgs % (c.bn / c.cw)) != 0) return "bn vs cw/wgs";
  if ((c.bn & (c.bn - 1)) != 0 && c.bn % 128 != 0) return "bn";
  if (d.N % c.bn != 0 || d.N % 128 != 0 || d.K % 128 != 0) return "N/K alignment";
  const int bk = rows_per_wg(c);
  if (bk > d.K || d.K % bk != 0) return "K % BK";
  if (static_cast<size_t>(slm_red(d.M, c.wgs, c.cw) + slm_norm(d.M, c.wgs)) * 4 > 64 * 1024) return "SLM";
  if (d.norm_gamma != nullptr && (d.norm_d % 512 != 0 || d.K % d.norm_d != 0 || d.K / d.norm_d > 4)) return "norm_d";
  if (d.residual != nullptr && d.out_f32) return "residual needs bf16 out";
  if (c.reduce == Reduce::Atomic && k_slices(d, c) > 1 && (!d.out_f32 || d.residual)) return "atomic needs plain f32 out";
  if (num_wgs(d, c) > 65535) return "too many work-groups";
  return "";
}

Config choose(int M, int K, int N) {
  // XMX path. Exact entries come from the card-0 sweeps (test_gemv_small sweep, M=1 and M=4,
  // 2026-12-06); everything else uses a heuristic aiming at 64+ work-groups.
  struct Tuned {
    int K, N, nc1, kt1, t1, nc4, kt4, t4;
  };
  static constexpr Tuned kTuned[] = {
      {2048, 128, 32, 64, 4, 32, 64, 4},     {2048, 256, 32, 64, 4, 32, 64, 8},
      {8192, 256, 32, 128, 8, 32, 64, 16},   {256, 8192, 32, 64, 4, 32, 64, 4},
      {2048, 2048, 32, 128, 16, 32, 128, 16}, {2048, 1024, 32, 128, 16, 32, 128, 16},
      {512, 2048, 32, 64, 8, 32, 64, 8},     {2048, 6144, 64, 32, 8, 64, 32, 4},
      {2048, 4608, 64, 32, 8, 64, 32, 4},    {2048, 640, 32, 128, 16, 32, 128, 16},
  };
  Desc d;
  d.M = M;
  d.K = K;
  d.N = N;
  d.scale_per_col = true;  // the looser shape rules; block scales additionally need N, K % 128
  Config c;
  c.xmx = true;
  for (const Tuned& t : kTuned)
    if (t.K == K && t.N == N) {
      c.nc = M == 1 ? t.nc1 : t.nc4;
      c.kt = M == 1 ? t.kt1 : t.kt4;
      c.tpw = M == 1 ? t.t1 : t.t4;
      // With 512+ split-K work-groups (2048x4608, 2048x6144) a separate sum kernel is ~1 us
      // cheaper than the last arriver; below that the last arriver wins (test_gemv_small reduce).
      if (k_slices(d, c) > 1 && num_wgs(d, c) >= 512) c.reduce = Reduce::TwoKernel;
      if (check(d, c).empty()) return c;
    }
  c.nc = N % 32 == 0 ? 32 : 16;
  c.kt = K <= 512 ? 64 : 128;
  while (c.kt > 32 && K % c.kt != 0) c.kt /= 2;
  if (N % c.nc == 0 && K % c.kt == 0) {
    const int ncg = N / c.nc;
    c.tpw = 16;
    // Fewer threads along K (more K slices) while there are too few work-groups.
    while (c.tpw > 1 && (K % (c.kt * c.tpw) != 0 || ncg * (K / (c.kt * c.tpw)) < 64)) c.tpw /= 2;
    if (check(d, c).empty()) return c;
  }
  // SIMT fallback.
  c = Config();
  c.wgs = 256;
  c.rpl = 8;
  c.cw = 16;
  c.bn = N >= 256 ? 256 : N;
  while (!check(d, c).empty() && c.rpl > 4) c.rpl /= 2;
  return c;
}

std::string describe(const Config& c) {
  std::ostringstream s;
  if (c.xmx) {
    s << "xmx" << c.nc << "x" << c.kt << "/t" << c.tpw
      << (c.reduce == Reduce::TwoKernel ? "/2k" : c.reduce == Reduce::Defer ? "/defer" : "");
    return s.str();
  }
  s << c.wgs << "x" << c.rpl << "r" << (c.cw == 32 ? "w" : "") << "/bn" << c.bn
    << (c.reduce == Reduce::TwoKernel ? "/2k" : c.reduce == Reduce::Atomic ? "/atomic" : "");
  return s.str();
}

size_t scratch_floats(const Desc& d, const Config& c) {
  return static_cast<size_t>(k_slices(d, c)) * padded_m(d, c) * d.N;
}
size_t counter_words(const Desc& d, const Config& c) { return static_cast<size_t>(col_groups(d, c)) * kCtrStride; }

sycl::event run(sycl::queue& q, const Desc& d, const Config& c, float* scratch, uint32_t* counters,
                std::vector<sycl::event>* events) {
  const std::string why = check(d, c);
  if (!why.empty()) throw std::invalid_argument("gemv_small: " + why);
  KParams kp{};
  kp.x = d.x;
  kp.w = d.w;
  kp.scale = d.scale;
  kp.out = d.out;
  kp.gamma = d.norm_gamma;
  kp.res = d.residual;
  kp.part = scratch;
  kp.cnt = counters;
  kp.ldx = d.ldx;
  kp.ldo = d.ldo;
  kp.ldr = d.ldr;
  kp.out_f32 = d.out_f32 ? 1 : 0;
  kp.out_round = d.out_round ? 1 : 0;
  kp.K = d.K;
  kp.N = d.N;
  kp.bn = c.bn;
  kp.nb = d.N / c.bn;
  kp.ks = k_slices(d, c);
  kp.nd = d.norm_gamma ? d.norm_d : 0;
  kp.reduce = static_cast<int>(c.reduce);
  kp.scol = d.scale_per_col ? 1 : 0;
  kp.eps = d.norm_eps;
  static const int dbg = [] {
    const char* v = std::getenv("CROCINFER_GS_DBG");
    return v ? std::atoi(v) : 0;
  }();
  kp.dbg = dbg;
  kp.ts = d.debug_ts;
  if ((dbg & 16) && d.debug_ts == nullptr) kp.dbg &= ~16;
  if (c.xmx) {
    XParams xp{};
    xp.x = d.x;
    xp.xp = d.xp;
    xp.xp_parts = d.xp_parts;
    xp.xp_stride = d.xp_stride;
    xp.xp_round = d.xp_round ? 1 : 0;
    xp.w = d.w;
    xp.scale = d.scale;
    xp.out = d.out;
    xp.res = d.residual;
    xp.gamma = d.norm_gamma;
    xp.nd = d.norm_gamma ? d.norm_d : 0;
    xp.eps = d.norm_eps;
    xp.part = scratch;
    xp.cnt = counters;
    xp.ldx = d.ldx;
    xp.ldo = d.ldo;
    xp.ldr = d.ldr;
    xp.out_f32 = d.out_f32 ? 1 : 0;
    xp.out_round = d.out_round ? 1 : 0;
    xp.K = d.K;
    xp.N = d.N;
    xp.ncg = d.N / c.nc;
    xp.T = c.tpw;
    xp.ks = d.K / (c.kt * c.tpw);
    xp.reduce = static_cast<int>(c.reduce);
    xp.Mr = d.M;
    xp.dbg = dbg;
    return dispatch_xmx(d.M, c.nc, c.kt, d.scale_per_col, [&](auto mc, auto nc_, auto kc, auto sc_, auto pad_) {
      return launch_xmx<decltype(mc)::value, decltype(nc_)::value, decltype(kc)::value, decltype(sc_)::value,
                        decltype(pad_)::value>(q, xp, events);
    });
  }
  if (kp.ks > 1 && c.reduce == Reduce::Atomic)
    for (int m = 0; m < d.M; ++m) q.memset(static_cast<float*>(d.out) + static_cast<size_t>(m) * d.ldo, 0, d.N * 4);
  const int nwg = num_wgs(d, c);
  return dispatch(d.M, c.wgs, c.rpl, c.cw, [&](auto mc, auto wc, auto rc, auto cc) {
    return launch<decltype(mc)::value, decltype(wc)::value, decltype(rc)::value, decltype(cc)::value>(q, kp, nwg, events);
  });
}

sycl::event empty_kernel(sycl::queue& q, int nwg, int wgs) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * wgs, wgs), EmptyKernel{});
}

bool load_cfg_ok(size_t bytes, const LoadCfg& c) {
  const size_t per = static_cast<size_t>(c.nwg) * c.wgs * c.bpl;
  if (c.bpl != 16 && c.bpl != 32 && c.bpl != 64) return false;
  if (bytes % per != 0) return false;
  const size_t nl = bytes / per;
  if (nl * c.bpl > 1024) return false;  // beyond that the loads spill
  return nl == 1 || nl == 2 || nl == 4 || nl == 8 || nl == 16 || nl == 32;
}

sycl::event load_only(sycl::queue& q, const uint8_t* p, size_t bytes, const float* s, size_t sbytes, const LoadCfg& c,
                      uint32_t* sink) {
  if (!load_cfg_ok(bytes, c)) throw std::invalid_argument("load_only: bad config");
  const int nl = static_cast<int>(bytes / (static_cast<size_t>(c.nwg) * c.wgs * c.bpl));
  const uint32_t ns = static_cast<uint32_t>(sbytes / 4);
  switch (c.bpl) {
    case 16: return load_bpl<16>(q, p, nl, s, ns, c, sink);
    case 32: return load_bpl<32>(q, p, nl, s, ns, c, sink);
    default: return load_bpl<64>(q, p, nl, s, ns, c, sink);
  }
}

}  // namespace crocinfer::gemv_small

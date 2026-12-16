// SPDX-License-Identifier: Apache-2.0
// Decode GEMV with BF16 weights, see include/b70/gemv_kn.h.
#include "b70/gemv_kn.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace b70::gemv_kn {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

template <typename T>
using dev_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

constexpr int kCtrStride = 64;  // uint32 between counters: 256 B, one L2 line each (same-line atomics serialise)
constexpr int kMaxT = 16;       // XMX threads per work-group

inline uint32_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (finite inputs)
  return u >> 16;
}

// ---- XMX path (ESIMD: one work-item = one hardware thread) ------------------------------------

// Block load / store of N elements in pieces of at most 256 B (larger single block_store calls
// were observed to write only part of the data, see gemv_small.cpp).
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

struct XParams {
  const uint16_t* x;
  const uint16_t* w;
  void* out;
  float* part;
  uint32_t* cnt;
  int ldx, ldo, out_f32, K, N, ncg, T, ks, reduce;
  int Mr;  // token rows present (PAD variants: < the kernel's M; rows Mr.. are not stored)
};

template <int M, int NC, bool PAD>
inline void xmx_store(const XParams& p, esimd::simd<float, M * NC> y, int n0) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if constexpr (PAD)
      if (m >= p.Mr) break;
    esimd::simd<float, NC> row = y.template select<NC, 1>(m * NC);
    if (p.out_f32) {
      bst<float, NC>(static_cast<float*>(p.out) + static_cast<size_t>(m) * p.ldo + n0, row);
      continue;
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

constexpr int xmx_bytes(int M, int NC, int KT) { return 2 * NC * KT + 2 * M * KT + 4 * M * NC; }

template <int M, int NC, int KT, bool PAD>
struct XmxKernel {
  XParams p;
  auto get(syclex::properties_tag) const {
    return syclex::properties{sycl::ext::intel::experimental::grf_size<(xmx_bytes(M, NC, KT) > 6144 ? 256u : 128u)>};
  }
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int E = M * NC;
    esimd::slm_init<kMaxT * E * 4>();
    const int t = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int cg = wg % p.ncg, kw = wg / p.ncg;
    const int n0 = cg * NC, k0 = (kw * p.T + t) * KT;
    // A message is 32 rows x MW columns (BPM blocks of 16; the transformed 2D load is <= 64 B wide).
    constexpr int BPM = NC >= 32 ? 2 : 1, MW = 16 * BPM, NMSG = NC / MW, NL = KT / 32;
    constexpr int MD = 16 * MW;  // dwords per message
    // 1. every weight load first (kept as dwords, see gemv_small.cpp)
    esimd::simd<uint32_t, MD> raw[NL][NMSG];
#pragma unroll
    for (int l = 0; l < NL; ++l)
#pragma unroll
      for (int j = 0; j < NMSG; ++j) {
        esimd::simd<uint16_t, 2 * MD> v = esimd::load_2d<uint16_t, 16, 32, BPM, false, true>(
            p.w, 2 * p.N - 1, p.K - 1, 2 * p.N - 1, n0 + MW * j, k0 + 32 * l);
        raw[l][j] = v.template bit_cast_view<uint32_t>();
      }
    // 2. x slice (bf16 as stored); with PAD, rows Mr.. repeat row Mr - 1 (never stored)
    esimd::simd<uint16_t, KT> xs[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int mr = m;
      if constexpr (PAD) mr = m < p.Mr ? m : p.Mr - 1;
      xs[m] = bld<uint16_t, KT>(p.x + static_cast<size_t>(mr) * p.ldx + k0);
    }
    // 3. DPAS (8 x M x 16, bf16 x bf16 -> fp32) per 16-row chunk and 16-column block
    esimd::simd<float, M * 16> acc[NC / 16];
#pragma unroll
    for (int b = 0; b < NC / 16; ++b) acc[b] = 0.f;
#pragma unroll
    for (int l = 0; l < NL; ++l)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<uint16_t, M * 16> A;
#pragma unroll
        for (int m = 0; m < M; ++m) A.template select<16, 1>(m * 16) = xs[m].template select<16, 1>(32 * l + 16 * h);
        esimd::simd<bf16, M * 16> Ab = A.template bit_cast_view<bf16>().read();
#pragma unroll
        for (int b = 0; b < NC / 16; ++b) {
          esimd::simd<uint32_t, 128> B = raw[l][b / BPM].template select<128, 1>((b % BPM) * 256 + h * 128);
          acc[b] = xmx::dpas<8, M, float, float, bf16, bf16>(acc[b], B.template bit_cast_view<bf16>().read(), Ab);
        }
      }
    esimd::simd<float, E> y;
#pragma unroll
    for (int b = 0; b < NC / 16; ++b)
#pragma unroll
      for (int m = 0; m < M; ++m) y.template select<16, 1>(m * NC + b * 16) = acc[b].template select<16, 1>(m * 16);
    // 4. work-group sum in thread order (thread 0 continues)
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
    // 5. partial slice kw, then (LastArriver) the last work-group of the column group sums them
#pragma unroll
    for (int m = 0; m < M; ++m)
      bst<float, NC>(p.part + (static_cast<size_t>(kw) * M + m) * p.N + n0, y.template select<NC, 1>(m * NC));
    if (p.reduce != static_cast<int>(Reduce::LastArriver)) return;
    // release: the partial is in L2 before the counter moves
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::tile>();
    esimd::simd<uint32_t, 1> off = static_cast<uint32_t>(cg * kCtrStride * 4);
    esimd::simd<uint32_t, 1> one = 1u;
    esimd::simd<uint32_t, 1> old = esimd::atomic_update<esimd::atomic_op::add, uint32_t, 1>(p.cnt, off, one);
    if (old[0] != static_cast<uint32_t>(p.ks - 1)) return;
    esimd::simd<uint32_t, 1> zero = 0u;
    esimd::atomic_update<esimd::atomic_op::store, uint32_t, 1>(p.cnt, off, zero);  // ready for the next launch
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

template <int M, int NC, int KT, bool PAD>
sycl::event launch_xmx(sycl::queue& q, const XParams& xp, std::vector<sycl::event>* evs) {
  const size_t nwg = static_cast<size_t>(xp.ncg) * xp.ks;
  auto e = q.parallel_for(sycl::nd_range<1>(nwg * xp.T, xp.T), XmxKernel<M, NC, KT, PAD>{xp});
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

// Instantiated: M = 1, 2, 4, 8 (3 as 4 and 5 .. 7 as 8 with PAD) x (nc, kt) with nc * kt <= 4096.
template <typename F>
auto dispatch_xmx(int M, int nc, int kt, F&& f) {
  auto by_kt = [&](auto mc, auto nc_, auto pad_) {
    constexpr int NC = decltype(nc_)::value;
    switch (kt) {
      case 32: return f(mc, nc_, ic<32>{}, pad_);
      case 64: return f(mc, nc_, ic<64>{}, pad_);
      case 128:
        if constexpr (NC <= 32) return f(mc, nc_, ic<128>{}, pad_);
        else return f(mc, nc_, ic<64>{}, pad_);  // rejected by check()
      default:
        if constexpr (NC <= 16) return f(mc, nc_, ic<256>{}, pad_);
        else return f(mc, nc_, ic<64>{}, pad_);  // rejected by check()
    }
  };
  auto by_nc = [&](auto mc, auto pad_) {
    switch (nc) {
      case 16: return by_kt(mc, ic<16>{}, pad_);
      case 32: return by_kt(mc, ic<32>{}, pad_);
      default: return by_kt(mc, ic<64>{}, pad_);
    }
  };
  using F0 = std::false_type;
  using T1 = std::true_type;
  switch (M) {
    case 1: return by_nc(ic<1>{}, F0{});
    case 2: return by_nc(ic<2>{}, F0{});
    case 3: return by_nc(ic<4>{}, T1{});
    case 4: return by_nc(ic<4>{}, F0{});
    case 8: return by_nc(ic<8>{}, F0{});
    default: return by_nc(ic<8>{}, T1{});
  }
}

// ---- SIMT skinny path ------------------------------------------------------------------------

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
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }
inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

struct SParams {
  const uint16_t* x;
  const uint16_t* w;
  void* out;
  float* part;
  uint32_t* cnt;
  size_t chunks;  // K * N / 8
  int ldx, ldo, out_f32, N, lgN, Mr, nwg;
};

// The weight as a flat array of 8-element (16 B) chunks: chunk c covers elements 8c .. 8c + 7, i.e.
// rows (8c + j) / N, columns (8c + j) % N. Lane lid of a work-group of WGS lanes reads chunks
// base + i * WGS + lid; WGS * 8 is a multiple of N, so a lane's columns never change: element j is
// column 8 * (lid % (N / 8)) + j for N >= 8 (NN = 0), column j % NN for N = NN < 8.
template <int M, int NN, int RPL>
struct SkinnyKernel {
  SParams p;
  sycl::local_accessor<float, 1> slm_acc;
  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }
  void operator()(sycl::nd_item<1> it) const {
    float* slm = slm_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
    auto grp = it.get_group();
    auto sg = it.get_sub_group();
    const int lid = static_cast<int>(it.get_local_id(0));
    const int WGS = static_cast<int>(it.get_local_range(0));
    const int wg = static_cast<int>(it.get_group(0));
    const size_t base = static_cast<size_t>(wg) * RPL * WGS + lid;
    constexpr int RPC = NN > 0 ? 8 / NN : 1;  // token-row elements of x per chunk
    // 1. all weight loads, then the x values they need
    sycl::uint4 wv[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      const size_t ch = base + static_cast<size_t>(i) * WGS;
      wv[i] = ch < p.chunks ? *reinterpret_cast<const sycl::uint4*>(p.w + ch * 8) : sycl::uint4(0, 0, 0, 0);
    }
    float xv[M][RPL][RPC];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const int mr = m < p.Mr ? m : p.Mr - 1;
      const uint16_t* xr = p.x + static_cast<size_t>(mr) * p.ldx;
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const size_t ch = base + static_cast<size_t>(i) * WGS;
        const size_t row0 = (ch * 8) >> p.lgN;
#pragma unroll
        for (int r = 0; r < RPC; ++r) xv[m][i][r] = ch < p.chunks ? bf16_to_float(xr[row0 + r]) : 0.f;
      }
    }
    // 2. products in fp32, element order fixed
    float acc[M][8];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[m][j] = 0.f;
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      float wf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        wf[2 * e] = bf16_lo(wv[i][e]);
        wf[2 * e + 1] = bf16_hi(wv[i][e]);
      }
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = sycl::fma(wf[j], xv[m][i][NN > 0 ? j / NN : 0], acc[m][j]);
    }
    constexpr int W = NN > 0 ? NN : 8;  // valid accumulator slots per lane
    if constexpr (NN > 0) {
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = NN; j < 8; ++j) acc[m][j % NN] += acc[m][j];
    }
    // 3. lanes with the same columns: butterfly over lid bits >= G inside the sub-group
    const int G = NN > 0 ? 1 : (p.N >> 3);  // lanes per column period (<= 8)
    for (int x = G; x < 16; x <<= 1)
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < W; ++j) acc[m][j] += sycl::permute_group_by_xor(sg, acc[m][j], x);
    const int NW = NN > 0 ? NN : p.N;  // outputs per token row
    const int S = WGS / 16, sgi = static_cast<int>(sg.get_group_linear_id());
    const int sgl = static_cast<int>(sg.get_local_linear_id());
    if (sgl < G) {
      const int col0 = NN > 0 ? 0 : 8 * sgl;
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < W; ++j) slm[(sgi * M + m) * NW + col0 + j] = acc[m][j];
    }
    sycl::group_barrier(grp);
    // 4. sub-group sets in order; one work-group: store, else slice + last arriver
    const int O = M * NW;
    for (int o = lid; o < O; o += WGS) {
      float s = 0.f;
      for (int q = 0; q < S; ++q) s += slm[q * O + o];
      if (p.nwg == 1) {
        if (o / NW < p.Mr) {
          const size_t idx = static_cast<size_t>(o / NW) * p.ldo + o % NW;
          if (p.out_f32) static_cast<float*>(p.out)[idx] = s;
          else static_cast<uint16_t*>(p.out)[idx] = static_cast<uint16_t>(float_to_bf16(s));
        }
      } else {
        p.part[static_cast<size_t>(wg) * O + o] = s;
      }
    }
    if (p.nwg == 1) return;
    release_lanes();
    sycl::group_barrier(grp);
    uint32_t last = 0;
    if (lid == 0) {
      dev_atomic<uint32_t> ctr(p.cnt[0]);
      const uint32_t old = ctr.fetch_add(1u);
      last = old == static_cast<uint32_t>(p.nwg - 1) ? 1u : 0u;
      if (last) ctr.store(0u);  // ready for the next launch
    }
    last = sycl::group_broadcast(grp, last, 0);
    if (!last) return;
    if (sgi == 0) acquire_l1();
    sycl::group_barrier(grp);
    for (int o = lid; o < O; o += WGS) {
      if (o / NW >= p.Mr) continue;
      float s = 0.f;
      int q = 0;
      for (; q + 8 <= p.nwg; q += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = p.part[static_cast<size_t>(q + u) * O + o];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += v[u];
      }
      for (; q < p.nwg; ++q) s += p.part[static_cast<size_t>(q) * O + o];
      const size_t idx = static_cast<size_t>(o / NW) * p.ldo + o % NW;
      if (p.out_f32) static_cast<float*>(p.out)[idx] = s;
      else static_cast<uint16_t*>(p.out)[idx] = static_cast<uint16_t>(float_to_bf16(s));
    }
  }
};

int ilog2(int n) {
  int l = 0;
  while ((1 << l) < n) ++l;
  return l;
}
bool pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }
int simt_outputs(const Desc& d) { return padded_m(d.M) * d.N; }
size_t simt_slm_floats(const Desc& d, const Config& c) { return static_cast<size_t>(c.wgs / 16) * simt_outputs(d); }

template <int M, int NN, int RPL>
sycl::event launch_simt(sycl::queue& q, const SParams& sp, int wgs, size_t slm_floats, std::vector<sycl::event>* evs) {
  auto e = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sp.nwg) * wgs, wgs), SkinnyKernel<M, NN, RPL>{sp, slm});
  });
  if (evs) evs->push_back(e);
  return e;
}

template <typename F>
auto dispatch_simt(int M, int N, int rpl, F&& f) {
  auto by_rpl = [&](auto mc, auto nn) {
    switch (rpl) {
      case 1: return f(mc, nn, ic<1>{});
      case 2: return f(mc, nn, ic<2>{});
      case 4: return f(mc, nn, ic<4>{});
      default: return f(mc, nn, ic<8>{});
    }
  };
  auto by_n = [&](auto mc) {
    switch (N) {
      case 1: return by_rpl(mc, ic<1>{});
      case 2: return by_rpl(mc, ic<2>{});
      case 4: return by_rpl(mc, ic<4>{});
      default: return by_rpl(mc, ic<0>{});
    }
  };
  switch (padded_m(M)) {
    case 1: return by_n(ic<1>{});
    case 2: return by_n(ic<2>{});
    case 4: return by_n(ic<4>{});
    default: return by_n(ic<8>{});
  }
}

}  // namespace

int padded_m(int M) { return M <= 2 ? M : M <= 4 ? 4 : 8; }

int k_slices(const Desc& d, const Config& c) {
  if (c.xmx) return d.K / (c.kt * c.tpw);
  const size_t chunks = static_cast<size_t>(d.K) * d.N / 8, per = static_cast<size_t>(c.wgs) * c.rpl;
  return static_cast<int>((chunks + per - 1) / per);
}
int num_wgs(const Desc& d, const Config& c) { return c.xmx ? (d.N / c.nc) * k_slices(d, c) : k_slices(d, c); }

std::string check(const Desc& d, const Config& c) {
  if (d.M < 1 || d.M > 8) return "M must be 1 .. 8";
  if (d.K <= 0 || d.N <= 0) return "empty shape";
  if (d.ldx < d.K || d.ldx % 2 != 0) return "ldx";
  if (d.ldo < d.N) return "ldo";
  if (c.xmx) {
    if (c.nc != 16 && c.nc != 32 && c.nc != 64) return "nc";
    if (c.kt != 32 && c.kt != 64 && c.kt != 128 && c.kt != 256) return "kt";
    if (c.nc * c.kt > 4096) return "nc * kt <= 4096";
    if (xmx_bytes(padded_m(d.M), c.nc, c.kt) > 12288) return "registers (M x nc x kt)";
    if (c.tpw < 1 || c.tpw > kMaxT) return "tpw";
    if (d.N < 32 || d.N % c.nc != 0 || d.K % 32 != 0) return "N/K alignment (N >= 32, N % nc, K % 32)";
    if (d.K % (c.kt * c.tpw) != 0) return "K % (kt * tpw)";
    if (reinterpret_cast<uintptr_t>(d.w) % 64 != 0) return "w must be 64 B aligned";
    if (static_cast<size_t>(d.ldx) * 2 % 4 != 0) return "ldx";
    if (static_cast<size_t>(num_wgs(d, c)) * c.tpw > (size_t(1) << 31)) return "grid";
    return "";
  }
  if (!pow2(d.N) || d.N > 64) return "simt: N must be a power of two <= 64";
  if (static_cast<size_t>(d.K) * d.N % 8 != 0) return "simt: K * N % 8";
  if (c.wgs != 64 && c.wgs != 128 && c.wgs != 256 && c.wgs != 512) return "wgs";
  if (c.rpl != 1 && c.rpl != 2 && c.rpl != 4 && c.rpl != 8) return "rpl";
  if (simt_slm_floats(d, c) * 4 > 64 * 1024) return "SLM";
  if (reinterpret_cast<uintptr_t>(d.w) % 16 != 0) return "w must be 16 B aligned";
  if (k_slices(d, c) > 65535) return "too many work-groups";
  return "";
}

Config choose(int M, int K, int N) {
  Desc d;
  d.M = M;
  d.K = K;
  d.N = N;
  d.ldx = K;
  d.ldo = N;
  d.w = reinterpret_cast<const uint16_t*>(uintptr_t(4096));  // aligned placeholder for check()
  // Tuned (test_gemv_kn sweep on card 1, 2026-12-16): M = 1 and M = 4 entries; M = 2 uses the
  // M = 1 tile, M >= 5 the M = 4 tile (registers permitting).
  struct Tuned {
    int K, N, nc1, kt1, t1, nc4, kt4, t4;
  };
  static constexpr Tuned kTuned[] = {
      {0, 0, 0, 0, 0, 0, 0, 0},
  };
  Config c;
  c.xmx = true;
  for (const Tuned& t : kTuned)
    if (t.K == K && t.N == N) {
      c.nc = M <= 2 ? t.nc1 : t.nc4;
      c.kt = M <= 2 ? t.kt1 : t.kt4;
      c.tpw = M <= 2 ? t.t1 : t.t4;
      while (xmx_bytes(padded_m(M), c.nc, c.kt) > 12288 && c.kt > 32) {
        c.kt /= 2;
        c.tpw = std::min(kMaxT, c.tpw * 2);
      }
      if (check(d, c).empty()) return c;
    }
  // Heuristic: 32-column tiles, 128 rows per thread, as many threads per work-group as keep 64+
  // work-groups in flight.
  if (N >= 32 && N % 16 == 0 && K % 32 == 0) {
    c.nc = N % 32 == 0 ? 32 : 16;
    c.kt = 128;
    while (c.kt > 32 && (K % c.kt != 0 || xmx_bytes(padded_m(M), c.nc, c.kt) > 12288)) c.kt /= 2;
    const int ncg = N / c.nc;
    c.tpw = 16;
    while (c.tpw > 1 && (K % (c.kt * c.tpw) != 0 || ncg * (K / (c.kt * c.tpw)) < 64)) c.tpw /= 2;
    if (check(d, c).empty()) return c;
  }
  // Skinny: SIMT, about 8 KB of weights per work-group.
  c = Config();
  c.xmx = false;
  c.wgs = 128;
  c.rpl = 4;
  return c;
}

std::string describe(const Config& c) {
  std::ostringstream s;
  if (c.xmx)
    s << "xmx" << c.nc << "x" << c.kt << "/t" << c.tpw << (c.reduce == Reduce::TwoKernel ? "/2k" : "");
  else
    s << "simt" << c.wgs << "x" << c.rpl;
  return s.str();
}

size_t scratch_floats(const Desc& d, const Config& c) {
  if (c.xmx) return k_slices(d, c) > 1 ? static_cast<size_t>(k_slices(d, c)) * padded_m(d.M) * d.N : 0;
  return k_slices(d, c) > 1 ? static_cast<size_t>(k_slices(d, c)) * simt_outputs(d) : 0;
}
size_t counter_words(const Desc& d, const Config& c) {
  return c.xmx ? static_cast<size_t>(d.N / c.nc) * kCtrStride : kCtrStride;
}

sycl::event run(sycl::queue& q, const Desc& d, const Config& c, float* scratch, uint32_t* counters,
                std::vector<sycl::event>* events) {
  const std::string why = check(d, c);
  if (!why.empty()) throw std::invalid_argument("gemv_kn: " + why);
  if (c.xmx) {
    XParams xp{};
    xp.x = d.x;
    xp.w = d.w;
    xp.out = d.out;
    xp.part = scratch;
    xp.cnt = counters;
    xp.ldx = d.ldx;
    xp.ldo = d.ldo;
    xp.out_f32 = d.out_f32 ? 1 : 0;
    xp.K = d.K;
    xp.N = d.N;
    xp.ncg = d.N / c.nc;
    xp.T = c.tpw;
    xp.ks = k_slices(d, c);
    xp.reduce = static_cast<int>(c.reduce);
    xp.Mr = d.M;
    return dispatch_xmx(d.M, c.nc, c.kt, [&](auto mc, auto nc_, auto kc, auto pad_) {
      return launch_xmx<decltype(mc)::value, decltype(nc_)::value, decltype(kc)::value, decltype(pad_)::value>(
          q, xp, events);
    });
  }
  SParams sp{};
  sp.x = d.x;
  sp.w = d.w;
  sp.out = d.out;
  sp.part = scratch;
  sp.cnt = counters;
  sp.chunks = static_cast<size_t>(d.K) * d.N / 8;
  sp.ldx = d.ldx;
  sp.ldo = d.ldo;
  sp.out_f32 = d.out_f32 ? 1 : 0;
  sp.N = d.N;
  sp.lgN = ilog2(d.N);
  sp.Mr = d.M;
  sp.nwg = k_slices(d, c);
  const size_t slm = simt_slm_floats(d, c);
  return dispatch_simt(d.M, d.N, c.rpl, [&](auto mc, auto nn, auto rc) {
    return launch_simt<decltype(mc)::value, decltype(nn)::value, decltype(rc)::value>(q, sp, c.wgs, slm, events);
  });
}

}  // namespace b70::gemv_kn

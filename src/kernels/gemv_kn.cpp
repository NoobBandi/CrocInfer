// SPDX-License-Identifier: Apache-2.0
// Decode GEMV with BF16 weights, see include/crocinfer/gemv_kn.h.
#include "crocinfer/gemv_kn.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace crocinfer::gemv_kn {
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
  int ldx, ldo, out_f32, K, N, ncg, T, ks, reduce, out_round;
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
      if (p.out_round) {
        esimd::simd<uint32_t, NC> u = row.template bit_cast_view<uint32_t>();
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        row = u.template bit_cast_view<float>().read();
      }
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
inline float rbf_kn(float f) { return sycl::bit_cast<float>(float_to_bf16(f) << 16); }

struct SParams {
  const uint16_t* x;
  const uint16_t* w;
  void* out;
  float* part;
  uint32_t* cnt;
  size_t chunks;  // K * N / 8
  int ldx, ldo, out_f32, Mr, nwg, out_round;
};

// Halving butterfly over a 16-lane sub-group (transpose-reduce): at the step with xor distance X a
// lane keeps one half of its V values (the upper half when lane & X) and adds the partner's copy of
// that half, so the vector halves every step; once one value is left, later steps add it whole.
// Afterwards the lane holds the sums of elements base .. base + max(1, V >> steps) - 1. Every
// element is added in the same order on every run (deterministic).
template <int V, int X>
inline void tr_reduce(const sycl::sub_group& sg, int lane, float* v, int& base) {
  if constexpr (X < 16) {
    if constexpr (V >= 2) {
      constexpr int H = V / 2;
      const bool up = (lane & X) != 0;
      float nv[H];
#pragma unroll
      for (int i = 0; i < H; ++i) {
        const float keep = up ? v[H + i] : v[i];
        const float send = up ? v[i] : v[H + i];
        nv[i] = keep + sycl::permute_group_by_xor(sg, send, X);
      }
#pragma unroll
      for (int i = 0; i < H; ++i) v[i] = nv[i];
      if (up) base += H;
      tr_reduce<H, 2 * X>(sg, lane, v, base);
    } else {
      v[0] += sycl::permute_group_by_xor(sg, v[0], X);
      tr_reduce<1, 2 * X>(sg, lane, v, base);
    }
  }
}
constexpr int ilog2c(int n) { return n <= 1 ? 0 : 1 + ilog2c(n / 2); }

// The weight as a flat array of 8-element (16 B) chunks: chunk c covers elements 8c .. 8c + 7, i.e.
// rows (8c + j) / N, columns (8c + j) % N. Lane lid of a work-group of WGS lanes reads chunks
// base + i * WGS + lid; WGS * 8 is a multiple of N, so a lane's columns never change: element j is
// column 8 * (lid % (N / 8)) + j for N >= 8, column j % N for N < 8 (folded first).
template <int M, int N, int RPL>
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
    constexpr int RPC = N < 8 ? 8 / N : 1;  // x values (rows) per chunk
    // 1. all weight loads, then the x values they need (one vector load per token row and chunk)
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
        const size_t c = ch < p.chunks ? ch : 0;
        const uint16_t* xp = xr + c * 8 / N;
        if constexpr (RPC == 8) {
          const sycl::uint4 t = *reinterpret_cast<const sycl::uint4*>(xp);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            xv[m][i][2 * e] = bf16_lo(t[e]);
            xv[m][i][2 * e + 1] = bf16_hi(t[e]);
          }
        } else if constexpr (RPC == 4) {
          const sycl::uint2 t = *reinterpret_cast<const sycl::uint2*>(xp);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            xv[m][i][2 * e] = bf16_lo(t[e]);
            xv[m][i][2 * e + 1] = bf16_hi(t[e]);
          }
        } else if constexpr (RPC == 2) {
          const uint32_t t = *reinterpret_cast<const uint32_t*>(xp);
          xv[m][i][0] = bf16_lo(t);
          xv[m][i][1] = bf16_hi(t);
        } else {
          xv[m][i][0] = bf16_to_float(*xp);
        }
      }
    }
    // 2. products in fp32, element order fixed (out-of-range chunks have zero weights)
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
        for (int j = 0; j < 8; ++j) acc[m][j] = sycl::fma(wf[j], xv[m][i][N < 8 ? j / N : 0], acc[m][j]);
    }
    // 3. fold to W columns per token row, then reduce over the lanes that share them
    constexpr int W = N < 8 ? N : 8;
    constexpr int G = N < 8 ? 1 : N / 8;  // lanes per column period (lid % G picks the columns)
    float v[M * W];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < W; ++j) {
        float a = acc[m][j];
#pragma unroll
        for (int q = j + W; q < 8; q += W) a += acc[m][q];
        v[m * W + j] = a;
      }
    const int sgl = static_cast<int>(sg.get_local_linear_id());
    int ebase = 0;
    tr_reduce<M * W, G>(sg, sgl, v, ebase);
    // lanes whose copies are duplicates (steps after the vector reached one value) do not write
    constexpr int STEPS = ilog2c(16 / G), HALV = ilog2c(M * W) < STEPS ? ilog2c(M * W) : STEPS;
    constexpr int VF = (M * W) >> HALV;
    constexpr int DUP = 15 & ~((G << HALV) - 1);
    const int S = WGS / 16, sgi = static_cast<int>(sg.get_group_linear_id());
    constexpr int O = M * N;  // outputs of the work-group
    if ((sgl & DUP) == 0) {
      const int col0 = N >= 8 ? 8 * (sgl % G) : 0;
#pragma unroll
      for (int i = 0; i < VF; ++i) {
        const int e = ebase + i, m = e / W, j = e % W;
        slm[sgi * O + m * N + col0 + j] = v[i];
      }
    }
    sycl::group_barrier(grp);
    // 4. sub-groups in order; one work-group: store, else slice + last arriver
    for (int o = lid; o < O; o += WGS) {
      float s = 0.f;
      for (int q = 0; q < S; ++q) s += slm[q * O + o];
      if (p.nwg == 1) {
        if (o / N < p.Mr) {
          const size_t idx = static_cast<size_t>(o / N) * p.ldo + o % N;
          if (p.out_f32) static_cast<float*>(p.out)[idx] = p.out_round ? rbf_kn(s) : s;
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
      if (o / N >= p.Mr) continue;
      float s = 0.f;
      int q = 0;
      for (; q + 8 <= p.nwg; q += 8) {
        float t[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) t[u] = p.part[static_cast<size_t>(q + u) * O + o];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += t[u];
      }
      for (; q < p.nwg; ++q) s += p.part[static_cast<size_t>(q) * O + o];
      const size_t idx = static_cast<size_t>(o / N) * p.ldo + o % N;
      if (p.out_f32) static_cast<float*>(p.out)[idx] = p.out_round ? rbf_kn(s) : s;
      else static_cast<uint16_t*>(p.out)[idx] = static_cast<uint16_t>(float_to_bf16(s));
    }
  }
};

bool pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }
int simt_outputs(const Desc& d) { return padded_m(d.M) * d.N; }
size_t simt_slm_floats(const Desc& d, const Config& c) { return static_cast<size_t>(c.wgs / 16) * simt_outputs(d); }

template <int M, int N, int RPL>
sycl::event launch_simt(sycl::queue& q, const SParams& sp, int wgs, size_t slm_floats, std::vector<sycl::event>* evs) {
  auto e = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sp.nwg) * wgs, wgs), SkinnyKernel<M, N, RPL>{sp, slm});
  });
  if (evs) evs->push_back(e);
  return e;
}

// Instantiated: M = 1, 2, 4, 8 (others padded) x N = 1 .. 64 (powers of two) x rpl = 1, 2, 4.
template <typename F>
auto dispatch_simt(int M, int N, int rpl, F&& f) {
  auto by_rpl = [&](auto mc, auto nc) {
    switch (rpl) {
      case 1: return f(mc, nc, ic<1>{});
      case 2: return f(mc, nc, ic<2>{});
      default: return f(mc, nc, ic<4>{});
    }
  };
  auto by_n = [&](auto mc) {
    switch (N) {
      case 1: return by_rpl(mc, ic<1>{});
      case 2: return by_rpl(mc, ic<2>{});
      case 4: return by_rpl(mc, ic<4>{});
      case 8: return by_rpl(mc, ic<8>{});
      case 16: return by_rpl(mc, ic<16>{});
      case 32: return by_rpl(mc, ic<32>{});
      default: return by_rpl(mc, ic<64>{});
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
    if (d.ldx % 8 != 0 || reinterpret_cast<uintptr_t>(d.x) % 16 != 0) return "x rows must be 16 B aligned";
    if (static_cast<size_t>(num_wgs(d, c)) * c.tpw > (size_t(1) << 31)) return "grid";
    return "";
  }
  if (!pow2(d.N) || d.N > 64) return "simt: N must be a power of two <= 64";
  if (static_cast<size_t>(d.K) * d.N % 8 != 0) return "simt: K * N % 8";
  if (c.wgs != 64 && c.wgs != 128 && c.wgs != 256 && c.wgs != 512) return "wgs";
  if (c.rpl != 1 && c.rpl != 2 && c.rpl != 4) return "rpl";
  if (d.ldx % 8 != 0 || reinterpret_cast<uintptr_t>(d.x) % 16 != 0) return "simt: x rows must be 16 B aligned";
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
  // Tuned (test_gemv_kn sweep, card 1, 2026-12-16, weights streamed from DRAM): per M class
  // (1-2, 3-4, 5-8) an XMX tile "nc, kt, tpw, two-kernel reduction", or SIMT "wgs, rpl" (nc = 0).
  struct Tile {
    int nc, kt, tpw, two;
  };
  struct Tuned {
    int K, N;
    Tile t[3];
  };
  static constexpr Tuned kTuned[] = {
      {2048, 4096, {{32, 64, 4, 1}, {32, 32, 8, 1}, {16, 128, 4, 1}}},
      {2048, 2048, {{16, 128, 16, 0}, {16, 128, 16, 0}, {16, 128, 16, 0}}},
      {2048, 8192, {{16, 128, 16, 0}, {16, 128, 16, 0}, {16, 128, 16, 0}}},
      {2048, 124160, {{16, 128, 16, 0}, {16, 128, 16, 0}, {16, 128, 16, 0}}},
      {2048, 640, {{16, 128, 16, 0}, {16, 128, 16, 0}, {16, 128, 16, 0}}},
      {2048, 512, {{16, 128, 16, 0}, {16, 128, 16, 0}, {16, 128, 16, 0}}},
      {2048, 256, {{32, 64, 4, 0}, {32, 64, 8, 0}, {16, 128, 16, 0}}},
      {2048, 32, {{32, 32, 8, 0}, {16, 32, 8, 0}, {16, 64, 8, 0}}},
      {8192, 256, {{32, 64, 16, 0}, {16, 128, 8, 0}, {32, 64, 16, 0}}},
      {256, 8192, {{32, 64, 4, 0}, {32, 64, 4, 0}, {32, 64, 4, 0}}},
      {256, 2048, {{16, 128, 2, 0}, {16, 128, 2, 0}, {32, 64, 4, 0}}},
      {2048, 16, {{0, 128, 2, 0}, {0, 128, 2, 0}, {0, 128, 1, 0}}},
      {8192, 4, {{0, 128, 2, 0}, {0, 128, 2, 0}, {0, 128, 2, 0}}},
      {2048, 1, {{0, 128, 2, 0}, {0, 128, 2, 0}, {0, 256, 1, 0}}},
  };
  Config c;
  const int mc = M <= 2 ? 0 : M <= 4 ? 1 : 2;
  for (const Tuned& e : kTuned)
    if (e.K == K && e.N == N) {
      const Tile& t = e.t[mc];
      if (t.nc == 0) {
        c.xmx = false;
        c.wgs = t.kt;
        c.rpl = t.tpw;
      } else {
        c.nc = t.nc;
        c.kt = t.kt;
        c.tpw = t.tpw;
        c.reduce = t.two ? Reduce::TwoKernel : Reduce::LastArriver;
      }
      if (check(d, c).empty()) return c;
      c = Config();
    }
  // Heuristic (the sweep's usual winner): 16-column tiles of 128 rows, as many threads per
  // work-group as keep 64+ work-groups in flight.
  if (N >= 32 && N % 16 == 0 && K % 32 == 0) {
    c.nc = 16;
    c.kt = 128;
    while (c.kt > 32 && (K % c.kt != 0 || xmx_bytes(padded_m(M), c.nc, c.kt) > 12288)) c.kt /= 2;
    const int ncg = N / c.nc;
    c.tpw = 16;
    while (c.tpw > 1 && (K % (c.kt * c.tpw) != 0 || ncg * (K / (c.kt * c.tpw)) < 64)) c.tpw /= 2;
    if (check(d, c).empty()) return c;
  }
  // Skinny: SIMT, 128 lanes of two 16-byte chunks (the usual sweep winner).
  c = Config();
  c.xmx = false;
  c.wgs = 128;
  c.rpl = 2;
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
    xp.out_round = d.out_round ? 1 : 0;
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
  sp.out_round = d.out_round ? 1 : 0;
  sp.Mr = d.M;
  sp.nwg = k_slices(d, c);
  const size_t slm = simt_slm_floats(d, c);
  return dispatch_simt(d.M, d.N, c.rpl, [&](auto mc, auto nc, auto rc) {
    return launch_simt<decltype(mc)::value, decltype(nc)::value, decltype(rc)::value>(q, sp, c.wgs, slm, events);
  });
}

}  // namespace crocinfer::gemv_kn

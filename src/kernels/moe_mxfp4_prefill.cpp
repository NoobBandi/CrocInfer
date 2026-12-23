// SPDX-License-Identifier: Apache-2.0
// Grouped MXFP4 latent MoE experts for prefill, see include/crocinfer/moe_mxfp4.h.
//
// Per pass (at most `chunk` tokens, R = tokens * topk rows):
//   plan         : per expert, its rows and the 48-row tiles they fill; written on the device (fixed
//                  launch sizes, no host synchronisation): hist, scan, scatter
//   gather       : x rows in grouped order, K permuted inside every group of 8 (see below)
//   up           : per tile and 16 columns of W1, x @ W1[e]^T on DPAS; act through the table -> h
//   down         : per tile and 16 columns of W2, h @ W2[e]^T on DPAS -> y[(token, slot)] fp32
//   sum          : out[t] = sum over the slots in order of w * y, decode's expression
//
// DPAS orientation: the tile's rows are the A operand (8 rows x 16 K bf16 per block, up to 6), the
// weights the B operand (16 K x 16 columns, VNNI pairs). A thread loads its 16 weight rows 64 K at a
// time with a transposed 2D block load (lane n = weight row n0 + n, one dword = 8 nibbles per lane).
// E2M1 -> bf16: decode's fp16 trick (the nibble's exponent and mantissa at fp16 bits 9-11 is value *
// 2^-14, code 1 lands on the fp16 subnormal 2^-15), converted to fp32 and multiplied by decode's block
// factor e8m0 * 2^14, gives value * 2^(s - 127) exactly; its top 16 bits are that value in bf16. One
// shift serves the two nibbles 16 bits apart, so dword q of the output holds nibbles q and q + 4 of the
// source dword: K runs in the order 0 4 1 5 2 6 3 7 inside every group of 8, and the A operands (x and
// h) are stored in that order. Products bf16 x bf16 are exact in fp32.
//
// SwiGLU (MoeMxfp4Shape::swiglu): up runs over the 2I gate and up rows and stores its fp32 sums in
// raw [R][2I]; a SIMT kernel then writes h = bf16(silu(g) * u) in the permuted order, decode's
// expression.
//
// The activation is a 65536-entry table: a0 = bf16(acc) is a 16-bit value, and the table holds
// decode's bf16(relu(bf16(c * tanh(a0 / c)))^2) for every a0, built by a SIMT kernel with decode's
// expression, so h is bit identical to decode's for the same a0.

#include "crocinfer/moe_mxfp4.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <stdexcept>

#include "kcommon.h"

namespace crocinfer {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kRB = 6;        // 8-row DPAS blocks per tile
constexpr int kTM = 8 * kRB;  // rows per tile
constexpr int kPlanWg = 256;
constexpr int kPlanRows = 1024;  // rows per plan block
constexpr int kScanWg = 1024;
constexpr int kGemmWg = 16;   // threads per work-group (16 column blocks of one tile)
constexpr int kLut = 65536;

inline int mx4pf_clamp_e(int e, int E) { return e < 0 ? 0 : (e >= E ? E - 1 : e); }

// decode's helpers (moe_mxfp4.cpp), the same expressions
inline float mx4pf_bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float mx4pf_round_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return sycl::bit_cast<float>(u & 0xFFFF0000u);
}

inline size_t up64(size_t b) { return (b + 63) / 64 * 64; }

struct MoeMx4PfWs {
  uint16_t* lut;
  int32_t *hist, *meta, *list, *tile_e, *tile_r0, *tile_n;
  uint16_t *xg, *h;
  float* y;
  float* raw;  // swiglu: [R][2I] fp32 sums of up
  size_t bytes;
};

inline int mx4pf_tiles(int R, int E) { return (R + kTM - 1) / kTM + std::min(E, R); }

MoeMx4PfWs mx4pf_layout(const MoeMxfp4Shape& s, int mc, void* base) {
  const size_t R = static_cast<size_t>(mc) * s.topk;
  const size_t T = static_cast<size_t>(mx4pf_tiles(static_cast<int>(R), s.E));
  char* p = static_cast<char*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    char* q = p ? p + o : nullptr;
    o += up64(b);
    return q;
  };
  MoeMx4PfWs w{};
  w.lut = reinterpret_cast<uint16_t*>(take(kLut * 2));
  w.hist = reinterpret_cast<int32_t*>(take(static_cast<size_t>((R + kPlanRows - 1) / kPlanRows) * s.E * 4));
  w.meta = reinterpret_cast<int32_t*>(take(64));
  w.list = reinterpret_cast<int32_t*>(take(R * 4));
  w.tile_e = reinterpret_cast<int32_t*>(take(T * 4));
  w.tile_r0 = reinterpret_cast<int32_t*>(take(T * 4));
  w.tile_n = reinterpret_cast<int32_t*>(take(T * 4));
  // y shares its memory with xg: xg is dead once up has run, and down (which writes y) runs after it
  char* xy = take(R * s.K * 4);
  w.xg = reinterpret_cast<uint16_t*>(xy);
  w.y = reinterpret_cast<float*>(xy);
  w.h = reinterpret_cast<uint16_t*>(take(R * s.I * 2));
  w.raw = s.swiglu ? reinterpret_cast<float*>(take(R * 2 * s.I * 4)) : nullptr;
  w.bytes = o;
  return w;
}

inline int mx4pf_chunk(const MoeMxfp4Shape& s, int chunk) {
  const int c = chunk > 0 ? chunk : kMoeMxfp4PrefillChunk;
  return std::min(c, s.M);
}

// ---- SIMT kernels -----------------------------------------------------------------------------------

struct MoeMx4PfLutKernel {
  uint16_t* lut;
  float clamp, inv_clamp;
  void operator()(sycl::id<1> i) const {
    const float a0 = mx4pf_bf16_to_float(static_cast<uint16_t>(i[0]));
    const float c = mx4pf_round_bf16(clamp * sycl::tanh(a0 * inv_clamp));
    const float rl = c > 0.f ? c : 0.f;
    lut[i[0]] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(mx4pf_round_bf16(rl * rl)) >> 16);
  }
};

// Plan, three launches without host synchronisation:
//   hist    : per block of kPlanRows rows, its per-expert row counts (SLM histogram) -> hist[b][e]
//   scan    : one work-group: expert offsets and tiles; hist[b][e] becomes block b's first position
//   scatter : per block, list[position] = row, positions taken by SLM atomics
// The order of an expert's rows inside a block can differ between runs; nothing depends on it (a row's
// result does not depend on which tile or position it gets), so the output stays bit identical.
struct MoeMx4PfHistKernel {
  const int32_t* ids;
  int32_t* hist;
  int R, E;
  sycl::local_accessor<int32_t, 1> h;
  void operator()(sycl::nd_item<1> it) const {
    const int b = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
    for (int e = l; e < E; e += kPlanWg) h[e] = 0;
    sycl::group_barrier(it.get_group());
    const int i1 = sycl::min(R, (b + 1) * kPlanRows);
    for (int i = b * kPlanRows + l; i < i1; i += kPlanWg) {
      sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                       sycl::access::address_space::local_space>(h[mx4pf_clamp_e(ids[i], E)])
          .fetch_add(1);
    }
    sycl::group_barrier(it.get_group());
    for (int e = l; e < E; e += kPlanWg) hist[static_cast<size_t>(b) * E + e] = h[e];
  }
};

struct MoeMx4PfScanKernel {
  int32_t *hist, *meta, *tile_e, *tile_r0, *tile_n;
  int nb, E;
  sycl::local_accessor<int32_t, 1> cnt, ntl;  // [E]: rows, tiles; then their exclusive scans
  void operator()(sycl::nd_item<1> it) const {
    auto grp = it.get_group();
    const int l = static_cast<int>(it.get_local_id(0));
    for (int e = l; e < E; e += kScanWg) {
      int c = 0;
      for (int b = 0; b < nb; ++b) c += hist[static_cast<size_t>(b) * E + e];
      cnt[e] = c, ntl[e] = (c + kTM - 1) / kTM;
    }
    sycl::group_barrier(grp);
    int32_t* cp = cnt.get_multi_ptr<sycl::access::decorated::no>().get();
    int32_t* np = ntl.get_multi_ptr<sycl::access::decorated::no>().get();
    const int tall = sycl::joint_reduce(grp, np, np + E, sycl::plus<int>());
    sycl::group_barrier(grp);
    // exclusive scans in place (inputs kept in registers by their owners)
    int myc[4], mynt[4];
    int k = 0;
    for (int e = l; e < E && k < 4; e += kScanWg, ++k) myc[k] = cnt[e], mynt[k] = ntl[e];
    sycl::group_barrier(grp);
    sycl::joint_exclusive_scan(grp, cp, cp + E, cp, sycl::plus<int>());
    sycl::joint_exclusive_scan(grp, np, np + E, np, sycl::plus<int>());
    sycl::group_barrier(grp);
    if (l == 0) meta[0] = tall;
    k = 0;
    for (int e = l; e < E && k < 4; e += kScanWg, ++k) {
      int run = cnt[e];
      for (int b = 0; b < nb; ++b) {
        int32_t& v = hist[static_cast<size_t>(b) * E + e];
        const int c = v;
        v = run;
        run += c;
      }
      const int off = cnt[e], toff = ntl[e];
      for (int t = 0; t < mynt[k]; ++t) {
        tile_e[toff + t] = e;
        tile_r0[toff + t] = off + t * kTM;
        tile_n[toff + t] = sycl::min(kTM, myc[k] - t * kTM);
      }
    }
  }
};

struct MoeMx4PfScatterKernel {
  const int32_t* ids;
  const int32_t* hist;  // first positions
  int32_t* list;
  int R, E;
  sycl::local_accessor<int32_t, 1> cur;
  void operator()(sycl::nd_item<1> it) const {
    const int b = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
    for (int e = l; e < E; e += kPlanWg) cur[e] = hist[static_cast<size_t>(b) * E + e];
    sycl::group_barrier(it.get_group());
    const int i1 = sycl::min(R, (b + 1) * kPlanRows);
    for (int i = b * kPlanRows + l; i < i1; i += kPlanWg) {
      const int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                       sycl::access::address_space::local_space>(cur[mx4pf_clamp_e(ids[i], E)])
                          .fetch_add(1);
      list[pos] = i;
    }
  }
};

// xg[pos] = x[token of list[pos]], K order 0 4 1 5 2 6 3 7 in every group of 8.
struct MoeMx4PfGatherKernel {
  const uint16_t* x;
  const int32_t* list;
  uint16_t* xg;
  int K, topk;
  void operator()(sycl::id<2> i) const {
    const int pos = static_cast<int>(i[0]), k0 = static_cast<int>(i[1]) * 8;
    const int tok = kc::ldg(list + pos) / topk;
    using V8 = sycl::vec<uint16_t, 8>;
    const V8 v = kc::ldg(reinterpret_cast<const V8*>(x + static_cast<size_t>(tok) * K + k0));
    V8 o;
#pragma unroll
    for (int q = 0; q < 4; ++q) o[2 * q] = v[q], o[2 * q + 1] = v[q + 4];
    kc::stg(reinterpret_cast<V8*>(xg + static_cast<size_t>(pos) * K + k0), o);
  }
};

// out[t] = sum over the slots in order of w * y (decode's step 3), four columns per work-item.
// h[row][perm(n)] = bf16(silu(g) * u) from up's sums (swiglu), eight columns per work-item.
struct MoeMx4PfSwigluKernel {
  const float* raw;
  uint16_t* h;
  int I;
  void operator()(sycl::id<2> i) const {
    const int row = static_cast<int>(i[0]), n0 = static_cast<int>(i[1]) * 8;
    const float* g = raw + static_cast<size_t>(row) * 2 * I + n0;
    using V8 = sycl::vec<uint16_t, 8>;
    V8 o;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gv = kc::ldg(g + j), uv = kc::ldg(g + I + j);
      const float a = mx4pf_round_bf16(gv / (1.0f + sycl::exp(-gv)) * uv);
      o[(j % 4) * 2 + j / 4] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(a) >> 16);  // order 0 4 1 5 2 6 3 7
    }
    kc::stg(reinterpret_cast<V8*>(h + static_cast<size_t>(row) * I + n0), o);
  }
};

struct MoeMx4PfSumKernel {
  const float *tw, *y;
  float* out;
  int K, topk;
  uint16_t* out16 = nullptr;  // bf16 output (+ add * add_scale) in place of out
  const float* add = nullptr;
  const float* adds = nullptr;
  void operator()(sycl::id<1> idx) const {
    const int K4 = K / 4;
    const int tok = static_cast<int>(idx[0]) / K4, k = (static_cast<int>(idx[0]) % K4) * 4;
    sycl::float4 acc(0.f);
    for (int t = 0; t < topk; ++t) {
      const float w = kc::ldg(tw + tok * topk + t);
      const sycl::float4 v = kc::ldg(reinterpret_cast<const sycl::float4*>(y + (static_cast<size_t>(tok) * topk + t) * K + k));
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[c] += w * v[c];
    }
    if (out16) {
      if (add) {
        const float sc = adds ? kc::ldg(adds + tok) : 1.0f;
        const sycl::float4 av = kc::ldg(reinterpret_cast<const sycl::float4*>(add + static_cast<size_t>(tok) * K + k));
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[c] += av[c] * sc;
      }
      sycl::vec<uint16_t, 4> o;
#pragma unroll
      for (int c = 0; c < 4; ++c) o[c] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(mx4pf_round_bf16(acc[c])) >> 16);
      kc::stg(reinterpret_cast<sycl::vec<uint16_t, 4>*>(out16 + static_cast<size_t>(tok) * K + k), o);
      return;
    }
    kc::stg(reinterpret_cast<sycl::float4*>(out + static_cast<size_t>(tok) * K + k), acc);
  }
};

// ---- grouped GEMMs on DPAS --------------------------------------------------------------------------

struct MoeMx4PfGemmParams {
  const uint16_t* a;  // grouped rows [R][Kd] bf16, permuted K order
  const uint8_t* w;   // [E][N][Kd / 2] MXFP4
  const uint8_t* s;   // [E][N][Kd / 32] E8M0
  const int32_t *tile_e, *tile_r0, *tile_n, *meta, *list;
  const uint16_t* lut;
  uint16_t* h;  // up: [R][N] bf16, permuted order
  float* y;     // down: [R][N] fp32, row = token * topk + slot
  float* raw;   // up with swiglu: [R][N] fp32 sums (no activation)
  int R, Kd, N, nbc;
};

// decode's block factor e8m0 * 2^14 (0 for byte 0), per lane
inline esimd::simd<float, 16> mx4pf_scale(esimd::simd<uint32_t, 16> b) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> u = b << 23;
  esimd::simd<float, 16> f = u.template bit_cast_view<float>().read() * 16384.0f;
  f.merge(esimd::simd<float, 16>(0.0f), b == 0);
  return f;
}

// B operand of K step S of a 64-K chunk: raw is [8 dwords][16 weight rows]; the step uses dwords 2S
// and 2S + 1. sc2 holds each row's block factor twice (both halves of a pair).
template <int S>
inline esimd::simd<uint16_t, 256> mx4pf_decode(esimd::simd<uint32_t, 128>& raw,
                                               esimd::simd<float, 32>& sc2) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> bits;
#pragma unroll
  for (int dd = 0; dd < 2; ++dd) {
    esimd::simd<uint32_t, 16> v = raw.template select<16, 1>((2 * S + dd) * 16);
    bits.template select<16, 1>((dd * 4 + 0) * 16) = ((v << 9) & 0x0E000E00u) | ((v << 12) & 0x80008000u);
    bits.template select<16, 1>((dd * 4 + 1) * 16) = ((v << 5) & 0x0E000E00u) | ((v << 8) & 0x80008000u);
    bits.template select<16, 1>((dd * 4 + 2) * 16) = ((v << 1) & 0x0E000E00u) | ((v << 4) & 0x80008000u);
    bits.template select<16, 1>((dd * 4 + 3) * 16) = ((v >> 3) & 0x0E000E00u) | (v & 0x80008000u);
  }
  esimd::simd<sycl::half, 256> hv = bits.template bit_cast_view<sycl::half>().read();
  esimd::simd<float, 256> f = hv;
#pragma unroll
  for (int p = 0; p < 8; ++p) f.template select<32, 1>(p * 32) = f.template select<32, 1>(p * 32) * sc2;
  return f.template bit_cast_view<uint16_t>().template select<256, 2>(1);
}

template <bool UP>
struct MoeMx4PfGemmKernel {
  MoeMx4PfGemmParams p;

  template <int RA>
  inline esimd::simd<uint16_t, RA * 16> load_a(int r0, int k) const SYCL_ESIMD_FUNCTION {
    if constexpr (RA <= 32) {
      return esimd::load_2d<uint16_t, 16, RA, 1, false, false>(p.a, static_cast<uint32_t>(p.Kd) * 2 - 1,
                                                               static_cast<uint32_t>(p.R) - 1,
                                                               static_cast<uint32_t>(p.Kd) * 2 - 1, k, r0);
    } else {
      esimd::simd<uint16_t, RA * 16> v;
      v.template select<512, 1>(0) = load_a<32>(r0, k);
      v.template select<(RA - 32) * 16, 1>(512) = load_a<RA - 32>(r0 + 32, k);
      return v;
    }
  }
  inline esimd::simd<uint32_t, 128> load_w(const uint8_t* wb, int n0, int k) const SYCL_ESIMD_FUNCTION {
    return esimd::load_2d<uint32_t, 8, 16, 1, true, false>(reinterpret_cast<const uint32_t*>(wb),
                                                           static_cast<uint32_t>(p.Kd) / 2 - 1,
                                                           static_cast<uint32_t>(p.N) - 1,
                                                           static_cast<uint32_t>(p.Kd) / 2 - 1, k / 8, n0);
  }

  template <int NB, int S>
  inline void step(esimd::simd<float, 128> (&acc)[NB], esimd::simd<uint32_t, 128>& raw, esimd::simd<float, 32>& sc2,
                   esimd::simd<uint16_t, NB * 128>& a) const SYCL_ESIMD_FUNCTION {
    esimd::simd<uint16_t, 256> B = mx4pf_decode<S>(raw, sc2);
    esimd::simd<bf16, 256> Bb = B.template bit_cast_view<bf16>().read();
#pragma unroll
    for (int i = 0; i < NB; ++i) {
      esimd::simd<uint16_t, 128> A = a.template select<128, 1>(i * 128);
      acc[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i], Bb, A.template bit_cast_view<bf16>().read());
    }
  }

  // NB 8-row blocks of the tile hold rows; K in steps of 64 (one transposed load of the 16 weight
  // rows), the next step's weights loaded before this step's work
  template <int NB>
  inline void run(int e, int r0, int nrows, int n0) const SYCL_ESIMD_FUNCTION {
    constexpr int RA = 8 * NB;
    const int KB = p.Kd / 32;
    const uint8_t* wb = p.w + static_cast<size_t>(e) * p.N * (p.Kd / 2);
    const uint8_t* sb = p.s + (static_cast<size_t>(e) * p.N + n0) * KB;
    esimd::simd<uint32_t, 16> soff(0u, static_cast<uint32_t>(KB));  // byte offset of each row's scales

    esimd::simd<float, 128> acc[NB];
#pragma unroll
    for (int i = 0; i < NB; ++i) acc[i] = 0.f;

    // A double buffered up to 4 blocks; larger tiles load it at the start of each step (registers)
    constexpr bool DB = NB <= 4;
    esimd::simd<uint16_t, RA * 16> a0, a1;
    if constexpr (DB) a0 = load_a<RA>(r0, 0);
    esimd::simd<uint32_t, 128> w0 = load_w(wb, n0, 0), w1;
    for (int k0 = 0; k0 < p.Kd; k0 += 64) {
      const bool more = k0 + 64 < p.Kd;
      if (more) w1 = load_w(wb, n0, k0 + 64);
      // two scale bytes (blocks k0 / 32 and k0 / 32 + 1) per weight row
      esimd::simd<uint16_t, 16> sv = esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sb + k0 / 32), soff);
      esimd::simd<uint32_t, 16> svu = sv;
      esimd::simd<float, 32> sc_lo = mx4pf_scale(svu & 0xFFu).template replicate_vs_w_hs<16, 1, 2, 0>(0);
      esimd::simd<float, 32> sc_hi = mx4pf_scale(svu >> 8).template replicate_vs_w_hs<16, 1, 2, 0>(0);
      if constexpr (DB) {
        a1 = load_a<RA>(r0, k0 + 16);
        step<NB, 0>(acc, w0, sc_lo, a0);
        a0 = load_a<RA>(r0, k0 + 32);
        step<NB, 1>(acc, w0, sc_lo, a1);
        a1 = load_a<RA>(r0, k0 + 48);
        step<NB, 2>(acc, w0, sc_hi, a0);
        if (more) a0 = load_a<RA>(r0, k0 + 64);
        step<NB, 3>(acc, w0, sc_hi, a1);
      } else {
        a0 = load_a<RA>(r0, k0);
        step<NB, 0>(acc, w0, sc_lo, a0);
        a0 = load_a<RA>(r0, k0 + 16);
        step<NB, 1>(acc, w0, sc_lo, a0);
        a0 = load_a<RA>(r0, k0 + 32);
        step<NB, 2>(acc, w0, sc_hi, a0);
        a0 = load_a<RA>(r0, k0 + 48);
        step<NB, 3>(acc, w0, sc_hi, a0);
      }
      w0 = w1;
    }

    if constexpr (UP) {
      if (p.raw) {  // swiglu: the sums, grouped row order
#pragma unroll
        for (int i = 0; i < NB; ++i) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (8 * i + r >= nrows) break;
            esimd::block_store<float, 16>(p.raw + static_cast<size_t>(r0 + 8 * i + r) * p.N + n0,
                                          acc[i].template select<16, 1>(16 * r).read());
          }
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < NB; ++i) {
        // a0 = bf16(acc) as decode rounds it, then the activation table
        esimd::simd<uint32_t, 128> u = acc[i].template bit_cast_view<uint32_t>().read();
        esimd::simd<uint32_t, 128> off = ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) * 2u;
        esimd::simd<uint16_t, 128> hv;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          hv.template select<16, 1>(16 * j) = esimd::gather<uint16_t, 16>(p.lut, off.template select<16, 1>(16 * j).read());
        // columns n0 .. n0 + 15 -> order 0 4 1 5 2 6 3 7 per group of 8
        esimd::simd<uint16_t, 128> o;
        auto om = o.template bit_cast_view<uint16_t, 16, 8>();
        auto hm = hv.template bit_cast_view<uint16_t, 16, 8>();
        om.template select<16, 1, 4, 2>(0, 0) = hm.template select<16, 1, 4, 1>(0, 0);
        om.template select<16, 1, 4, 2>(0, 1) = hm.template select<16, 1, 4, 1>(0, 4);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (8 * i + r >= nrows) break;
          esimd::block_store<uint16_t, 16>(p.h + static_cast<size_t>(r0 + 8 * i + r) * p.N + n0,
                                           o.template select<16, 1>(16 * r).read());
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < NB; ++i) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (8 * i + r >= nrows) break;
          const int row = p.list[r0 + 8 * i + r];
          esimd::block_store<float, 16>(p.y + static_cast<size_t>(row) * p.N + n0, acc[i].template select<16, 1>(16 * r).read());
        }
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int t = g / p.nbc, n0 = (g % p.nbc) * 16;
    if (t >= p.meta[0]) return;
    const int e = p.tile_e[t], r0 = p.tile_r0[t], nrows = p.tile_n[t];
    if (nrows > 40) run<6>(e, r0, nrows, n0);
    else if (nrows > 32) run<5>(e, r0, nrows, n0);
    else if (nrows > 24) run<4>(e, r0, nrows, n0);
    else if (nrows > 16) run<3>(e, r0, nrows, n0);
    else if (nrows > 8) run<2>(e, r0, nrows, n0);
    else run<1>(e, r0, nrows, n0);
  }
};

}  // namespace

bool moe_mxfp4_prefill_supported(const MoeMxfp4Shape& s) {
  // K, I: whole 64-K weight loads and 16-column blocks in work-groups of kGemmWg
  return s.M >= 1 && s.E >= 1 && s.topk >= 1 && s.topk <= s.E && s.E <= 4 * kScanWg && s.K % (16 * kGemmWg) == 0 &&
         s.I % (16 * kGemmWg) == 0;
}

size_t moe_mxfp4_prefill_workspace_bytes(const MoeMxfp4Shape& s, int chunk) {
  return mx4pf_layout(s, mx4pf_chunk(s, chunk), nullptr).bytes;
}

sycl::event moe_mxfp4_prefill(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a, int chunk,
                              std::vector<sycl::event>* ev) {
  auto rec = [ev](sycl::event e) {
    if (ev) ev->push_back(e);
    return e;
  };
  if (!moe_mxfp4_prefill_supported(s)) throw std::runtime_error("moe_mxfp4_prefill: unsupported shape");
  for (const void* ptr : {static_cast<const void*>(a.x), static_cast<const void*>(a.w1), static_cast<const void*>(a.w2),
                          static_cast<const void*>(a.workspace), static_cast<const void*>(a.out ? a.out : nullptr),
                          static_cast<const void*>(a.out_bf16)})
    if (reinterpret_cast<uintptr_t>(ptr) % 64) throw std::runtime_error("moe_mxfp4_prefill: alignment");
  const int mc = mx4pf_chunk(s, chunk);
  const MoeMx4PfWs w = mx4pf_layout(s, mc, a.workspace);
  const int K = s.K, I = s.I, E = s.E, topk = s.topk;

  sycl::event last;
  if (!s.swiglu) last = rec(q.parallel_for(sycl::range<1>(kLut), MoeMx4PfLutKernel{w.lut, s.clamp, 1.0f / s.clamp}));
  for (int t0 = 0; t0 < s.M; t0 += mc) {
    const int m = std::min(mc, s.M - t0);
    const int R = m * topk, T = mx4pf_tiles(R, E);
    const int32_t* ids = a.topk_ids + static_cast<size_t>(t0) * topk;

    const int nb = (R + kPlanRows - 1) / kPlanRows;
    rec(q.submit([&](sycl::handler& cg) {
      sycl::local_accessor<int32_t, 1> h(sycl::range<1>(E), cg);
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nb) * kPlanWg, kPlanWg), MoeMx4PfHistKernel{ids, w.hist, R, E, h});
    }));
    rec(q.submit([&](sycl::handler& cg) {
      sycl::local_accessor<int32_t, 1> c(sycl::range<1>(E), cg), n(sycl::range<1>(E), cg);
      cg.parallel_for(sycl::nd_range<1>(kScanWg, kScanWg),
                      MoeMx4PfScanKernel{w.hist, w.meta, w.tile_e, w.tile_r0, w.tile_n, nb, E, c, n});
    }));
    rec(q.submit([&](sycl::handler& cg) {
      sycl::local_accessor<int32_t, 1> c(sycl::range<1>(E), cg);
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nb) * kPlanWg, kPlanWg), MoeMx4PfScatterKernel{ids, w.hist, w.list, R, E, c});
    }));
    rec(q.parallel_for(sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(K / 8)),
                       MoeMx4PfGatherKernel{a.x + static_cast<size_t>(t0) * K, w.list, w.xg, K, topk}));

    MoeMx4PfGemmParams up{};
    up.a = w.xg, up.w = a.w1, up.s = a.s1, up.tile_e = w.tile_e, up.tile_r0 = w.tile_r0, up.tile_n = w.tile_n;
    up.meta = w.meta, up.list = w.list, up.lut = w.lut, up.h = w.h, up.y = w.y, up.raw = w.raw;
    const int un = s.swiglu ? 2 * I : I;
    up.R = R, up.Kd = K, up.N = un, up.nbc = un / 16;
    rec(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * up.nbc, kGemmWg), MoeMx4PfGemmKernel<true>{up}));
    if (s.swiglu)
      rec(q.parallel_for(sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(I / 8)), MoeMx4PfSwigluKernel{w.raw, w.h, I}));
    MoeMx4PfGemmParams dn = up;
    dn.a = w.h, dn.w = a.w2, dn.s = a.s2, dn.Kd = I, dn.N = K, dn.nbc = K / 16, dn.raw = nullptr;
    rec(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * dn.nbc, kGemmWg), MoeMx4PfGemmKernel<false>{dn}));

    MoeMx4PfSumKernel sk{a.topk_w + static_cast<size_t>(t0) * topk, w.y, a.out ? a.out + static_cast<size_t>(t0) * K : nullptr,
                         K, topk};
    if (a.out_bf16) {
      sk.out16 = a.out_bf16 + static_cast<size_t>(t0) * K;
      sk.add = a.add ? a.add + static_cast<size_t>(t0) * K : nullptr;
      sk.adds = a.add_scale ? a.add_scale + t0 : nullptr;
    }
    last = rec(q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * K / 4), sk));
  }
  return last;
}

}  // namespace crocinfer

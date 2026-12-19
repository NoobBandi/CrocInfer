// SPDX-License-Identifier: Apache-2.0
// Grouped block-FP8 MoE for prefill, see include/crocinfer/moe_prefill.h.
#include "crocinfer/moe_prefill.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <stdexcept>

namespace crocinfer {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr int kTM = 16;  // rows per tile
constexpr int kPlanWg = 256;

inline int clamp_e(int e, int E) { return e < 0 ? 0 : (e >= E ? E - 1 : e); }

// Workspace layout (64-byte aligned pieces).
struct Ws {
  int32_t *counts, *meta, *list, *tile_e, *tile_r0, *tile_n;
  uint16_t *xg, *act;
  float* y;
  size_t bytes;
};

inline size_t up64(size_t b) { return (b + 63) / 64 * 64; }

Ws layout(const MoeDecodeShape& s, void* base) {
  const size_t R = static_cast<size_t>(s.M) * s.topk;
  const size_t T = (R + kTM - 1) / kTM + s.E;  // tiles: each expert's last one may be partial
  const int I = s.N2 / 2;
  char* p = static_cast<char*>(base);
  size_t o = 0;
  Ws w{};
  auto take = [&](size_t b) {
    char* q = p ? p + o : nullptr;
    o += up64(b);
    return q;
  };
  w.counts = reinterpret_cast<int32_t*>(take(s.E * 4));
  w.meta = reinterpret_cast<int32_t*>(take(64));
  w.list = reinterpret_cast<int32_t*>(take(R * 4));
  w.tile_e = reinterpret_cast<int32_t*>(take(T * 4));
  w.tile_r0 = reinterpret_cast<int32_t*>(take(T * 4));
  w.tile_n = reinterpret_cast<int32_t*>(take(T * 4));
  w.xg = reinterpret_cast<uint16_t*>(take(R * s.K * 2));
  w.act = reinterpret_cast<uint16_t*>(take(R * I * 2));
  w.y = reinterpret_cast<float*>(take(R * s.H * 4));
  w.bytes = o;
  return w;
}

// ---- grouped GEMMs ---------------------------------------------------------------------------------
// A thread computes kTM rows x NC columns of one tile (rows r0 .. r0 + 15 of the grouped list, all of
// expert e; rows past the tile's count belong to the next expert or lie past the list and are not
// stored). K in steps of 16, two per iteration with ping-pong buffers; the 128-row K blocks
// accumulate separately and fold in with their scale.

struct GemmParams {
  const uint16_t* a;  // grouped rows [R][K] fp16 (decode K order)
  const uint8_t* w;   // [E][K][N] e4m3
  const float* s;     // [E][K / 128][N / 128]
  const int32_t *tile_e, *tile_r0, *tile_n, *meta, *list;
  const float* topk_w;
  uint16_t* act;      // gate_up: [R][N / 2] fp16 (decode K order), bf16-rounded values
  float* y;           // down: [R][N] fp32, row = token * topk + slot
  int R, K, N, nbc;
};

template <int NC>
using Raw = esimd::simd<uint32_t, NC * 4>;  // [16 K][NC] e4m3 as VNNI dwords

template <int NC>
inline Raw<NC> load_w(const GemmParams& p, const uint8_t* wb, int n0, int k0) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint8_t, NC * 16> v = esimd::load_2d<uint8_t, 16, 16, NC / 16, false, true>(
      wb, static_cast<uint32_t>(p.N) - 1, static_cast<uint32_t>(p.K) - 1, static_cast<uint32_t>(p.N) - 1, n0, k0);
  return v.template bit_cast_view<uint32_t>();
}

inline esimd::simd<uint16_t, kTM * 16> load_a(const GemmParams& p, int r0, int k0) SYCL_ESIMD_FUNCTION {
  return esimd::load_2d<uint16_t, 16, kTM, 1, false, false>(p.a, static_cast<uint32_t>(p.K) * 2 - 1,
                                                            static_cast<uint32_t>(p.R) - 1,
                                                            static_cast<uint32_t>(p.K) * 2 - 1, k0, r0);
}

// acc[i][b] += A rows 8i.. (16 K) x B block b (16 K x 16 columns), e4m3 decoded to fp16 x 2^-8.
template <int NB>
inline void mma(esimd::simd<float, 128> (&acc)[kTM / 8][NB], esimd::simd<uint16_t, kTM * 16>& a,
                esimd::simd<uint32_t, NB * 64>& w) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    esimd::simd<uint32_t, 64> d = w.template select<64, 1>(b * 64);
    esimd::simd<uint32_t, 128> B;
    B.template select<64, 1>(0) = ((d << 8) & 0x80008000u) | ((d << 7) & 0x3F803F80u);
    B.template select<64, 1>(64) = (d & 0x80008000u) | ((d >> 1) & 0x3F803F80u);
    esimd::simd<sycl::half, 256> Bh = B.template bit_cast_view<sycl::half>().read();
#pragma unroll
    for (int i = 0; i < kTM / 8; ++i) {
      esimd::simd<uint16_t, 128> A = a.template select<128, 1>(i * 128);
      acc[i][b] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc[i][b], Bh,
                                                                         A.template bit_cast_view<sycl::half>().read());
    }
  }
}

template <int NB>
inline void zero(esimd::simd<float, 128> (&acc)[kTM / 8][NB]) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < kTM / 8; ++i)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[i][b] = 0.f;
}

template <int NB>
inline void fold(esimd::simd<float, 128> (&acc)[kTM / 8][NB], esimd::simd<float, 128> (&blk)[kTM / 8][NB],
                 float sc) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < kTM / 8; ++i)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[i][b] += blk[i][b] * sc;
}

// gate_up: NC gate columns n0 .. and the matching NC up columns I + n0 .. per thread.
template <int NC, int GRF>
struct GateUpKernel {
  GemmParams p;
  auto get(syclex::properties_tag) const { return syclex::properties{sycl::ext::intel::experimental::grf_size<GRF>}; }
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int NB = NC / 16, RB = kTM / 8;
    const int g = static_cast<int>(it.get_global_id(0));  // tile t's column blocks share a work-group
    const int t = g / p.nbc, n0 = (g % p.nbc) * NC;
    if (t >= p.meta[0]) return;
    const int e = p.tile_e[t], r0 = p.tile_r0[t], nrows = p.tile_n[t];
    const int I = p.N / 2;
    const uint8_t* wb = p.w + static_cast<size_t>(e) * p.K * p.N;
    esimd::simd<float, 128> ag[RB][NB], au[RB][NB], bg[RB][NB], bu[RB][NB];
    zero<NB>(ag), zero<NB>(au);
    esimd::simd<uint16_t, kTM * 16> x0 = load_a(p, r0, 0), x1;
    Raw<NC> g0 = load_w<NC>(p, wb, n0, 0), u0 = load_w<NC>(p, wb, I + n0, 0), g1, u1;
    const float* srow = p.s + static_cast<size_t>(e) * (p.K / 128) * (p.N / 128);
    for (int k0 = 0; k0 < p.K; k0 += 32) {
      x1 = load_a(p, r0, k0 + 16);
      g1 = load_w<NC>(p, wb, n0, k0 + 16);
      u1 = load_w<NC>(p, wb, I + n0, k0 + 16);
      if (k0 % 128 == 0) zero<NB>(bg), zero<NB>(bu);
      mma<NB>(bg, x0, g0);
      mma<NB>(bu, x0, u0);
      if (k0 + 32 < p.K) {
        x0 = load_a(p, r0, k0 + 32);
        g0 = load_w<NC>(p, wb, n0, k0 + 32);
        u0 = load_w<NC>(p, wb, I + n0, k0 + 32);
      }
      mma<NB>(bg, x1, g1);
      mma<NB>(bu, x1, u1);
      if ((k0 + 32) % 128 == 0) {
        const float* sk = srow + static_cast<size_t>(k0 / 128) * (p.N / 128);
        fold<NB>(ag, bg, sk[n0 / 128] * 256.0f);
        fold<NB>(au, bu, sk[(I + n0) / 128] * 256.0f);
      }
    }
    // act = bf16(silu(g) * u), stored as fp16 in the decode K order (per 16: 8 even, then 8 odd)
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int i = 0; i < RB; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int m = 8 * i + r;
          if (m >= nrows) break;
          esimd::simd<float, 16> gv = ag[i][b].template select<16, 1>(r * 16);
          esimd::simd<float, 16> uv = au[i][b].template select<16, 1>(r * 16);
          esimd::simd<float, 16> av = gv / (1.0f + esimd::exp(-gv)) * uv;
          esimd::simd<uint32_t, 16> bits = av.template bit_cast_view<uint32_t>();
          bits = ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) << 16;  // bf16 round, as moe_decode
          esimd::simd<sycl::half, 16> h = bits.template bit_cast_view<float>().read();
          esimd::simd<uint16_t, 16> hb = h.template bit_cast_view<uint16_t>().read(), o;
          o.template select<8, 1>(0) = hb.template select<8, 2>(0);
          o.template select<8, 1>(8) = hb.template select<8, 2>(1);
          esimd::block_store<uint16_t, 16>(p.act + static_cast<size_t>(r0 + m) * I + n0 + 16 * b, o);
        }
  }
};

// down: NC output columns n0 .. per thread; y[row] = (act @ W2[e]) * routing weight.
template <int NC, int GRF>
struct DownKernel {
  GemmParams p;
  auto get(syclex::properties_tag) const { return syclex::properties{sycl::ext::intel::experimental::grf_size<GRF>}; }
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int NB = NC / 16, RB = kTM / 8;
    const int g = static_cast<int>(it.get_global_id(0));  // tile t's column blocks share a work-group
    const int t = g / p.nbc, n0 = (g % p.nbc) * NC;
    if (t >= p.meta[0]) return;
    const int e = p.tile_e[t], r0 = p.tile_r0[t], nrows = p.tile_n[t];
    const uint8_t* wb = p.w + static_cast<size_t>(e) * p.K * p.N;
    esimd::simd<float, 128> acc[RB][NB], blk[RB][NB];
    zero<NB>(acc);
    esimd::simd<uint16_t, kTM * 16> x0 = load_a(p, r0, 0), x1;
    Raw<NC> w0 = load_w<NC>(p, wb, n0, 0), w1;
    const float* srow = p.s + static_cast<size_t>(e) * (p.K / 128) * (p.N / 128);
    for (int k0 = 0; k0 < p.K; k0 += 32) {
      x1 = load_a(p, r0, k0 + 16);
      w1 = load_w<NC>(p, wb, n0, k0 + 16);
      if (k0 % 128 == 0) zero<NB>(blk);
      mma<NB>(blk, x0, w0);
      if (k0 + 32 < p.K) {
        x0 = load_a(p, r0, k0 + 32);
        w0 = load_w<NC>(p, wb, n0, k0 + 32);
      }
      mma<NB>(blk, x1, w1);
      if ((k0 + 32) % 128 == 0) fold<NB>(acc, blk, srow[static_cast<size_t>(k0 / 128) * (p.N / 128) + n0 / 128] * 256.0f);
    }
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int m = 8 * i + r;
        if (m >= nrows) break;
        const int row = p.list[r0 + m];
        const float rw = p.topk_w[row];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          esimd::simd<float, 16> v = acc[i][b].template select<16, 1>(r * 16) * rw;
          esimd::block_store<float, 16>(p.y + static_cast<size_t>(row) * p.N + n0 + 16 * b, v);
        }
      }
  }
};

template <typename Kern>
sycl::event launch(sycl::queue& q, const GemmParams& p, int tiles, int wg) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(tiles) * p.nbc, wg), Kern{p});
}

}  // namespace

std::string moe_prefill_check(const MoeDecodeShape& s) {
  if (s.M < 1 || s.E < 1 || s.topk < 1 || s.topk > 8) return "bad M / E / top-k";
  if (s.K % 128 || s.N2 % 256 || s.H % 128) return "K, N2 / 2 and H must be multiples of 128";
  return "";
}

size_t moe_prefill_workspace_bytes(const MoeDecodeShape& s) { return layout(s, nullptr).bytes; }

sycl::event moe_prefill(sycl::queue& q, const MoeDecodeShape& s, const MoeDecodeArgs& a, int ldx,
                        std::vector<sycl::event>* ev) {
  auto rec = [ev](sycl::event e) {
    if (ev) ev->push_back(e);
    return e;
  };
  if (const std::string e = moe_prefill_check(s); !e.empty()) throw std::runtime_error("moe_prefill: " + e);
  if (a.x_scale) throw std::runtime_error("moe_prefill: bf16 x only");
  if (ldx % 8 || reinterpret_cast<uintptr_t>(a.x) % 16 || reinterpret_cast<uintptr_t>(a.workspace) % 64)
    throw std::runtime_error("moe_prefill: alignment");
  const Ws w = layout(s, a.workspace);
  const int M = s.M, K = s.K, N2 = s.N2, H = s.H, E = s.E, topk = s.topk, I = N2 / 2;
  const int R = M * topk;
  const int T = (R + kTM - 1) / kTM + E;
  const int32_t* tid = a.topk_ids;

  // 1. plan: per-expert counts, then each expert's rows in order and its tiles
  int32_t* counts = w.counts;
  rec(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * kPlanWg, kPlanWg), [=](sycl::nd_item<1> it) {
    const int e = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
    int c = 0;
    for (int i = l; i < R; i += kPlanWg) c += clamp_e(tid[i], E) == e;
    c = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
    if (l == 0) counts[e] = c;
  }));
  int32_t *meta = w.meta, *list = w.list, *tile_e = w.tile_e, *tile_r0 = w.tile_r0, *tile_n = w.tile_n;
  rec(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(E) * kPlanWg, kPlanWg), [=](sycl::nd_item<1> it) {
    auto grp = it.get_group();
    const int e = static_cast<int>(it.get_group(0)), l = static_cast<int>(it.get_local_id(0));
    int off = 0, toff = 0, tall = 0;
    for (int j = l; j < E; j += kPlanWg) {
      const int c = counts[j], nt = (c + kTM - 1) / kTM;
      if (j < e) off += c, toff += nt;
      tall += nt;
    }
    off = sycl::reduce_over_group(grp, off, sycl::plus<int>());
    toff = sycl::reduce_over_group(grp, toff, sycl::plus<int>());
    tall = sycl::reduce_over_group(grp, tall, sycl::plus<int>());
    if (e == 0 && l == 0) meta[0] = tall;
    int run = 0;
    for (int base = 0; base < R; base += kPlanWg) {
      const int i = base + l;
      const int hit = i < R && clamp_e(tid[i], E) == e;
      const int pre = sycl::exclusive_scan_over_group(grp, hit, sycl::plus<int>());
      if (hit) list[off + run + pre] = i;
      run += sycl::reduce_over_group(grp, hit, sycl::plus<int>());
    }
    const int c = counts[e], nt = (c + kTM - 1) / kTM;
    for (int t = l; t < nt; t += kPlanWg) {
      tile_e[toff + t] = e;
      tile_r0[toff + t] = off + t * kTM;
      tile_n[toff + t] = sycl::min(kTM, c - t * kTM);
    }
  }));

  // 2. gather x rows in grouped order -> fp16, decode K order
  {
    const uint16_t* x = static_cast<const uint16_t*>(a.x);
    uint16_t* xg = w.xg;
    rec(q.parallel_for(sycl::range<2>(R, K / 16), [=](sycl::id<2> i) {
      const int pidx = static_cast<int>(i[0]), k0 = static_cast<int>(i[1]) * 16;
      const int tok = list[pidx] / topk;
      const uint16_t* src = x + static_cast<size_t>(tok) * ldx + k0;
      const sycl::vec<uint16_t, 8> v0 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src);
      const sycl::vec<uint16_t, 8> v1 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src + 8);
      sycl::vec<uint16_t, 8> ev, od;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t lo = j < 4 ? v0[2 * j] : v1[2 * j - 8], hi = j < 4 ? v0[2 * j + 1] : v1[2 * j - 7];
        ev[j] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sycl::bit_cast<float>(static_cast<uint32_t>(lo) << 16)));
        od[j] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sycl::bit_cast<float>(static_cast<uint32_t>(hi) << 16)));
      }
      uint16_t* dst = xg + static_cast<size_t>(pidx) * K + k0;
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(dst) = ev;
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(dst + 8) = od;
    }));
  }

  // 3. gate_up and 4. down (tile widths: gate_up 16 + 16 columns at 256 registers, down 32 columns at
  // 128; measured at M 1024 against 32 / 16 / 64-column variants). gate_up's 16 column blocks of a
  // tile form one work-group, so they share the tile's rows through L1: 795 -> 613 us at M 1024
  // (the weights alone take ~460 us to read); the down projection gains nothing from it.
  GemmParams gp{};
  gp.a = w.xg, gp.w = a.w13, gp.s = a.s13, gp.tile_e = tile_e, gp.tile_r0 = tile_r0, gp.tile_n = tile_n;
  gp.meta = meta, gp.list = list, gp.topk_w = a.topk_w, gp.act = w.act, gp.y = w.y;
  gp.R = R, gp.K = K, gp.N = N2, gp.nbc = I / 16;
  rec(launch<GateUpKernel<16, 256>>(q, gp, T, gp.nbc % 16 ? 8 : 16));  // nbc = I / 16, a multiple of 8
  GemmParams dp = gp;
  dp.a = w.act, dp.w = a.w2, dp.s = a.s2, dp.K = I, dp.N = H, dp.nbc = H / 32;
  rec(launch<DownKernel<32, 128>>(q, dp, T, 1));

  // 5. sum over the slots (fixed order) + the gated shared expert
  const float* y = w.y;
  const float* add = a.add;
  const float* adds = a.add_scale;
  uint16_t* out = a.out;
  return rec(q.parallel_for(sycl::range<2>(M, H / 4), [=](sycl::id<2> i) {
    const int t = static_cast<int>(i[0]), n = static_cast<int>(i[1]) * 4;
    sycl::float4 acc(0.f);
    for (int j = 0; j < topk; ++j)
      acc += *reinterpret_cast<const sycl::float4*>(y + (static_cast<size_t>(t) * topk + j) * H + n);
    if (add) {
      const sycl::float4 av = *reinterpret_cast<const sycl::float4*>(add + static_cast<size_t>(t) * H + n);
      acc += adds ? av * adds[t] : av;
    }
    sycl::vec<uint16_t, 4> o;
    for (int c = 0; c < 4; ++c) {
      uint32_t u = sycl::bit_cast<uint32_t>(acc[c]);
      u += 0x7FFFu + ((u >> 16) & 1u);
      o[c] = static_cast<uint16_t>(u >> 16);
    }
    *reinterpret_cast<sycl::vec<uint16_t, 4>*>(out + static_cast<size_t>(t) * H + n) = o;
  }));
}

}  // namespace crocinfer

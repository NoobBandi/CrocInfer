// SPDX-License-Identifier: Apache-2.0
// Prefill attention on DPAS, see attention_prefill in include/crocinfer/attention.h.
//
// One thread per query token; its 8 query heads (which share the rank's KV head) are the 8 rows of
// every DPAS. The thread walks the keys 0 .. pos in tiles of 32 and skips the tiles in which it
// attends to nothing (QSA rows: blocks not selected, outside the tail):
//   S = Q K^T: per 16 dims, Q rows [8 x 16] (L1-resident, reloaded) times K^T from a transposed
//     2D block load of the cache rows (the dword pairs of a key row are VNNI pairs for bf16);
//   scale 1/16, mask (causal; QSA rows: the selected blocks and the tail), online softmax per head
//     (row) in fp32;
//   O += P V with P rounded to bf16 (the oracle's flash attention rounds the probabilities; the
//     running sum keeps fp32), V from a VNNI-transformed 2D block load;
//   out = bf16(bf16(O / l) * bf16(sigmoid(gate))), as attention().
// The 2D loads read cache rows < pos0 + M only (rows past the surface read as zero), so stale rows of
// the cache never reach a product.
#include "crocinfer/attention.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <limits>

#include "crocinfer/qsa.h"

namespace crocinfer {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kKT = 32;      // keys per tile
constexpr int kDB = kHeadDim / 16;  // 16-dim blocks of a head
constexpr int kThreadsPerWg = 8;

struct Params {
  const uint16_t* q;     // [M][8][256]
  const uint16_t* gate;  // gate of head h of row m at gate[m * ldg + h * 512]
  const uint16_t* kc;
  const uint16_t* vc;
  const uint32_t* bm;    // QSA bitmaps [M][bm_ld]
  uint16_t* out;         // [M][ldo], 8 * 256 used
  int M, pos0, ldg, bm_ld, ldo;
};

template <int N>
inline esimd::simd<uint32_t, N> bf16_bits(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;  // round to nearest even (no NaN here)
}
template <int N>
inline esimd::simd<float, N> rbf(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = bf16_bits<N>(v) << 16;
  return u.template bit_cast_view<float>();
}

struct AttnPrefillKernel {
  Params p;

  auto get(syclex::properties_tag) const {
    return syclex::properties{sycl::ext::intel::experimental::grf_size<256u>};
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_global_id(0));
    if (gid >= p.M) return;
    const int m = p.M - 1 - gid;  // the longest rows first
    const int ps = p.pos0 + m;
    const int nb = (ps + 1) / kQsaRatio;
    const bool sparse = nb > kQsaTopBlocks;
    const uint32_t* bm = p.bm + static_cast<size_t>(m) * p.bm_ld;
    const int tail0 = nb * kQsaRatio;
    // K / V cache surfaces: rows of 512 bytes, the valid rows 0 .. pos0 + M - 1
    const uint32_t SW = kHeadDim * 2 - 1, SH = static_cast<uint32_t>(p.pos0 + p.M - 1), SP = kHeadDim * 2 - 1;
    const uint16_t* qrow = p.q + static_cast<size_t>(m) * kQPerKv * kHeadDim;
    const uint32_t* kc32 = reinterpret_cast<const uint32_t*>(p.kc);
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    esimd::simd<float, 128> O[kDB];  // 16 dims x 8 heads each: element (head r, dim c) at r * 16 + c
#pragma unroll
    for (int t = 0; t < kDB; ++t) O[t] = 0.f;
    esimd::simd<float, 8> mrow = kNegInf, lrow = 0.f;
    const esimd::simd<uint32_t, 16> lane(0, 1);

    for (int kt = 0; kt <= ps; kt += kKT) {
      const int lastk = ps - kt;  // keys j <= lastk of the tile are causal-visible
      const uint32_t causal = lastk >= kKT - 1 ? 0xFFFFFFFFu : ((2u << lastk) - 1u);
      uint32_t km = causal;
      if (sparse) {
        const uint32_t bb = (bm[kt >> 7] >> ((kt >> 2) & 31)) & 0xFFu;  // the tile's 8 blocks
        km = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) km |= ((bb >> i) & 1u) * (0xFu << (4 * i));
        if (kt + kKT - 1 >= tail0) {
          const int a = tail0 > kt ? tail0 - kt : 0;
          km |= causal & ~((1u << a) - 1u);
        }
      }
      if (km == 0) continue;

      // S = Q K^T: keys kt .. kt + 15 in S0, kt + 16 .. kt + 31 in S1
      esimd::simd<float, 128> S0 = 0.f, S1 = 0.f;
#pragma unroll
      for (int d0 = 0; d0 < kHeadDim; d0 += 16) {
        esimd::simd<uint16_t, 128> A =
            esimd::load_2d<uint16_t, 16, 8, 1, false, false>(qrow, kHeadDim * 2 - 1, kQPerKv - 1, kHeadDim * 2 - 1, d0, 0);
        esimd::simd<uint32_t, 128> B0 = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(kc32, SW, SH, SP, d0 / 2, kt);
        esimd::simd<uint32_t, 128> B1 = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(kc32, SW, SH, SP, d0 / 2, kt + 16);
        S0 = xmx::dpas<8, 8, float, float, bf16, bf16>(S0, B0.template bit_cast_view<bf16>().read(),
                                                        A.template bit_cast_view<bf16>().read());
        S1 = xmx::dpas<8, 8, float, float, bf16, bf16>(S1, B1.template bit_cast_view<bf16>().read(),
                                                        A.template bit_cast_view<bf16>().read());
      }
      S0 *= 0.0625f;  // 256^-0.5
      S1 *= 0.0625f;
      if (km != 0xFFFFFFFFu) {
        const esimd::simd<uint32_t, 16> kmv0 = km, kmv1 = km >> 16;
        const esimd::simd<float, 16> zero = 0.f, ninf = kNegInf;
        const esimd::simd<float, 16> a0 = esimd::merge(zero, ninf, ((kmv0 >> lane) & 1u) != 0);
        const esimd::simd<float, 16> a1 = esimd::merge(zero, ninf, ((kmv1 >> lane) & 1u) != 0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          S0.template select<16, 1>(r * 16) += a0;
          S1.template select<16, 1>(r * 16) += a1;
        }
      }
      // online softmax per head (row)
      esimd::simd<float, 8> mt;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        mt[r] = esimd::hmax<float>(esimd::max<float, 16>(S0.template select<16, 1>(r * 16).read(),
                                                         S1.template select<16, 1>(r * 16).read()));
      const esimd::simd<float, 8> mnew = esimd::max<float, 8>(mrow, mt);
      const esimd::simd<float, 8> alpha = esimd::exp(mrow - mnew);  // 0 on the first tile
      mrow = mnew;
      esimd::simd<float, 8> ts;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        S0.template select<16, 1>(r * 16) = esimd::exp(S0.template select<16, 1>(r * 16) - mnew[r]);
        S1.template select<16, 1>(r * 16) = esimd::exp(S1.template select<16, 1>(r * 16) - mnew[r]);
        ts[r] = esimd::reduce<float>(S0.template select<16, 1>(r * 16) + S1.template select<16, 1>(r * 16),
                                     std::plus<>());
      }
      lrow = lrow * alpha + ts;
      if ((alpha != 1.f).any()) {
#pragma unroll
        for (int t = 0; t < kDB; ++t)
#pragma unroll
          for (int r = 0; r < 8; ++r) O[t].template select<16, 1>(r * 16) *= alpha[r];
      }
      esimd::simd<uint16_t, 128> P0 = bf16_bits<128>(S0), P1 = bf16_bits<128>(S1);

      // O += P V, 32 dims per V load (two 16-dim blocks of 32 keys, VNNI)
#pragma unroll
      for (int d0 = 0; d0 < kHeadDim; d0 += 32) {
        esimd::simd<uint16_t, 1024> V = esimd::load_2d<uint16_t, 16, 32, 2, false, true>(p.vc, SW, SH, SP, d0, kt);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          esimd::simd<float, 128>& o = O[d0 / 16 + b];
          o = xmx::dpas<8, 8, float, float, bf16, bf16>(
              o, V.template select<256, 1>(b * 512).template bit_cast_view<bf16>().read(),
              P0.template bit_cast_view<bf16>().read());
          o = xmx::dpas<8, 8, float, float, bf16, bf16>(
              o, V.template select<256, 1>(b * 512 + 256).template bit_cast_view<bf16>().read(),
              P1.template bit_cast_view<bf16>().read());
        }
      }
    }

    // out = bf16(bf16(O / l) * bf16(sigmoid(gate)))
    const esimd::simd<float, 8> il = 1.0f / lrow;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      esimd::simd<float, kHeadDim> o;
#pragma unroll
      for (int t = 0; t < kDB; ++t) o.template select<16, 1>(t * 16) = O[t].template select<16, 1>(r * 16);
      o = rbf<kHeadDim>(o * il[r]);
      esimd::simd<uint16_t, kHeadDim> gb =
          esimd::block_load<uint16_t, kHeadDim>(p.gate + static_cast<size_t>(m) * p.ldg + r * 2 * kHeadDim);
      esimd::simd<uint32_t, kHeadDim> gu = gb;
      gu <<= 16;
      esimd::simd<float, kHeadDim> g = gu.template bit_cast_view<float>();
      g = rbf<kHeadDim>(1.0f / (1.0f + esimd::exp(-g)));
      esimd::simd<uint16_t, kHeadDim> res = bf16_bits<kHeadDim>(o * g);
      esimd::block_store<uint16_t, kHeadDim>(p.out + static_cast<size_t>(m) * p.ldo + r * kHeadDim, res);
    }
  }
};

}  // namespace

const char* attention_prefill_check(const AttnPrefillDesc& d) {
  const auto al = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (d.M < 1 || d.pos0 < 0) return "empty shape";
  if (!d.q || !d.gate || !d.k_cache || !d.v_cache || !d.out) return "null pointer";
  if (d.pos0 + d.M > (kQsaTopBlocks + 1) * kQsaRatio - 1 && !d.bitmap) return "rows past 2051 positions need the QSA bitmap";
  if (!al(d.q, 64) || !al(d.k_cache, 64) || !al(d.v_cache, 64)) return "q / k_cache / v_cache must be 64-byte aligned";
  if (!al(d.gate, 16) || d.ldg % 8 || !al(d.out, 16) || d.ldo % 8 || (d.ldo && d.ldo < kQPerKv * kHeadDim))
    return "gate / out rows must be 16-byte aligned (ldo 0 or >= 2048)";
  return "";
}

sycl::event attention_prefill(sycl::queue& q, const AttnPrefillDesc& d) {
  Params p{};
  p.q = d.q, p.gate = d.gate, p.kc = d.k_cache, p.vc = d.v_cache, p.bm = d.bitmap, p.out = d.out;
  p.M = d.M, p.pos0 = d.pos0, p.ldg = d.ldg, p.bm_ld = d.bitmap_ld, p.ldo = d.ldo > 0 ? d.ldo : kQPerKv * kHeadDim;
  const size_t n = (static_cast<size_t>(d.M) + kThreadsPerWg - 1) / kThreadsPerWg * kThreadsPerWg;
  return q.parallel_for(sycl::nd_range<1>(n, kThreadsPerWg), AttnPrefillKernel{p});
}

}  // namespace crocinfer

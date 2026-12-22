// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano vision attention (head_dim 128, every row attends to every row of the image), see
// include/crocinfer/pixtral.h.
//
// One thread = 8 queries of one head, 16 threads per work-group = 128 queries; work-groups head-major
// (those in flight share one head's keys and values in L2); keys in tiles of 32, the next tile
// prefetched into L1. Per tile:
//   S [8 queries x 16 keys] += Q [8 x 16 dims] (rows, kept in registers) x K^T [16 dims x 16 keys]
//     (transposed dword load of the key rows = the VNNI B operand), 8 dim steps, two 16-key halves;
//   keys past N are masked, p = exp2(s * c - m * c) with c = 128^-0.5 * log2(e), online max and sum
//   per query row;
//   O [8 x 16 dims] += P [8 x 16 keys] (bf16-rounded p, row-major A operand) x V [16 keys x 16 dims]
//     (VNNI-transformed 2D load of the value rows), 8 dim blocks.
// out = bf16(O / l), 128 contiguous bf16 per query.
//
// Built into libcrocinfer_vision_attn with the large register file (see vision_attn.cpp).
#include <sycl/ext/intel/esimd.hpp>

#include <limits>

#include "crocinfer/pixtral.h"

namespace crocinfer::pixtral {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kQ = 8;        // queries per thread (DPAS repeat count)
constexpr int kThreads = 16;
constexpr int kQPerWg = kQ * kThreads;
constexpr int kKT = 32;      // keys per tile
constexpr int kSteps = kHeadDim / 16;  // 16-dim steps of Q K^T and 16-dim blocks of O

struct PixtralAttnParams {
  const uint16_t* qh;
  const uint16_t* kh;
  const uint16_t* vh;
  uint16_t* out;
  int N, ld, ldo, col0, qblocks;
  float c;
};

template <int N>
inline esimd::simd<uint16_t, N> to_bf16_bits(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

struct PixtralAttnKernel {
  PixtralAttnParams p;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    const int g = static_cast<int>(it.get_group(0));
    const int head = g / p.qblocks;
    const int q0 = (g % p.qblocks) * kQPerWg + t * kQ;
    if (q0 >= p.N) return;
    const size_t hoff = static_cast<size_t>(head) * p.ld * kHeadDim;
    const uint16_t* qb = p.qh + hoff;
    const uint16_t* kb = p.kh + hoff;
    const uint16_t* vb = p.vh + hoff;
    constexpr uint32_t RW = kHeadDim * 2 - 1;  // row surface: 256 bytes
    const uint32_t RH = static_cast<uint32_t>(p.N) - 1;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    // Q as A operands [8 queries x 16 dims], one per 16-dim step
    esimd::simd<uint16_t, kQ * 16> Q[kSteps];
#pragma unroll
    for (int d = 0; d < kSteps; ++d) Q[d] = esimd::load_2d<uint16_t, 16, kQ, 1, false, false>(qb, RW, RH, RW, d * 16, q0);

    esimd::simd<float, kQ * 16> O[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) O[i] = 0.f;
    esimd::simd<float, kQ> m = kNegInf, l = 0.f;
    const float c = p.c;
    const uint32_t* kb32 = reinterpret_cast<const uint32_t*>(kb);

    for (int key0 = 0; key0 < p.N; key0 += kKT) {
      {  // L1 prefetch of the next tile (past the surface: dropped)
        constexpr esimd::properties pf{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                       esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll
        for (int x = 0; x < kHeadDim; x += 32) {
          esimd::prefetch_2d<uint16_t, 32, kKT, 1>(kb, RW, RH, RW, x, key0 + kKT, pf);
          esimd::prefetch_2d<uint16_t, 32, kKT, 1>(vb, RW, RH, RW, x, key0 + kKT, pf);
        }
      }
      esimd::simd<float, kQ * 16> S[2];
      S[0] = 0.f;
      S[1] = 0.f;
#pragma unroll
      for (int d = 0; d < kSteps; ++d) {
        const auto A = Q[d].template bit_cast_view<bf16>().read();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          esimd::simd<uint32_t, 128> B =
              esimd::load_2d<uint32_t, 8, 16, 1, true, false>(kb32, RW, RH, RW, d * 8, key0 + h * 16);
          S[h] = xmx::dpas<8, kQ, float, float, bf16, bf16>(S[h], B.template bit_cast_view<bf16>().read(), A);
        }
      }
      const int nvalid = p.N - key0;
      if (nvalid < kKT) {
        esimd::simd<float, 16> mk[2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 16; ++j) mk[h][j] = h * 16 + j < nvalid ? 0.f : kNegInf;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int r = 0; r < kQ; ++r) S[h].template select<16, 1>(r * 16) += mk[h];
      }
      esimd::simd<float, kQ> mt;
#pragma unroll
      for (int r = 0; r < kQ; ++r) {
        const esimd::simd<float, 16> a = S[0].template select<16, 1>(r * 16), b = S[1].template select<16, 1>(r * 16);
        mt[r] = esimd::hmax<float>(esimd::max<float, 16>(a, b));
      }
      const esimd::simd<float, kQ> mnew = esimd::max<float, kQ>(m, mt);
      const esimd::simd<float, kQ> alpha = esimd::exp2((m - mnew) * c);  // 0 on the first tile
      m = mnew;
      esimd::simd<float, kQ> ts = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int r = 0; r < kQ; ++r) {
          esimd::simd<float, 16> s = esimd::exp2(S[h].template select<16, 1>(r * 16) * c - mnew[r] * c);
          S[h].template select<16, 1>(r * 16) = s;
          ts[r] += esimd::reduce<float>(s, std::plus<>());
        }
      l = l * alpha + ts;
      if ((alpha != 1.f).any()) {
#pragma unroll
        for (int i = 0; i < kSteps; ++i)
#pragma unroll
          for (int r = 0; r < kQ; ++r) O[i].template select<16, 1>(r * 16) *= alpha[r];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<bf16, kQ * 16> P = S[h];  // hardware f32 -> bf16, round to nearest even
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
          esimd::simd<uint16_t, 256> V =
              esimd::load_2d<uint16_t, 16, 16, 1, false, true>(vb, RW, RH, RW, i * 16, key0 + h * 16);
          O[i] = xmx::dpas<8, kQ, float, float, bf16, bf16>(O[i], V.template bit_cast_view<bf16>().read(), P);
        }
      }
    }

    const esimd::simd<float, kQ> il = 1.0f / l;
    const int nq = p.N - q0 < kQ ? p.N - q0 : kQ;
#pragma unroll
    for (int r = 0; r < kQ; ++r) {
      if (r >= nq) break;
      esimd::simd<float, kHeadDim> row;
#pragma unroll
      for (int i = 0; i < kSteps; ++i) row.template select<16, 1>(i * 16) = O[i].template select<16, 1>(r * 16) * il[r];
      uint16_t* orow = p.out + static_cast<size_t>(q0 + r) * p.ldo + (p.col0 + head) * kHeadDim;
      esimd::block_store<uint16_t, kHeadDim>(orow, to_bf16_bits<kHeadDim>(row));
    }
  }
};

}  // namespace

sycl::event attention(sycl::queue& q, const uint16_t* qh, const uint16_t* kh, const uint16_t* vh, int N, int ld,
                      int G, uint16_t* out, int ldo, int col0) {
  PixtralAttnParams p{};
  p.qh = qh, p.kh = kh, p.vh = vh, p.out = out, p.N = N, p.ld = ld, p.ldo = ldo, p.col0 = col0;
  p.qblocks = (N + kQPerWg - 1) / kQPerWg;
  p.c = 0.08838834764831845f * 1.4426950408889634f;  // 128^-0.5 * log2(e)
  const size_t groups = static_cast<size_t>(p.qblocks) * G;
  return q.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads), PixtralAttnKernel{p});
}

}  // namespace crocinfer::pixtral

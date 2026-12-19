// SPDX-License-Identifier: Apache-2.0
// Qwen4 vision attention (head_dim 72, bidirectional within each segment), see include/crocinfer/vision.h.
//
// One thread = 16 queries of one head, 16 threads per work-group = 256 queries of a segment; work-groups
// head-major (those in flight share one head's keys and values in L2); keys in tiles of 32, the next
// tile prefetched into L1. The scores are computed transposed, S^T = K Q^T, so a DPAS result row is one key for 16 queries (one
// per lane) and the per-query max and sum of the online softmax are plain vector ops over rows:
//   S^T [8 keys x 16 queries] += K [8 keys x 16 dims] (2D block load of the key rows) x Q^T [16 dims x
//     16 queries] (transposed dword load of the query rows = the VNNI B operand), head_dim 72 in five
//     16-dim steps (dims 72..79 lie past the 144-byte surface and read as zero);
//   keys past the segment end are masked, then p = exp2(s * c - m * c) with c = 72^-0.5 * log2(e);
//   O^T [8 dims x 16 queries] += V^T [8 dims x 16 keys] (2D block load of the transposed v, nine
//     8-dim row groups = exactly 72) x P^T [16 keys x 16 queries] (VNNI pairs of bf16-rounded p rows).
// The output O^T / l is transposed in registers and stored as 72 contiguous bf16 per query. Measured on
// one B70: 109 TFLOPS (head_dim 72 counted) at 16K keys, 11.3 ms per layer.
//
// Built as its own shared library (CMakeLists.txt): the kernel needs 256 registers per thread, and the
// ahead-of-time build ignores the per-kernel grf_size property (every ESIMD kernel compiles with 128),
// so this file's device code alone is compiled with the large register file.
#include <sycl/ext/intel/esimd.hpp>

#include <limits>

#include "crocinfer/vision.h"

namespace crocinfer::vision {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

// ---------------------------------------------------------------------------------------------------
// attention

constexpr int kQB = 16;  // queries per thread
constexpr int kThreads = kAttnQueriesPerWg / kQB;
constexpr int kDSteps = 5;  // 16-dim steps of QK^T (80 >= 72)
constexpr int kDGroups = kHeadDim / 8;  // 8-dim row groups of O^T

struct AttnParams {
  const AttnWg* wgs;
  const uint16_t* qh;
  const uint16_t* kh;
  const uint16_t* vt;
  uint16_t* out;
  int ld, n_wgs;
  float c;  // scale * log2(e)
};

template <int N>
inline esimd::simd<uint32_t, N> rne_lo(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
template <int N>
inline esimd::simd<uint32_t, N> rne_hi(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

template <int KT, int PF>
struct AttnKernel {
  AttnParams p;

  static constexpr int SG = KT / 8;   // 8-key row groups of S^T
  static constexpr int KH = KT / 16;  // 16-key halves (K of a P V DPAS)

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    const int g = static_cast<int>(it.get_group(0));
    // head-major: the work-groups in flight share one head's keys and values in L2
    const int head = g / p.n_wgs;
    const AttnWg wg = p.wgs[g % p.n_wgs];
    const int q0 = wg.q0 + t * kQB;
    if (q0 >= wg.len) return;
    const int ld = p.ld;
    const uint16_t* qbase = p.qh + static_cast<size_t>(head) * ld * kHeadDim;
    const uint16_t* kbase = p.kh + static_cast<size_t>(head) * ld * kHeadDim;
    const uint16_t* vbase = p.vt + static_cast<size_t>(head) * kHeadDim * ld;
    constexpr uint32_t RW = kHeadDim * 2 - 1;  // row surfaces: 144 bytes
    const uint32_t RH = static_cast<uint32_t>(ld) - 1;
    const uint32_t VW = static_cast<uint32_t>(ld) * 2 - 1;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    // Q^T as VNNI B operands, one per 16-dim step
    esimd::simd<uint32_t, 128> QB[kDSteps];
#pragma unroll
    for (int d = 0; d < kDSteps; ++d)
      QB[d] = esimd::load_2d<uint32_t, 8, kQB, 1, true, false>(reinterpret_cast<const uint32_t*>(qbase), RW, RH, RW,
                                                               d * 8, wg.start + q0);

    esimd::simd<float, 128> O[kDGroups];
#pragma unroll
    for (int i = 0; i < kDGroups; ++i) O[i] = 0.f;
    esimd::simd<float, 16> m = kNegInf, l = 0.f;
    const float c = p.c;

    for (int kt = 0; kt < wg.len; kt += KT) {
      const int key0 = wg.start + kt;
      if constexpr (PF > 0) {  // L1 prefetch of the tile PF tiles ahead (past the surface: dropped)
        const int kp = key0 + PF * KT;
        constexpr esimd::properties pf{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                       esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll
        for (int x = 0; x < kHeadDim; x += 32)
          esimd::prefetch_2d<uint16_t, 32, KT, 1>(kbase, RW, RH, RW, x, kp, pf);
        esimd::prefetch_2d<uint16_t, KT, 32, 1>(vbase, VW, kHeadDim - 1, VW, kp, 0, pf);
        esimd::prefetch_2d<uint16_t, KT, 32, 1>(vbase, VW, kHeadDim - 1, VW, kp, 32, pf);
        esimd::prefetch_2d<uint16_t, KT, 8, 1>(vbase, VW, kHeadDim - 1, VW, kp, 64, pf);
      }
      // S^T: rows = keys (SG groups of 8), columns = queries
      esimd::simd<float, 128> S[SG];
#pragma unroll
      for (int i = 0; i < SG; ++i) S[i] = 0.f;
#pragma unroll
      for (int d = 0; d < kDSteps; ++d) {
        esimd::simd<uint16_t, KT * 16> A = esimd::load_2d<uint16_t, 16, KT, 1, false, false>(kbase, RW, RH, RW, d * 16, key0);
        const auto Bq = QB[d].template bit_cast_view<bf16>().read();
#pragma unroll
        for (int i = 0; i < SG; ++i)
          S[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(S[i], Bq, A.template select<128, 1>(i * 128).template bit_cast_view<bf16>().read());
      }
      const int nvalid = wg.len - kt;
      if (nvalid < KT) {
#pragma unroll
        for (int r = 0; r < KT; ++r)
          if (r >= nvalid) S[r / 8].template select<16, 1>((r % 8) * 16) = kNegInf;
      }
      esimd::simd<float, 128> mx = S[0];
#pragma unroll
      for (int i = 1; i < SG; ++i) mx = esimd::max<float, 128>(mx, S[i]);
      esimd::simd<float, 16> mt = esimd::max<float, 16>(mx.template select<16, 1>(0).read(), mx.template select<16, 1>(16).read());
#pragma unroll
      for (int r = 2; r < 8; ++r) mt = esimd::max<float, 16>(mt, mx.template select<16, 1>(r * 16).read());
      const esimd::simd<float, 16> mnew = esimd::max<float, 16>(m, mt);
      const esimd::simd<float, 16> alpha = esimd::exp2((m - mnew) * c);  // 0 on the first tile
      m = mnew;
      const esimd::simd<float, 128> mc8 = (mnew * c).template replicate<8>();
      esimd::simd<float, 128> sum = 0.f;
#pragma unroll
      for (int i = 0; i < SG; ++i) {
        S[i] = esimd::exp2(S[i] * c - mc8);
        sum += S[i];
      }
      esimd::simd<float, 16> ts = sum.template select<16, 1>(0) + sum.template select<16, 1>(16);
#pragma unroll
      for (int r = 2; r < 8; ++r) ts += sum.template select<16, 1>(r * 16);
      l = l * alpha + ts;
      if ((alpha != 1.f).any()) {
        const esimd::simd<float, 128> a8 = alpha.template replicate<8>();
#pragma unroll
        for (int i = 0; i < kDGroups; ++i) O[i] *= a8;
      }
      // P^T as VNNI B operands, one per 16 keys: (key pair j, query n) = bf16(p[2j][n]), bf16(p[2j + 1][n])
      // (hardware f32 -> bf16 conversion, round to nearest even)
      esimd::simd<bf16, 256> Pb[KH];
#pragma unroll
      for (int h = 0; h < KH; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r0 = h * 16 + 2 * j;
          Pb[h].template select<16, 2>(j * 32) = S[r0 / 8].template select<16, 1>((r0 % 8) * 16).read();
          Pb[h].template select<16, 2>(j * 32 + 1) = S[r0 / 8].template select<16, 1>((r0 % 8 + 1) * 16).read();
        }
      // O^T += V^T P^T: V^T rows = dims (0-31, 32-63, 64-71) x KT keys as KH blocks of 16
      esimd::simd<uint16_t, 512 * KH> V0 = esimd::load_2d<uint16_t, 16, 32, KH, false, false>(vbase, VW, kHeadDim - 1, VW, key0, 0);
      esimd::simd<uint16_t, 512 * KH> V1 = esimd::load_2d<uint16_t, 16, 32, KH, false, false>(vbase, VW, kHeadDim - 1, VW, key0, 32);
      esimd::simd<uint16_t, 128 * KH> V2 = esimd::load_2d<uint16_t, 16, 8, KH, false, false>(vbase, VW, kHeadDim - 1, VW, key0, 64);
#pragma unroll
      for (int h = 0; h < KH; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          O[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(
              O[i], Pb[h], V0.template select<128, 1>(h * 512 + i * 128).template bit_cast_view<bf16>().read());
          O[4 + i] = xmx::dpas<8, 8, float, float, bf16, bf16>(
              O[4 + i], Pb[h], V1.template select<128, 1>(h * 512 + i * 128).template bit_cast_view<bf16>().read());
        }
        O[8] = xmx::dpas<8, 8, float, float, bf16, bf16>(O[8], Pb[h],
                                                         V2.template select<128, 1>(h * 128).template bit_cast_view<bf16>().read());
      }
    }

    // out = bf16(O / l), 72 contiguous dims per query
    const esimd::simd<float, 128> il8 = (1.0f / l).template replicate<8>();
#pragma unroll
    for (int i = 0; i < kDGroups; ++i) O[i] *= il8;
    const int nq = wg.len - q0 < kQB ? wg.len - q0 : kQB;
    uint16_t* orow = p.out + static_cast<size_t>(wg.start + q0) * kHidden + head * kHeadDim;
#pragma unroll
    for (int n = 0; n < kQB; ++n) {
      if (n >= nq) break;
      esimd::simd<float, kHeadDim> row;
#pragma unroll
      for (int i = 0; i < kDGroups; ++i) row.template select<8, 1>(i * 8) = O[i].template select<8, 16>(n);
      esimd::simd<uint16_t, kHeadDim> b = rne_lo<kHeadDim>(row);
      esimd::block_store<uint16_t, 64>(orow + static_cast<size_t>(n) * kHidden, b.template select<64, 1>(0).read());
      esimd::block_store<uint16_t, 8>(orow + static_cast<size_t>(n) * kHidden + 64, b.template select<8, 1>(64).read());
    }
  }
};

}  // namespace

sycl::event attention(sycl::queue& q, const AttnWg* wgs, int n_wgs, const uint16_t* qh, const uint16_t* kh,
                      const uint16_t* vt, int ld, uint16_t* out) {
  AttnParams p{};
  p.wgs = wgs, p.qh = qh, p.kh = kh, p.vt = vt, p.out = out, p.ld = ld, p.n_wgs = n_wgs;
  p.c = 0.11785113019775793f * 1.4426950408889634f;  // 72^-0.5 * log2(e)
  const size_t groups = static_cast<size_t>(n_wgs) * kHeads;
  const sycl::nd_range<1> r(groups * kThreads, kThreads);
  // 32-key tiles with an L1 prefetch one tile ahead: 109 TFLOPS at 16K keys (16-key tiles without the
  // prefetch: 66; 32 without: 96; prefetch distances 1-4 within 1%)
  return q.parallel_for(r, AttnKernel<32, 1>{p});
}

int make_attn_wgs(const Segment* segs, int nseg, AttnWg* out, int cap) {
  int n = 0;
  for (int s = 0; s < nseg; ++s) {
    const int len = segs[s].h * segs[s].w;
    for (int q0 = 0; q0 < len; q0 += kAttnQueriesPerWg) {
      if (n >= cap) return -1;
      out[n++] = AttnWg{segs[s].start, len, q0, 0};
    }
  }
  return n;
}

}  // namespace crocinfer::vision

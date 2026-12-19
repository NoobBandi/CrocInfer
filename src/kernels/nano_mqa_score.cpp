// SPDX-License-Identifier: Apache-2.0
// DSA indexer scores of the Nano sparse MQA (see include/crocinfer/nano_mqa.h, nano_mqa_impl.h), ESIMD.
//
// One thread per (row group, key slice): a row group is NB N-blocks of 4 rows x 4 heads = 16 DPAS
// columns each. The thread walks tiles of 16 keys (grid stride over the visible keys):
//   keys: 8 block loads of 256 B (16 rows of 128 e4m3) + 16 scales;
//   per k-step of 16 dims and key group of 8: A = the 8 key slices as fp16 (exact: e4m3 bits shifted
//     into fp16, value * 2^-8, the 256 is folded into the head weights), B = the queries (q_op, L1);
//     C[key][column] += A B on DPAS (fp32 accumulation);
//   score[row][key] = sk[key] * sum_h w_eff[row][h] * relu(C[key][row * 4 + h]).
// Reads 132 B per position for any T <= 8: decode cost is set by the key bytes, not by T.
#include <sycl/ext/intel/esimd.hpp>

#include "nano_mqa_impl.h"
#include "crocinfer/nano_mqa.h"

namespace crocinfer::nano {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr int kKeys = 16;  // keys per tile
constexpr int kWgThreads = 64;  // one work-group per Xe core: few flushes of the digit histogram

struct NanoScoreParams {
  const uint8_t* ik;
  const float* iks;
  const uint32_t* q_op;
  const float* w_eff;
  const int32_t* params;
  float* scores;
  uint32_t* hist;
  int first_host, ld, rows, row0, S, cap;
};

constexpr int kDigitBins = 2048;  // first radix digit: the top 11 bits of the score key

// HR: rows of the SLM histogram (1, 2, 4 or 8 = the work-group's rows; fewer only when rows < 4 NB)
template <int NB, int HR>
struct NanoScoreKernel {
  NanoScoreParams p;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int RG = NB * 4;  // rows per group
    const int gid = static_cast<int>(it.get_global_id(0));
    const int rg = gid / p.S, sl = gid % p.S;
    int first = p.first_host;
    if (p.params != nullptr) {
      esimd::simd<int32_t, 4> pv = esimd::block_load<int32_t, 4>(p.params);
      first = pv[0];
    }
    const int r_lo = rg * RG;
    if (r_lo >= p.rows) return;  // whole work-groups: S is a multiple of the work-group size
    const int r_last = (p.rows < r_lo + RG ? p.rows : r_lo + RG) - 1;
    const int nk = first + r_last + 1;  // keys 0 .. nk - 1
    if (nk <= kNanoTopK) return;
    // SLM digit histogram of the work-group's rows, [RG][2048] uint32
    constexpr uint32_t kSlmWords = HR * kDigitBins;
    constexpr uint32_t kPerThread = kSlmWords / kWgThreads;
    esimd::slm_init<kSlmWords * 4>();
    const int lt = static_cast<int>(it.get_local_id(0));
    const bool count = p.hist != nullptr;
    if (count) {
      constexpr uint32_t kZ = kPerThread < 64 ? kPerThread : 64;
#pragma unroll
      for (uint32_t j = 0; j < kPerThread; j += kZ)
        esimd::slm_block_store<uint32_t, kZ>((lt * kPerThread + j) * 4, esimd::simd<uint32_t, kZ>(0u));
      esimd::barrier();
    }
    const esimd::simd<int32_t, kKeys> lane(0, 1);
    const int nb0 = (p.row0 + r_lo) / 4;  // global N-block of the group's first rows
    esimd::simd<float, 128> wrep[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      esimd::simd<float, 16> w16 = esimd::block_load<float, 16>(p.w_eff + (nb0 + nb) * 16);
#pragma unroll
      for (int r = 0; r < 8; ++r) wrep[nb].template select<16, 1>(r * 16) = w16;
    }
    const uint32_t* ikw = reinterpret_cast<const uint32_t*>(p.ik);
    const int tiles = (nk + kKeys - 1) / kKeys;
    for (int tile = sl; tile < tiles; tile += p.S) {
      const int key0 = tile * kKeys;
      // two 2D block loads of 16 rows x 64 B: Wh[h] holds dwords 16 h .. 16 h + 15 of every key row
      esimd::simd<uint32_t, kKeys * 16> Wh[2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
        Wh[h] = esimd::load_2d<uint32_t, 16, kKeys, 1, false, false>(ikw, kNanoIdxDim - 1, p.cap - 1, kNanoIdxDim - 1,
                                                                    16 * h, key0);
      esimd::simd<float, kKeys> skv = esimd::block_load<float, kKeys>(p.iks + key0);
      esimd::simd<float, 128> C[2][NB];
#pragma unroll
      for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) C[g][nb] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        esimd::simd<uint32_t, 64> A[2];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          esimd::simd<uint32_t, 32> raw;  // [key r][dword i] of the k-step
#pragma unroll
          for (int r = 0; r < 8; ++r)
            raw.template select<4, 1>(r * 4) = Wh[ks / 4].template select<4, 1>((8 * g + r) * 16 + 4 * (ks % 4));
          A[g].template select<32, 2>(0) = ((raw << 8) & 0x80008000u) | ((raw << 7) & 0x3F803F80u);  // bytes 0, 2
          A[g].template select<32, 2>(1) = (raw & 0x80008000u) | ((raw >> 1) & 0x3F803F80u);         // bytes 1, 3
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const uint32_t* qb = p.q_op + ((nb0 + nb) * 8 + ks) * 128;
          esimd::simd<uint32_t, 128> B;
          B.template select<64, 1>(0) = esimd::block_load<uint32_t, 64>(qb);
          B.template select<64, 1>(64) = esimd::block_load<uint32_t, 64>(qb + 64);
#pragma unroll
          for (int g = 0; g < 2; ++g)
            C[g][nb] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(
                C[g][nb], B.template bit_cast_view<sycl::half>().read(), A[g].template bit_cast_view<sycl::half>().read());
        }
      }
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        esimd::simd<float, kKeys> out[4];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          esimd::simd<float, 128> c = esimd::max<float, 128>(C[g][nb], esimd::simd<float, 128>(0.f)) * wrep[nb];
          esimd::simd<float, 32> s = c.template select<32, 4>(0) + c.template select<32, 4>(1);
          s += c.template select<32, 4>(2);
          s += c.template select<32, 4>(3);  // [key r][row tl]
#pragma unroll
          for (int tl = 0; tl < 4; ++tl)
            out[tl].template select<8, 1>(8 * g) =
                s.template select<8, 4>(tl) * skv.template select<8, 1>(8 * g);
        }
#pragma unroll
        for (int tl = 0; tl < 4; ++tl) {
          const int r = r_lo + nb * 4 + tl;
          if (r >= p.rows) continue;
          esimd::block_store<float, kKeys>(p.scores + static_cast<size_t>(r) * p.ld + key0, out[tl]);
          const int nv = first + r + 1;
          if (!count || nv <= kNanoTopK || nb * 4 + tl >= HR) continue;
          esimd::simd<uint32_t, kKeys> u = out[tl].template bit_cast_view<uint32_t>();
          esimd::simd<uint32_t, kKeys> zero(0u);
          u.merge(zero, u == 0x80000000u);  // -0 counts as +0
          esimd::simd<uint32_t, kKeys> key = u | 0x80000000u;
          key.merge(~u, (u & 0x80000000u) != 0);
          const esimd::simd<uint32_t, kKeys> off = ((nb * 4 + tl) * kDigitBins + (key >> 21)) * 4;
          esimd::slm_atomic_update<esimd::atomic_op::inc, uint32_t, kKeys>(off, (lane + key0) < nv);
        }
      }
    }
    if (!count) return;
    esimd::barrier();
    // flush: thread lt owns words [lt * kPerThread, + kPerThread) of the SLM histogram
#pragma unroll
    for (uint32_t j = 0; j < kPerThread; j += 16) {
      const uint32_t w0 = lt * kPerThread + j;
      const int r = r_lo + static_cast<int>(w0 / kDigitBins);
      if (r >= p.rows || first + r + 1 <= kNanoTopK) continue;
      const esimd::simd<uint32_t, 16> c = esimd::slm_block_load<uint32_t, 16>(w0 * 4);
      const esimd::simd<uint32_t, 16> goff = (esimd::simd<uint32_t, 16>(0, 1) + (r * kDigitBins + w0 % kDigitBins)) * 4;
      if ((c != 0).any())
        esimd::atomic_update<esimd::atomic_op::add, uint32_t, 16>(p.hist, goff, c, c != 0);
    }
  }
};

}  // namespace

sycl::event submit_scores(sycl::queue& q, const ScoreLaunch& s) {
  NanoScoreParams p{};
  p.ik = s.ik;
  p.iks = s.iks;
  p.q_op = s.q_op;
  p.w_eff = s.w_eff;
  p.params = s.params;
  p.scores = s.scores;
  p.hist = s.hist;
  p.first_host = s.first_host;
  p.ld = s.ld;
  p.rows = s.rows;
  p.row0 = s.row0;
  p.cap = s.capacity;
  const int NB = s.rows <= 4 ? 1 : 2;
  const int groups = (s.rows + NB * 4 - 1) / (NB * 4);
  // about 2048 threads in all (8 per EU), at least one work-group per row group
  int S = 2048 / groups;
  S = S < kWgThreads ? kWgThreads : S / kWgThreads * kWgThreads;
  p.S = S;
  const sycl::nd_range<1> nr(static_cast<size_t>(groups) * S, kWgThreads);
  if (NB == 2) return q.parallel_for(nr, NanoScoreKernel<2, 8>{p});
  if (s.rows == 1) return q.parallel_for(nr, NanoScoreKernel<1, 1>{p});
  if (s.rows == 2) return q.parallel_for(nr, NanoScoreKernel<1, 2>{p});
  return q.parallel_for(nr, NanoScoreKernel<1, 4>{p});
}

}  // namespace crocinfer::nano

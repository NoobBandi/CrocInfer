// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM on DPAS, see include/b70/gemm.h.
#include "b70/gemm.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <stdexcept>

namespace b70::gemm {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

struct Params {
  const uint16_t* x;  // bf16 x, or (FP8) the fp16 pre-pass copy [M][K] in decode order
  const uint8_t* w;
  const float* scale;
  void* out;
  int M, K, N, ldx, ldo, out_mode, ntiles_m, tpg;
};

template <int N>
inline esimd::simd<float, N> bf16_round(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
  u = ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16;
  return u.template bit_cast_view<float>();
}

// RM rows (multiple of 8, <= 32) x NC columns (multiple of 16, <= 64) per thread; K in steps of 16
// with the next step's loads issued before the current step's DPAS.
template <int RM, int NC, bool FP8>
struct GemmKernel {
  Params p;
  // 128 registers (8 threads per EU) while the tile fits, else 256 (4 threads)
  auto get(syclex::properties_tag) const {
    return syclex::properties{sycl::ext::intel::experimental::grf_size<(RM * NC > 512 ? 256u : 128u)>};
  }

  static constexpr int RB = RM / 8, NB = NC / 16;
  // weight dwords per K step: FP8 VNNI 4 rows per dword (64 per 16-column block), BF16 2 rows (128)
  static constexpr int WD = FP8 ? NB * 64 : NB * 128;

  inline esimd::simd<uint16_t, RM * 16> load_x(int m0, int k0) const SYCL_ESIMD_FUNCTION {
    return esimd::load_2d<uint16_t, 16, RM, 1, false, false>(p.x, static_cast<uint32_t>(p.K) * 2 - 1,
                                                             static_cast<uint32_t>(p.M) - 1,
                                                             static_cast<uint32_t>(p.ldx) * 2 - 1, k0, m0);
  }
  inline esimd::simd<uint32_t, WD> load_w(int n0, int k0) const SYCL_ESIMD_FUNCTION {
    esimd::simd<uint32_t, WD> r;
    if constexpr (FP8) {
      esimd::simd<uint8_t, NB * 256> v = esimd::load_2d<uint8_t, 16, 16, NB, false, true>(
          p.w, static_cast<uint32_t>(p.N) - 1, static_cast<uint32_t>(p.K) - 1, static_cast<uint32_t>(p.N) - 1, n0, k0);
      r = v.template bit_cast_view<uint32_t>();
    } else {
      constexpr int BPM = NB >= 2 ? 2 : 1, MSG = NB / BPM;
#pragma unroll
      for (int j = 0; j < MSG; ++j) {
        esimd::simd<uint16_t, 256 * BPM> v = esimd::load_2d<uint16_t, 16, 16, BPM, false, true>(
            reinterpret_cast<const uint16_t*>(p.w), static_cast<uint32_t>(p.N) * 2 - 1,
            static_cast<uint32_t>(p.K) - 1, static_cast<uint32_t>(p.N) * 2 - 1, n0 + 16 * BPM * j, k0);
        r.template select<128 * BPM, 1>(j * 128 * BPM) = v.template bit_cast_view<uint32_t>();
      }
    }
    return r;
  }

  inline void step(esimd::simd<float, 128> (&acc)[RB][NB], esimd::simd<uint16_t, RM * 16>& xc,
                   esimd::simd<uint32_t, WD>& wc) const SYCL_ESIMD_FUNCTION {
    if constexpr (FP8) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        esimd::simd<uint32_t, 64> d = wc.template select<64, 1>(b * 64);
        esimd::simd<uint32_t, 128> B;
        B.template select<64, 1>(0) = ((d << 8) & 0x80008000u) | ((d << 7) & 0x3F803F80u);
        B.template select<64, 1>(64) = (d & 0x80008000u) | ((d >> 1) & 0x3F803F80u);
        esimd::simd<sycl::half, 256> Bh = B.template bit_cast_view<sycl::half>().read();
#pragma unroll
        for (int i = 0; i < RB; ++i) {
          esimd::simd<uint16_t, 128> A = xc.template select<128, 1>(i * 128);
          acc[i][b] = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc[i][b], Bh,
                                                                             A.template bit_cast_view<sycl::half>().read());
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        esimd::simd<uint32_t, 128> B = wc.template select<128, 1>(b * 128);
        esimd::simd<bf16, 256> Bb = B.template bit_cast_view<bf16>().read();
#pragma unroll
        for (int i = 0; i < RB; ++i) {
          esimd::simd<uint16_t, 128> A = xc.template select<128, 1>(i * 128);
          acc[i][b] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[i][b], Bb, A.template bit_cast_view<bf16>().read());
        }
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    const int g = static_cast<int>(it.get_group(0));
    const int groups_m = (p.ntiles_m + p.tpg - 1) / p.tpg;
    const int tn = g / groups_m, tm = (g % groups_m) * p.tpg + t;
    if (tm >= p.ntiles_m) return;
    const int m0 = tm * RM, n0 = tn * NC;
    esimd::simd<float, 128> acc[RB][NB];
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int b = 0; b < NB; ++b) acc[i][b] = 0.f;

    // K in steps of 16, two per iteration with ping-pong buffers (K % 32 == 16 runs one extra step)
    esimd::simd<uint16_t, RM * 16> x0 = load_x(m0, 0), x1;
    esimd::simd<uint32_t, WD> w0 = load_w(n0, 0), w1;
    int k0 = 0;
    for (; k0 + 32 <= p.K; k0 += 32) {
      x1 = load_x(m0, k0 + 16);
      w1 = load_w(n0, k0 + 16);
      step(acc, x0, w0);
      if (k0 + 32 < p.K) {
        x0 = load_x(m0, k0 + 32);
        w0 = load_w(n0, k0 + 32);
      }
      step(acc, x1, w1);
    }
    if (k0 < p.K) step(acc, x0, w0);

    // epilogue: scale (FP8: 2^8 of the decode times the column scale), round, store valid rows / columns
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int n = n0 + 16 * b;
      if (n >= p.N) break;
      esimd::simd<float, 16> sc = 1.0f;
      if constexpr (FP8) sc = esimd::block_load<float, 16>(p.scale + n) * 256.0f;
#pragma unroll
      for (int i = 0; i < RB; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int m = m0 + 8 * i + r;
          if (m >= p.M) break;
          esimd::simd<float, 16> y = acc[i][b].template select<16, 1>(r * 16) * sc;
          if (p.out_mode == kBf16) {
            esimd::simd<uint32_t, 16> u = y.template bit_cast_view<uint32_t>();
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
            esimd::simd<uint16_t, 16> o = u;
            esimd::block_store<uint16_t, 16>(static_cast<uint16_t*>(p.out) + static_cast<size_t>(m) * p.ldo + n, o);
          } else {
            if (p.out_mode == kF32Round) y = bf16_round<16>(y);
            esimd::block_store<float, 16>(static_cast<float*>(p.out) + static_cast<size_t>(m) * p.ldo + n, y);
          }
        }
    }
  }
};

template <int RM, int NC, bool FP8>
sycl::event launch(sycl::queue& q, const Params& p0, int tpg) {
  Params p = p0;
  p.ntiles_m = (p.M + RM - 1) / RM;
  p.tpg = tpg;
  const int groups_m = (p.ntiles_m + tpg - 1) / tpg;
  const int tiles_n = (p.N + NC - 1) / NC;
  const size_t groups = static_cast<size_t>(groups_m) * tiles_n;
  return q.parallel_for(sycl::nd_range<1>(groups * tpg, tpg), GemmKernel<RM, NC, FP8>{p});
}

// x (bf16) -> fp16 in the weight decode's K order: per 16 elements, the 8 even then the 8 odd.
sycl::event to_half(sycl::queue& q, const uint16_t* x, int ldx, int M, int K, uint16_t* out) {
  return q.parallel_for(sycl::range<2>(M, K / 16), [=](sycl::id<2> i) {
    const int m = i[0], k0 = i[1] * 16;
    const uint16_t* src = x + static_cast<size_t>(m) * ldx + k0;
    uint16_t* dst = out + static_cast<size_t>(m) * K + k0;
    const sycl::vec<uint16_t, 8> v0 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src);
    const sycl::vec<uint16_t, 8> v1 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src + 8);
    sycl::vec<uint16_t, 8> ev, od;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint16_t a = j < 4 ? v0[2 * j] : v1[2 * j - 8], b = j < 4 ? v0[2 * j + 1] : v1[2 * j - 7];
      ev[j] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sycl::bit_cast<float>(static_cast<uint32_t>(a) << 16)));
      od[j] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16)));
    }
    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(dst) = ev;
    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(dst + 8) = od;
  });
}

}  // namespace

size_t workspace_bytes(int M, int K) { return (static_cast<size_t>(M) * K * 2 + 63) / 64 * 64; }

std::string check(const Desc& d) {
  const auto al = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  const bool fp8 = d.scale != nullptr;
  if (d.M < 1 || d.K < 32 || d.N < 16) return "empty shape";
  if (d.N % 16 || d.K % 16) return "N % 16 and K % 16 must be 0";
  const long pitch = fp8 ? d.N : 2L * d.N;
  if (pitch < 64 || pitch % 16) return "weight row pitch must be >= 64 bytes and a multiple of 16";
  if (d.ldx % 8 || d.ldx < d.K) return "ldx must be >= K and a multiple of 8";
  const int es = d.out_mode == kBf16 ? 2 : 4;
  if (d.ldo < d.N || (static_cast<long>(d.ldo) * es) % 16) return "ldo must be >= N with 16-byte rows";
  if (!al(d.w, 64)) return "w must be 64-byte aligned";
  if (!al(d.out, 16)) return "out must be 16-byte aligned";
  // the bf16 path reads x with 2D block loads (64-byte base); the FP8 pre-pass reads 16 bytes at a time
  if (!al(d.x, fp8 ? 16 : 64)) return fp8 ? "x must be 16-byte aligned" : "x must be 64-byte aligned";
  if (fp8 && (!d.ws || !al(d.ws, 64))) return "FP8 needs a 64-byte aligned workspace";
  return "";
}

sycl::event run(sycl::queue& q, const Desc& d) {
  const std::string e = check(d);
  if (!e.empty()) throw std::runtime_error("gemm: " + e);
  Params p{};
  p.x = d.x, p.w = static_cast<const uint8_t*>(d.w), p.scale = d.scale, p.out = d.out;
  p.M = d.M, p.K = d.K, p.N = d.N, p.ldx = d.ldx, p.ldo = d.ldo, p.out_mode = d.out_mode;
  const bool fp8 = d.scale != nullptr;
  if (fp8) {
    to_half(q, d.x, d.ldx, d.M, d.K, static_cast<uint16_t*>(d.ws));
    p.x = static_cast<const uint16_t*>(d.ws);
    p.ldx = d.K;
  }
  // 16 x 32 tiles at 128 registers, 4 threads per group: best of the 8..32 x 32..64 tiles measured on
  // every projection shape at M 2048 (~64 TFLOPS on the wide FP8 ones, pre-pass included)
  return fp8 ? launch<16, 32, true>(q, p, 4) : launch<16, 32, false>(q, p, 4);
}

}  // namespace b70::gemm

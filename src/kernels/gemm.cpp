// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM on DPAS, see include/crocinfer/gemm.h.
#include "crocinfer/gemm.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <stdexcept>

namespace crocinfer::gemm {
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
  float* part;  // split-K: [ksplit][M][N] fp32 partial sums (unscaled)
  const uint16_t* bias;
  const uint16_t* res;
  int M, K, N, ldx, ldo, out_mode, ntiles_m, tpg, ksplit, kchunk, act, ldr, band;
};

// Epilogue activations on fp32 values of bf16-rounded projections (results rounded by the caller).
//   gelu_tanh(y) = 0.5 y (1 + tanh(u)) = y / (1 + exp(-2u)), u = sqrt(2/pi) (y + 0.044715 y^3)
//   gelu_erf(y) = 0.5 y (1 + erf(y / sqrt 2)), with 1 + erf(z) = erfc(-z) from the Chebyshev fit of
//   Numerical Recipes (erfcc, relative error < 1.2e-7 everywhere: no cancellation for negative y).
constexpr float kGeluC = 0.7978845608028654f, kGeluK = 0.044715f, kRsqrt2 = 0.7071067811865476f;

template <int N>
inline esimd::simd<float, N> act_esimd(esimd::simd<float, N> y, int act) SYCL_ESIMD_FUNCTION {
  if (act == kGeluTanh) {
    esimd::simd<float, N> u = kGeluC * (y + kGeluK * y * y * y);
    return y * esimd::inv(1.0f + esimd::exp(-2.0f * u));
  }
  esimd::simd<float, N> z = esimd::abs(y) * kRsqrt2;
  esimd::simd<float, N> t = esimd::inv(1.0f + 0.5f * z);
  esimd::simd<float, N> r =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
  esimd::simd<float, N> c = t * esimd::exp(r - z * z);  // erfc(|z|)
  esimd::simd<float, N> one_plus = esimd::merge(2.0f - c, c, y >= 0.0f);
  return 0.5f * y * one_plus;
}

inline float act_scalar(float y, int act) {
  if (act == kGeluTanh) {
    const float u = kGeluC * (y + kGeluK * y * y * y);
    return y / (1.0f + sycl::exp(-2.0f * u));
  }
  const float z = sycl::fabs(y) * kRsqrt2;
  const float t = 1.0f / (1.0f + 0.5f * z);
  const float r =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
  const float c = t * sycl::exp(r - z * z);
  return 0.5f * y * (y >= 0.0f ? 2.0f - c : c);
}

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
    const int tiles_n = (p.N + NC - 1) / NC;
    const int gps = groups_m * tiles_n;  // groups per K slice
    const int kz = g / gps, gk = g % gps;
    int tn, gm;
    if (p.band > 0) {  // bands of p.band row groups, all column tiles of a band in turn
      const int bi = gk / (p.band * tiles_n), r = gk % (p.band * tiles_n);
      const int rows = groups_m - bi * p.band < p.band ? groups_m - bi * p.band : p.band;
      tn = r / rows, gm = bi * p.band + r % rows;
    } else {
      tn = gk / groups_m, gm = gk % groups_m;
    }
    const int tm = gm * p.tpg + t;
    if (tm >= p.ntiles_m) return;
    const int m0 = tm * RM, n0 = tn * NC;
    const int kb = kz * p.kchunk, ke = kb + p.kchunk < p.K ? kb + p.kchunk : p.K;
    esimd::simd<float, 128> acc[RB][NB];
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int b = 0; b < NB; ++b) acc[i][b] = 0.f;

    // K in steps of 16, two per iteration with ping-pong buffers (K % 32 == 16 runs one extra step)
    esimd::simd<uint16_t, RM * 16> x0 = load_x(m0, kb), x1;
    esimd::simd<uint32_t, WD> w0 = load_w(n0, kb), w1;
    int k0 = kb;
    for (; k0 + 32 <= ke; k0 += 32) {
      x1 = load_x(m0, k0 + 16);
      w1 = load_w(n0, k0 + 16);
      step(acc, x0, w0);
      if (k0 + 32 < ke) {
        x0 = load_x(m0, k0 + 32);
        w0 = load_w(n0, k0 + 32);
      }
      step(acc, x1, w1);
    }
    if (k0 < ke) step(acc, x0, w0);

    if (p.ksplit > 1) {  // raw partial sums; reduce_split scales, rounds and stores
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int n = n0 + 16 * b;
        if (n >= p.N) break;
#pragma unroll
        for (int i = 0; i < RB; ++i)
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int m = m0 + 8 * i + r;
            if (m >= p.M) break;
            esimd::block_store<float, 16>(p.part + (static_cast<size_t>(kz) * p.M + m) * p.N + n,
                                          acc[i][b].template select<16, 1>(r * 16).read());
          }
      }
      return;
    }

    // epilogue: scale (FP8: 2^8 of the decode times the column scale), round, store valid rows / columns
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int n = n0 + 16 * b;
      if (n >= p.N) break;
      esimd::simd<float, 16> sc = 1.0f;
      if constexpr (FP8) sc = esimd::block_load<float, 16>(p.scale + n) * 256.0f;
      esimd::simd<float, 16> bias = 0.0f;
      if (p.bias) {
        esimd::simd<uint32_t, 16> bu = esimd::block_load<uint16_t, 16>(p.bias + n);
        bu <<= 16;
        bias = bu.template bit_cast_view<float>();
      }
#pragma unroll
      for (int i = 0; i < RB; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int m = m0 + 8 * i + r;
          if (m >= p.M) break;
          esimd::simd<float, 16> y = acc[i][b].template select<16, 1>(r * 16) * sc;
          if (p.out_mode == kBf16) {
            if (p.bias || p.act || p.res) {
              y = bf16_round<16>(y + bias);
              if (p.act) y = bf16_round<16>(act_esimd<16>(y, p.act));
              if (p.res) {
                esimd::simd<uint32_t, 16> ru =
                    esimd::block_load<uint16_t, 16>(p.res + static_cast<size_t>(m) * p.ldr + n);
                ru <<= 16;
                y += ru.template bit_cast_view<float>();
              }
            }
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
  const size_t groups = static_cast<size_t>(groups_m) * tiles_n * p.ksplit;
  return q.parallel_for(sycl::nd_range<1>(groups * tpg, tpg), GemmKernel<RM, NC, FP8>{p});
}

// Split-K: out = (sum of the K slices' partials, in slice order) x (FP8: 2^8 x column scale), then the
// same rounding and stores as the GEMM's own epilogue.
sycl::event reduce_split(sycl::queue& q, const Params& p) {
  const float* part = p.part;
  const float* scale = p.scale;
  void* out = p.out;
  const uint16_t* bias = p.bias;
  const uint16_t* res = p.res;
  const int M = p.M, N = p.N, ldo = p.ldo, mode = p.out_mode, ks = p.ksplit, act = p.act, ldr = p.ldr;
  const size_t mn = static_cast<size_t>(M) * N;
  return q.parallel_for(sycl::range<1>(mn / 4), [=](sycl::id<1> i) {
    const size_t e = i[0] * 4;
    const int m = static_cast<int>(e / N), n = static_cast<int>(e % N);
    sycl::float4 s = *reinterpret_cast<const sycl::float4*>(part + e);
    for (int z = 1; z < ks; ++z) s += *reinterpret_cast<const sycl::float4*>(part + z * mn + e);
    if (scale)
      for (int j = 0; j < 4; ++j) s[j] *= scale[n + j] * 256.0f;
    const size_t o = static_cast<size_t>(m) * ldo + n;
    if (mode == kBf16) {
      if (bias || act || res)
        for (int j = 0; j < 4; ++j) {
          const auto rnd = [](float v) {
            const uint32_t u = sycl::bit_cast<uint32_t>(v);
            return sycl::bit_cast<float>(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
          };
          float y = s[j];
          if (bias) y += sycl::bit_cast<float>(static_cast<uint32_t>(bias[n + j]) << 16);
          y = rnd(y);
          if (act) y = rnd(act_scalar(y, act));
          if (res) y += sycl::bit_cast<float>(static_cast<uint32_t>(res[static_cast<size_t>(m) * ldr + n + j]) << 16);
          s[j] = y;
        }
      sycl::vec<uint16_t, 4> b;
      for (int j = 0; j < 4; ++j) {
        const uint32_t u = sycl::bit_cast<uint32_t>(s[j]);
        b[j] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
      }
      *reinterpret_cast<sycl::vec<uint16_t, 4>*>(static_cast<uint16_t*>(out) + o) = b;
    } else {
      if (mode == kF32Round)
        for (int j = 0; j < 4; ++j) {
          const uint32_t u = sycl::bit_cast<uint32_t>(s[j]);
          s[j] = sycl::bit_cast<float>(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
        }
      *reinterpret_cast<sycl::float4*>(static_cast<float*>(out) + o) = s;
    }
  });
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

namespace {
size_t half_bytes(int M, int K) { return (static_cast<size_t>(M) * K * 2 + 63) / 64 * 64; }
}  // namespace

// the FP8 pre-pass copy of x, then as much again for split-K partial sums
size_t workspace_bytes(int M, int K) { return 2 * half_bytes(M, K); }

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
  if ((d.bias || d.act || d.residual) && d.out_mode != kBf16) return "bias / act / residual need bf16 output";
  if (d.act < kActNone || d.act > kGeluErf) return "unknown activation";
  if (d.bias && !al(d.bias, 16)) return "bias must be 16-byte aligned";
  if (d.residual && (!al(d.residual, 16) || d.ldr < d.N || d.ldr % 8)) return "residual rows must be 16-byte aligned, ldr >= N";
  return "";
}

sycl::event run(sycl::queue& q, const Desc& d) {
  const std::string e = check(d);
  if (!e.empty()) throw std::runtime_error("gemm: " + e);
  Params p{};
  p.x = d.x, p.w = static_cast<const uint8_t*>(d.w), p.scale = d.scale, p.out = d.out;
  p.M = d.M, p.K = d.K, p.N = d.N, p.ldx = d.ldx, p.ldo = d.ldo, p.out_mode = d.out_mode;
  p.bias = d.bias, p.res = d.residual, p.act = d.act, p.ldr = d.ldr, p.band = d.m_band;
  const bool fp8 = d.scale != nullptr;
  if (fp8) {
    to_half(q, d.x, d.ldx, d.M, d.K, static_cast<uint16_t*>(d.ws));
    p.x = static_cast<const uint16_t*>(d.ws);
    p.ldx = d.K;
  }
  // Split-K while the tiles alone would leave threads idle (2048 hardware threads at 128 registers):
  // the slices keep at least 512 of K, and their partials fit in the workspace's second half.
  const int tiles = (d.M + 15) / 16 * ((d.N + 31) / 32);
  const size_t ws_bytes = d.ws_bytes ? d.ws_bytes : workspace_bytes(d.M, d.K);
  int ks = 1;
  while (d.ws && ks < 8 && tiles * ks * 2 <= 2048 && d.K % (ks * 2 * 32) == 0 && d.K / (ks * 2) >= 512 &&
         half_bytes(d.M, d.K) + static_cast<size_t>(ks) * 2 * d.M * d.N * 4 <= ws_bytes)
    ks *= 2;
  p.ksplit = ks, p.kchunk = d.K / ks;
  p.part = ks > 1 ? reinterpret_cast<float*>(static_cast<char*>(d.ws) + half_bytes(d.M, d.K)) : nullptr;
  // 16 x 32 tiles at 128 registers, 4 threads per group: best of the 8..32 x 32..64 tiles measured on
  // every projection shape at M 2048 (~64 TFLOPS on the wide FP8 ones, pre-pass included)
  sycl::event ev = fp8 ? launch<16, 32, true>(q, p, 4) : launch<16, 32, false>(q, p, 4);
  return ks > 1 ? reduce_split(q, p) : ev;
}

}  // namespace crocinfer::gemm

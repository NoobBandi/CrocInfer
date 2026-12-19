// SPDX-License-Identifier: Apache-2.0
// MXFP8-weight decode GEMV, see include/b70/gemv_mx8.h.
#include "b70/gemv_mx8.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "kcommon.h"

#include <stdexcept>

namespace b70 {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 128;

struct GemvMx8Params {
  const B70_GLOBAL uint16_t* x;
  const B70_GLOBAL uint8_t* w;
  const B70_GLOBAL uint8_t* s;
  B70_GLOBAL float* yf;
  B70_GLOBAL uint16_t* yb;
  const B70_GLOBAL float* add;
  int ldx, ldy, K, N, round;
  float clamp;
};

// e4m3 byte pair -> two fp16 bit patterns holding value * 2^-8 (exact, denormals included).
inline uint32_t e4m3x2_to_half2_bits(uint32_t w) {
  return ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
}
inline void decode16(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = v[i];
    const auto lo = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w));
    const auto hi = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w >> 16));
    f[4 * i + 0] = static_cast<float>(lo[0]);
    f[4 * i + 1] = static_cast<float>(lo[1]);
    f[4 * i + 2] = static_cast<float>(hi[0]);
    f[4 * i + 3] = static_cast<float>(hi[1]);
  }
}
// E8M0 times 2^8 (the e4m3 trick's factor)
inline float e8m0_x256(uint32_t s) { return s == 0 ? 0.f : sycl::bit_cast<float>(s << 23) * 256.0f; }

template <int M, int RS, int KSW>
struct GemvMx8Kernel {
  GemvMx8Params p;
  sycl::local_accessor<float, 1> red;  // [8 sub-groups][RS * M][16 lanes]

  static constexpr int RG = 8 / KSW;
  static constexpr int ROWS = RG * RS;
  static constexpr int U = (M * RS > 8) ? 2 : 4;  // chunks per lane in flight per row

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  template <int UU>
  void step(const B70_GLOBAL uint8_t* const* wrow, const B70_GLOBAL uint8_t* const* srow, const B70_GLOBAL uint16_t* xrow,
            int i, float (&acc)[RS][M]) const {
    sycl::uint4 wv[RS][UU];
    uint32_t sv[RS][UU];
    sycl::uint4 xv[M][UU][2];
#pragma unroll
    for (int u = 0; u < UU; ++u)
#pragma unroll
      for (int r = 0; r < RS; ++r) {
        wv[r][u] = ld16(wrow[r] + (i + u) * 256);
        sv[r][u] = srow[r][(i + u) * 8];
      }
#pragma unroll
    for (int u = 0; u < UU; ++u)
#pragma unroll
      for (int m = 0; m < M; ++m) {
        xv[m][u][0] = ld16(xrow + static_cast<size_t>(m) * p.ldx + (i + u) * 256);
        xv[m][u][1] = ld16(xrow + static_cast<size_t>(m) * p.ldx + (i + u) * 256 + 8);
      }
#pragma unroll
    for (int u = 0; u < UU; ++u) {
      float xf[M][16];
#pragma unroll
      for (int m = 0; m < M; ++m) unpack8(xv[m][u][0], xf[m]), unpack8(xv[m][u][1], xf[m] + 8);
#pragma unroll
      for (int r = 0; r < RS; ++r) {
        float wf[16];
        decode16(wv[r][u], wf);
        const float sc = e8m0_x256(sv[r][u]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          float d = 0.f;
#pragma unroll
          for (int e = 0; e < 16; ++e) d += wf[e] * xf[m][e];
          acc[r][m] += d * sc;
        }
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int ln = l % 16, sg = l / 16;
    const int rg = sg / KSW, ks = sg % KSW;
    const int row0 = static_cast<int>(it.get_group(0)) * ROWS + rg * RS;
    const int kslice = p.K / KSW;
    const int cpl = kslice / 256;  // 16-byte chunks per lane per row
    const B70_GLOBAL uint8_t* wrow[RS];
    const B70_GLOBAL uint8_t* srow[RS];
#pragma unroll
    for (int r = 0; r < RS; ++r) {
      const size_t row = static_cast<size_t>(sycl::min(row0 + r, p.N - 1));
      wrow[r] = p.w + row * p.K + ks * kslice + ln * 16;
      srow[r] = p.s + row * (p.K / 32) + (ks * kslice + ln * 16) / 32;
    }
    const B70_GLOBAL uint16_t* xrow = p.x + ks * kslice + ln * 16;

    float acc[RS][M];
#pragma unroll
    for (int r = 0; r < RS; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
    int i = 0;
    for (; i + U <= cpl; i += U) step<U>(wrow, srow, xrow, i, acc);
    for (; i < cpl; ++i) step<1>(wrow, srow, xrow, i, acc);

    B70_LOCAL float* sm = (B70_LOCAL float*)red.template get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
    for (int r = 0; r < RS; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m) sm[(sg * (RS * M) + r * M + m) * 16 + ln] = acc[r][m];
    sycl::group_barrier(it.get_group());
    constexpr int OUT = RG * RS * M;
    for (int o = l; o < OUT; o += kWg) {
      const int g = o / (RS * M), j = o % (RS * M);
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < KSW; ++q) {
        const B70_LOCAL float* src = sm + ((g * KSW + q) * (RS * M) + j) * 16;
#pragma unroll
        for (int e = 0; e < 16; ++e) v += src[e];
      }
      const int row = static_cast<int>(it.get_group(0)) * ROWS + g * RS + j / M, m = j % M;
      if (row < p.N) {
        const size_t o2 = static_cast<size_t>(m) * p.ldy + row;
        if (p.add) v += p.add[o2];
        if (p.clamp > 0.f) {
          const float a = rbf(v);
          const float c = sycl::fmax(rbf(p.clamp * sycl::tanh(a / p.clamp)), 0.f);
          v = rbf(c * c);
        }
        if (p.yb) p.yb[o2] = float_to_bf16(v);
        else p.yf[o2] = p.round ? rbf(v) : v;
      }
    }
  }
};

template <int M, int RS, int KSW>
sycl::event launch(sycl::queue& q, const GemvMx8Params& kp) {
  constexpr int ROWS = (8 / KSW) * RS;
  const int nwg = (kp.N + ROWS - 1) / ROWS;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(8 * RS * M * 16), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * kWg, kWg), GemvMx8Kernel<M, RS, KSW>{kp, red});
  });
}

template <int M>
sycl::event dispatch(sycl::queue& q, const GemvMx8Params& kp, const GemvMx8Config& c) {
  if (c.rs == 4 && c.ksw == 1) return launch<M, 4, 1>(q, kp);
  if (c.rs == 2 && c.ksw == 1) return launch<M, 2, 1>(q, kp);
  if (c.rs == 1 && c.ksw == 1) return launch<M, 1, 1>(q, kp);
  if (c.rs == 2 && c.ksw == 2) return launch<M, 2, 2>(q, kp);
  if (c.rs == 1 && c.ksw == 2) return launch<M, 1, 2>(q, kp);
  return launch<M, 1, 4>(q, kp);
}

// mx8_to_kn_bf16: a work-group of 256 lanes transposes a 64 (n) x 64 (k) tile through SLM: lane l
// reads 16 bytes (k chunk l % 4) of row n0 + l / 4 and writes 16 output columns (n chunk l % 4) of
// row k0 + l / 4.
struct Mx8ToKnParams {
  const B70_GLOBAL uint8_t* w;
  const B70_GLOBAL uint8_t* s;
  B70_GLOBAL uint16_t* out;
  int N, K, ldo;
};
struct Mx8ToKnKernel {
  Mx8ToKnParams p;
  sycl::local_accessor<uint16_t, 1> tile;  // [64 k][64 + 8 n]
  void operator()(sycl::nd_item<2> it) const {
    const int l = static_cast<int>(it.get_local_id(1));
    const int n0 = static_cast<int>(it.get_group(1)) * 64, k0 = static_cast<int>(it.get_group(0)) * 64;
    B70_LOCAL uint16_t* t = (B70_LOCAL uint16_t*)tile.template get_multi_ptr<sycl::access::decorated::no>().get();
    constexpr int kPitch = 72;
    {
      const int n = n0 + l / 4, kc = k0 + (l % 4) * 16;
      const sycl::uint4 v = ld16(p.w + static_cast<size_t>(n) * p.K + kc);
      const float sc = e8m0_x256(p.s[static_cast<size_t>(n) * (p.K / 32) + kc / 32]);
      float f[16];
      decode16(v, f);
#pragma unroll
      for (int e = 0; e < 16; ++e) t[((l % 4) * 16 + e) * kPitch + l / 4] = float_to_bf16(f[e] * sc);
    }
    sycl::group_barrier(it.get_group());
    {
      const int kr = l / 4, nc = (l % 4) * 16;
      B70_GLOBAL uint16_t* o = p.out + static_cast<size_t>(k0 + kr) * p.ldo + n0 + nc;
      const B70_LOCAL uint16_t* src = t + kr * kPitch + nc;
      sycl::uint4 a, b;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = static_cast<uint32_t>(src[2 * i]) | (static_cast<uint32_t>(src[2 * i + 1]) << 16);
        b[i] = static_cast<uint32_t>(src[8 + 2 * i]) | (static_cast<uint32_t>(src[8 + 2 * i + 1]) << 16);
      }
      B70_GU4(o) = a;
      B70_GU4(o + 8) = b;
    }
  }
};

}  // namespace

sycl::event mx8_to_kn_bf16(sycl::queue& q, const uint8_t* w, const uint8_t* s, int N, int K, uint16_t* out, int ldo) {
  if (N % 64 || K % 64 || ldo % 8 || ldo < N) throw std::invalid_argument("mx8_to_kn_bf16: bad shape");
  Mx8ToKnParams kp{G(w), G(s), G(out), N, K, ldo};
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<uint16_t, 1> tile(sycl::range<1>(64 * 72), cg);
    cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(K / 64, static_cast<size_t>(N / 64) * 256), sycl::range<2>(1, 256)),
                    Mx8ToKnKernel{kp, tile});
  });
}

namespace {
struct KnToMx8Params {
  const uint16_t* in;
  uint8_t *w, *s;
  int ldi, K, N;
};
struct KnToMx8Kernel {  // one work-item per (row n, block of 32 inputs); a one-off at load time
  KnToMx8Params p;
  void operator()(sycl::id<2> id) const {
    const int kb = static_cast<int>(id[0]), n = static_cast<int>(id[1]);
    float v[32], amax = 0.f;
    for (int i = 0; i < 32; ++i) {
      const uint32_t b = p.in[static_cast<size_t>(kb * 32 + i) * p.ldi + n];
      v[i] = sycl::bit_cast<float>(b << 16);
      amax = sycl::fmax(amax, sycl::fabs(v[i]));
    }
    int e = -127;  // E8M0 0: an all-zero block
    if (amax > 0.f) {
      int x;
      const float m = sycl::frexp(amax / 448.0f, &x);  // amax / 448 = m 2^x, m in [0.5, 1)
      e = m == 0.5f ? x - 1 : x;                      // ceil(log2(amax / 448))
      e = sycl::clamp(e, -127, 127);
    }
    p.s[static_cast<size_t>(n) * (p.K / 32) + kb] = static_cast<uint8_t>(e + 127);
    const float inv = sycl::ldexp(1.0f, -e);
    uint8_t* o = p.w + static_cast<size_t>(n) * p.K + kb * 32;
    for (int i = 0; i < 32; ++i) {
      float y = sycl::fmin(sycl::fabs(v[i] * inv), 448.0f);
      uint32_t u = sycl::bit_cast<uint32_t>(y), code;
      if (u < 0x3C800000u) {  // below 2^-6: subnormal steps of 2^-9
        code = static_cast<uint32_t>(sycl::rint(y * 512.0f));
      } else {
        u += 0x7FFFFu + ((u >> 20) & 1u);
        code = (u >> 20) - (120u << 3);
      }
      o[i] = static_cast<uint8_t>((v[i] < 0.f && code ? 0x80u : 0u) | code);
    }
  }
};
}  // namespace

sycl::event kn_bf16_to_mx8(sycl::queue& q, const uint16_t* in, int ldi, int K, int N, uint8_t* w, uint8_t* s) {
  if (K % 32 || N < 1 || ldi < N) throw std::invalid_argument("kn_bf16_to_mx8: bad shape");
  KnToMx8Params kp{in, w, s, ldi, K, N};
  return q.parallel_for(sycl::range<2>(K / 32, N), KnToMx8Kernel{kp});
}

GemvMx8Config gemv_mx8_choose(const GemvMx8& d) {
  if (d.K % 512 == 0 && static_cast<long>(d.N) * d.K < (8l << 20)) return {2, 2};
  return {2, 1};
}

bool gemv_mx8_supported(const GemvMx8& d, const GemvMx8Config& c) {
  const bool cfg = (c.rs == 4 && c.ksw == 1) || (c.rs == 2 && c.ksw == 1) || (c.rs == 1 && c.ksw == 1) ||
                   (c.rs == 2 && c.ksw == 2) || (c.rs == 1 && c.ksw == 2) || (c.rs == 1 && c.ksw == 4);
  return cfg && d.M >= 1 && d.M <= 8 && d.N >= 1 && d.K % (256 * c.ksw) == 0 && d.ldx % 8 == 0 &&
         (reinterpret_cast<uintptr_t>(d.x) % 16) == 0 && (reinterpret_cast<uintptr_t>(d.w) % 16) == 0;
}

sycl::event gemv_mx8(sycl::queue& q, const GemvMx8& d, const GemvMx8Config& c) {
  GemvMx8Params kp{};
  kp.x = G(d.x), kp.w = G(d.w), kp.s = G(d.s);
  kp.yf = d.y_bf16 ? nullptr : G(static_cast<float*>(d.y));
  kp.yb = d.y_bf16 ? G(static_cast<uint16_t*>(d.y)) : nullptr;
  kp.add = G(d.add);
  kp.clamp = d.act_clamp;
  kp.ldx = d.ldx, kp.ldy = d.ldy, kp.K = d.K, kp.N = d.N, kp.round = d.round_bf16 ? 1 : 0;
  switch (d.M) {
    case 1: return dispatch<1>(q, kp, c);
    case 2: return dispatch<2>(q, kp, c);
    case 3: return dispatch<3>(q, kp, c);
    case 4: return dispatch<4>(q, kp, c);
    case 5: return dispatch<5>(q, kp, c);
    case 6: return dispatch<6>(q, kp, c);
    case 7: return dispatch<7>(q, kp, c);
    default: return dispatch<8>(q, kp, c);
  }
}

}  // namespace b70

// SPDX-License-Identifier: Apache-2.0
// MXFP8-weight decode GEMV, see include/crocinfer/gemv_mx8.h.
#include "crocinfer/gemv_mx8.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "kcommon.h"

#include <stdexcept>

// ---- device builtins of the XMX path (IGC 2D block loads, SPV_INTEL_subgroup_matrix_multiply_accumulate)
#ifdef __SYCL_DEVICE_ONLY__
typedef int mx8_int2 __attribute__((ext_vector_type(2)));
typedef int mx8_int8 __attribute__((ext_vector_type(8)));
typedef uint32_t mx8_uint8 __attribute__((ext_vector_type(8)));
typedef uint16_t mx8_us2 __attribute__((ext_vector_type(2)));
typedef uint16_t mx8_us4 __attribute__((ext_vector_type(4)));
typedef uint16_t mx8_us8 __attribute__((ext_vector_type(8)));
typedef short mx8_s2 __attribute__((ext_vector_type(2)));
typedef short mx8_s4 __attribute__((ext_vector_type(4)));
typedef short mx8_s8 __attribute__((ext_vector_type(8)));
typedef float mx8_f2 __attribute__((ext_vector_type(2)));
typedef float mx8_f4 __attribute__((ext_vector_type(4)));
typedef float mx8_f8 __attribute__((ext_vector_type(8)));
// 2D block loads (base, width - 1 and pitch - 1 in bytes, height - 1, {x, y} in elements).
// Transposed 32-bit block of 16 rows x 8 dwords: lane l gets row y + l, dwords x .. x + 7.
extern "C" SYCL_EXTERNAL mx8_uint8 __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(intptr_t, int, int, int,
                                                                                           mx8_int2);
// 16-bit block of R rows x 16 columns: lane l gets column x + l of rows y .. y + R - 1 (zero past the height).
extern "C" SYCL_EXTERNAL uint16_t __builtin_IB_subgroup_block_read_flat_u16_m1k16v1(intptr_t, int, int, int, mx8_int2);
extern "C" SYCL_EXTERNAL mx8_us2 __builtin_IB_subgroup_block_read_flat_u16_m2k16v1(intptr_t, int, int, int, mx8_int2);
extern "C" SYCL_EXTERNAL mx8_us4 __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(intptr_t, int, int, int, mx8_int2);
extern "C" SYCL_EXTERNAL mx8_us8 __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(intptr_t, int, int, int, mx8_int2);
// DPAS 8 x M x 16 (bf16 x bf16 -> fp32): A lane l = column k = l of the M rows, B lane l = the 8 k
// pairs of column n = l (VNNI), C / D lane l = column n = l of the M rows.
SYCL_EXTERNAL float __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, short, mx8_int8, float, int32_t);
SYCL_EXTERNAL mx8_f2 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, mx8_s2, mx8_int8, mx8_f2, int32_t);
SYCL_EXTERNAL mx8_f4 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, mx8_s4, mx8_int8, mx8_f4, int32_t);
SYCL_EXTERNAL mx8_f8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, mx8_s8, mx8_int8, mx8_f8, int32_t);
#endif

namespace crocinfer {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 128;

struct GemvMx8Params {
  const CROCINFER_GLOBAL uint16_t* x;
  const CROCINFER_GLOBAL uint8_t* w;
  const CROCINFER_GLOBAL uint8_t* s;
  CROCINFER_GLOBAL float* yf;
  CROCINFER_GLOBAL uint16_t* yb;
  const CROCINFER_GLOBAL float* add;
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
  void step(const CROCINFER_GLOBAL uint8_t* const* wrow, const CROCINFER_GLOBAL uint8_t* const* srow, const CROCINFER_GLOBAL uint16_t* xrow,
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
    const CROCINFER_GLOBAL uint8_t* wrow[RS];
    const CROCINFER_GLOBAL uint8_t* srow[RS];
#pragma unroll
    for (int r = 0; r < RS; ++r) {
      const size_t row = static_cast<size_t>(sycl::min(row0 + r, p.N - 1));
      wrow[r] = p.w + row * p.K + ks * kslice + ln * 16;
      srow[r] = p.s + row * (p.K / 32) + (ks * kslice + ln * 16) / 32;
    }
    const CROCINFER_GLOBAL uint16_t* xrow = p.x + ks * kslice + ln * 16;

    float acc[RS][M];
#pragma unroll
    for (int r = 0; r < RS; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
    int i = 0;
    for (; i + U <= cpl; i += U) step<U>(wrow, srow, xrow, i, acc);
    for (; i < cpl; ++i) step<1>(wrow, srow, xrow, i, acc);

    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)red.template get_multi_ptr<sycl::access::decorated::no>().get();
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
        const CROCINFER_LOCAL float* src = sm + ((g * KSW + q) * (RS * M) + j) * 16;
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


// ---- XMX path ---------------------------------------------------------------------------------
// A sub-group owns NB blocks of 16 rows of W (n0 .. n0 + 16 NB) and the K range [kbeg, kbeg + K / sgs),
// walked in steps of KT inputs. Per step it issues every load first: per 16-row block and 32 inputs
// one transposed 2D load of W viewed as dwords [N][K / 4] (lane l: row n0 + l, 8 dwords = 32 e4m3 =
// one scale block), the row's KT / 32 scale bytes, and the x rows as DPAS A operands (16-bit 2D
// loads of MP rows; rows >= M read as zero). Decode, exact: the fp16 with bits
// (c & 0x80) << 8 | (c & 0x7F) << 7 is c * 2^-8, the top half of its fp32 the bf16 (e4m3 has 3
// mantissa bits). The k pairs of a lane form the VNNI B operand of DPAS 8 x MP x 16; a block's 32
// products sum in fp32 and add to the accumulator times 2^(S - 127 + 8) (exact, a power of two:
// the products are those of the SIMT path, only the fp32 summation order differs). The sgs
// sub-groups of a work-group sum through SLM in sub-group order, then the SIMT path's epilogue.
struct Mx8XmxParams {
  const CROCINFER_GLOBAL uint8_t* w;
  const CROCINFER_GLOBAL uint8_t* s;
  const CROCINFER_GLOBAL uint16_t* x;
  CROCINFER_GLOBAL float* yf;
  CROCINFER_GLOBAL uint16_t* yb;
  const CROCINFER_GLOBAL float* add;
  int ldx, ldy, K, N, M, round, sgs;
  float clamp;
};

template <int MP>
struct Mx8Vec;
#ifdef __SYCL_DEVICE_ONLY__
template <>
struct Mx8Vec<1> {
  using f = float;
  using a = short;
  static a ldx(intptr_t b, int w, int h, int pt, mx8_int2 c) {
    return static_cast<short>(__builtin_IB_subgroup_block_read_flat_u16_m1k16v1(b, w, h, pt, c));
  }
};
template <>
struct Mx8Vec<2> {
  using f = mx8_f2;
  using a = mx8_s2;
  static a ldx(intptr_t b, int w, int h, int pt, mx8_int2 c) {
    return __builtin_bit_cast(a, __builtin_IB_subgroup_block_read_flat_u16_m2k16v1(b, w, h, pt, c));
  }
};
template <>
struct Mx8Vec<4> {
  using f = mx8_f4;
  using a = mx8_s4;
  static a ldx(intptr_t b, int w, int h, int pt, mx8_int2 c) {
    return __builtin_bit_cast(a, __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(b, w, h, pt, c));
  }
};
template <>
struct Mx8Vec<8> {
  using f = mx8_f8;
  using a = mx8_s8;
  static a ldx(intptr_t b, int w, int h, int pt, mx8_int2 c) {
    return __builtin_bit_cast(a, __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(b, w, h, pt, c));
  }
};
#endif

// Four e4m3 (dword d, bytes b0 .. b3) -> the bf16 pairs (b0, b1) and (b2, b3), unscaled times 2^-8.
// Two bytes per 32-bit op: t = byte << 7 puts e4m3's exponent and mantissa where fp16 has them and
// its sign at bit 14; t + (t & bit 14) moves the sign to bit 15. The fp16 is c * 2^-8 exactly
// (subnormals included: fp16 conversion normalises them), its fp32 top half the bf16 (exact).
inline void mx8_dec4(uint32_t d, uint32_t& lo, uint32_t& hi) {
  uint32_t te = (d << 7) & 0x7F807F80u, to = (d >> 1) & 0x7F807F80u;  // (b0 | b2 << 16), (b1 | b3 << 16)
  te += te & 0x40004000u;
  to += to & 0x40004000u;
  const auto he = sycl::bit_cast<sycl::vec<sycl::half, 2>>(te), ho = sycl::bit_cast<sycl::vec<sycl::half, 2>>(to);
  const uint32_t f0 = sycl::bit_cast<uint32_t>(static_cast<float>(he[0])), f2 = sycl::bit_cast<uint32_t>(static_cast<float>(he[1]));
  const uint32_t f1 = sycl::bit_cast<uint32_t>(static_cast<float>(ho[0])), f3 = sycl::bit_cast<uint32_t>(static_cast<float>(ho[1]));
  lo = (f0 >> 16) | (f1 & 0xFFFF0000u);
  hi = (f2 >> 16) | (f3 & 0xFFFF0000u);
}

// 256 registers when a step's loads (W dwords, x operands) and accumulators need more than ~72
constexpr int mx8_xmx_grf(int MP, int NB, int KT) { return NB * KT / 4 + MP * KT / 32 + NB * MP > 72 ? 256 : 128; }

template <int MP, int NB, int KT>
struct Mx8XmxKernel {
  Mx8XmxParams p;
  sycl::local_accessor<float, 1> red;  // [sgs][NB][MP][16]
  static constexpr int NC = 16 * NB, NL = KT / 32, OUT = NB * MP * 16;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              sycl::ext::intel::experimental::grf_size<mx8_xmx_grf(MP, NB, KT)>};
  }

  void epilogue(int n0, int o, float v) const {
    const int b = o / (MP * 16), m = (o / 16) % MP, n = n0 + 16 * b + o % 16;
    if (m >= p.M || n >= p.N) return;
    const size_t o2 = static_cast<size_t>(m) * p.ldy + n;
    if (p.add) v += p.add[o2];
    if (p.clamp > 0.f) {
      const float a = rbf(v);
      const float c = sycl::fmax(rbf(p.clamp * sycl::tanh(a / p.clamp)), 0.f);
      v = rbf(c * c);
    }
    if (p.yb) p.yb[o2] = float_to_bf16(v);
    else p.yf[o2] = p.round ? rbf(v) : v;
  }

  void operator()(sycl::nd_item<1> it) const {
#ifdef __SYCL_DEVICE_ONLY__
    using V = Mx8Vec<MP>;
    const auto sg = it.get_sub_group();
    const int ln = static_cast<int>(sg.get_local_linear_id()), sgi = static_cast<int>(sg.get_group_linear_id());
    const int n0 = static_cast<int>(it.get_group(0)) * NC;
    const int kr = p.K / p.sgs, kbeg = sgi * kr, kend = kbeg + kr;
    const intptr_t wb = reinterpret_cast<intptr_t>(p.w), xb = reinterpret_cast<intptr_t>(p.x);
    const CROCINFER_GLOBAL uint8_t* srow[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) srow[b] = p.s + static_cast<size_t>(sycl::min(n0 + 16 * b + ln, p.N - 1)) * (p.K / 32);
    typename V::f acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    for (int k0 = kbeg; k0 < kend; k0 += KT) {
      mx8_uint8 raw[NL][NB];
      uint32_t sraw[NB];  // the step's scale bytes (block l in byte l)
      typename V::a xa[2 * NL];
#pragma unroll
      for (int l = 0; l < NL; ++l)
#pragma unroll
        for (int b = 0; b < NB; ++b)
          raw[l][b] = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(wb, p.K - 1, p.N - 1, p.K - 1,
                                                                             mx8_int2{(k0 + 32 * l) >> 2, n0 + 16 * b});
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        if constexpr (NL == 4) sraw[b] = *reinterpret_cast<const CROCINFER_GLOBAL uint32_t*>(srow[b] + (k0 >> 5));
        else if constexpr (NL == 2) sraw[b] = *reinterpret_cast<const CROCINFER_GLOBAL uint16_t*>(srow[b] + (k0 >> 5));
        else sraw[b] = srow[b][k0 >> 5];
      }
#pragma unroll
      for (int i = 0; i < 2 * NL; ++i) xa[i] = V::ldx(xb, 2 * p.K - 1, p.M - 1, 2 * p.ldx - 1, mx8_int2{k0 + 16 * i, 0});
#pragma unroll
      for (int l = 0; l < NL; ++l)
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          // the block's 32 products in DPAS (unscaled weights), then acc += part * 2^(S - 127 + 8)
          typename V::f part = 0.f;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mx8_int8 B;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint32_t lo, hi;
              mx8_dec4(raw[l][b][4 * h + j], lo, hi);
              B[2 * j] = static_cast<int>(lo);
              B[2 * j + 1] = static_cast<int>(hi);
            }
            part = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, xa[2 * l + h], B, part, 0x3000);
          }
          acc[b] += part * e8m0_x256((sraw[b] >> (8 * l)) & 0xFFu);
        }
    }
    auto accm = [&](int b, int m) -> float {
      if constexpr (MP == 1) return acc[b];
      else return acc[b][m];
    };
    if (p.sgs == 1) {
#pragma unroll
      for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int m = 0; m < MP; ++m) epilogue(n0, (b * MP + m) * 16 + ln, accm(b, m));
      return;
    }
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)red.template get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int m = 0; m < MP; ++m) sm[sgi * OUT + (b * MP + m) * 16 + ln] = accm(b, m);
    slm_barrier(it);
    for (int o = static_cast<int>(it.get_local_id(0)); o < OUT; o += p.sgs * 16) {
      float v = 0.f;
      for (int q = 0; q < p.sgs; ++q) v += sm[q * OUT + o];
      epilogue(n0, o, v);
    }
#endif
  }
};

template <int MP, int NB, int KT>
sycl::event launch_xmx(sycl::queue& q, const Mx8XmxParams& kp) {
  const int nwg = (kp.N + 16 * NB - 1) / (16 * NB);
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(kp.sgs > 1 ? kp.sgs * NB * MP * 16 : 1), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * kp.sgs * 16, kp.sgs * 16), Mx8XmxKernel<MP, NB, KT>{kp, red});
  });
}

template <int MP>
sycl::event dispatch_xmx(sycl::queue& q, const Mx8XmxParams& kp, const GemvMx8Config& c) {
  if (c.nb == 2) {
    if (c.kt == 32) return launch_xmx<MP, 2, 32>(q, kp);
    if (c.kt == 64) return launch_xmx<MP, 2, 64>(q, kp);
    return launch_xmx<MP, 2, 128>(q, kp);
  }
  if (c.kt == 32) return launch_xmx<MP, 1, 32>(q, kp);
  if (c.kt == 64) return launch_xmx<MP, 1, 64>(q, kp);
  return launch_xmx<MP, 1, 128>(q, kp);
}

// mx8_to_kn_bf16: a work-group of 256 lanes transposes a 64 (n) x 64 (k) tile through SLM: lane l
// reads 16 bytes (k chunk l % 4) of row n0 + l / 4 and writes 16 output columns (n chunk l % 4) of
// row k0 + l / 4.
struct Mx8ToKnParams {
  const CROCINFER_GLOBAL uint8_t* w;
  const CROCINFER_GLOBAL uint8_t* s;
  CROCINFER_GLOBAL uint16_t* out;
  int N, K, ldo;
};
struct Mx8ToKnKernel {
  Mx8ToKnParams p;
  sycl::local_accessor<uint16_t, 1> tile;  // [64 k][64 + 8 n]
  void operator()(sycl::nd_item<2> it) const {
    const int l = static_cast<int>(it.get_local_id(1));
    const int n0 = static_cast<int>(it.get_group(1)) * 64, k0 = static_cast<int>(it.get_group(0)) * 64;
    CROCINFER_LOCAL uint16_t* t = (CROCINFER_LOCAL uint16_t*)tile.template get_multi_ptr<sycl::access::decorated::no>().get();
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
      CROCINFER_GLOBAL uint16_t* o = p.out + static_cast<size_t>(k0 + kr) * p.ldo + n0 + nc;
      const CROCINFER_LOCAL uint16_t* src = t + kr * kPitch + nc;
      sycl::uint4 a, b;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = static_cast<uint32_t>(src[2 * i]) | (static_cast<uint32_t>(src[2 * i + 1]) << 16);
        b[i] = static_cast<uint32_t>(src[8 + 2 * i]) | (static_cast<uint32_t>(src[8 + 2 * i + 1]) << 16);
      }
      CROCINFER_GU4(o) = a;
      CROCINFER_GU4(o + 8) = b;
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

namespace {
bool xmx_cfg_ok(const GemvMx8& d, const GemvMx8Config& c) {
  const auto al = [](const void* ptr, uintptr_t a) { return reinterpret_cast<uintptr_t>(ptr) % a == 0; };
  return (c.nb == 1 || c.nb == 2) && (c.kt == 32 || c.kt == 64 || c.kt == 128) && c.sgs >= 1 && c.sgs <= 32 &&
         d.K >= 64 && d.K % (c.kt * c.sgs) == 0 && d.ldx >= d.K && d.ldx % 8 == 0 && al(d.w, 64) && al(d.x, 64) &&
         al(d.s, 4) && d.N >= 1;
}
}  // namespace

GemvMx8Config gemv_mx8_choose(const GemvMx8& d) {
  if (d.M >= 2) {
    // XMX, 16 rows x 128 inputs per sub-group step (nb = 2 never won); split K over the sub-groups
    // of a work-group until ~640 sub-groups are in flight: longer K walks per sub-group beat more
    // parallelism (tuned on N 512 .. 9216, K 2048 .. 6144; within ~3% of the best of a sweep).
    GemvMx8Config c;
    c.xmx = true;
    c.nb = 1;
    c.kt = d.K % 128 == 0 ? 128 : d.K % 64 == 0 ? 64 : 32;
    c.sgs = 1;
    const long nwg = (d.N + 15) / 16;
    for (int t = 1; t <= 32; ++t) {
      if (d.K % (c.kt * t)) continue;
      c.sgs = t;
      if (nwg * t >= 640) break;
    }
    if (xmx_cfg_ok(d, c)) return c;
  }
  // M = 1: the SIMT kernel is at bandwidth (the XMX path is slower there)
  if (d.K % 512 == 0 && static_cast<long>(d.N) * d.K < (8l << 20)) return {2, 2};
  return {2, 1};
}

bool gemv_mx8_supported(const GemvMx8& d, const GemvMx8Config& c) {
  if (c.xmx) return d.M >= 1 && d.M <= 8 && xmx_cfg_ok(d, c);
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
  if (c.xmx) {
    Mx8XmxParams xp{};
    xp.w = kp.w, xp.s = kp.s, xp.x = kp.x, xp.yf = kp.yf, xp.yb = kp.yb, xp.add = kp.add;
    xp.ldx = d.ldx, xp.ldy = d.ldy, xp.K = d.K, xp.N = d.N, xp.M = d.M, xp.round = kp.round, xp.sgs = c.sgs;
    xp.clamp = d.act_clamp;
    if (d.M == 1) return dispatch_xmx<1>(q, xp, c);
    if (d.M == 2) return dispatch_xmx<2>(q, xp, c);
    if (d.M <= 4) return dispatch_xmx<4>(q, xp, c);
    return dispatch_xmx<8>(q, xp, c);
  }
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

}  // namespace crocinfer

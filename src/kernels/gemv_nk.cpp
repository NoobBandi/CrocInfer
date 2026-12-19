// SPDX-License-Identifier: Apache-2.0
// BF16-weight decode GEMV, see include/crocinfer/gemv_nk.h.
#include "crocinfer/gemv_nk.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 128;

struct Params {  // pointers carry the global qualifier in device code (see kcommon.h)
  const CROCINFER_GLOBAL uint16_t* x;
  const CROCINFER_GLOBAL uint16_t* w;
  CROCINFER_GLOBAL float* yf;
  CROCINFER_GLOBAL uint16_t* yb;
  const CROCINFER_GLOBAL float* scale;
  int ldx, ldy, K, N, round;
};

template <int M, int RS, int KSW>
struct Kernel {
  Params p;
  sycl::local_accessor<float, 1> red;  // [8 sub-groups][RS * M][16 lanes]

  static constexpr int RG = 8 / KSW;                 // row groups per work-group
  static constexpr int ROWS = RG * RS;               // rows per work-group
  static constexpr int U = (M * RS > 8) ? 2 : 4;     // chunks per lane in flight per row

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              sycl::ext::intel::experimental::grf_size<(M * RS >= 8 ? 256u : 128u)>};
  }

  template <int UU>
  void step(const CROCINFER_GLOBAL uint16_t* const* wrow, const CROCINFER_GLOBAL uint16_t* xrow, int i,
            float (&acc)[RS][M]) const {
    sycl::uint4 wv[RS][UU], xv[M][UU];
#pragma unroll
    for (int u = 0; u < UU; ++u)
#pragma unroll
      for (int r = 0; r < RS; ++r) wv[r][u] = ld16(wrow[r] + (i + u) * 128);
#pragma unroll
    for (int u = 0; u < UU; ++u)
#pragma unroll
      for (int m = 0; m < M; ++m) xv[m][u] = ld16(xrow + static_cast<size_t>(m) * p.ldx + (i + u) * 128);
#pragma unroll
    for (int u = 0; u < UU; ++u) {
      float xf[M][8];
#pragma unroll
      for (int m = 0; m < M; ++m) unpack8(xv[m][u], xf[m]);
#pragma unroll
      for (int r = 0; r < RS; ++r) {
        float wf[8];
        unpack8(wv[r][u], wf);
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[r][m] += wf[e] * xf[m][e];
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int ln = l % 16, sg = l / 16;
    const int rg = sg / KSW, ks = sg % KSW;
    const int row0 = static_cast<int>(it.get_group(0)) * ROWS + rg * RS;
    const int kslice = p.K / KSW;            // elements per K slice
    const int cpl = kslice / (16 * 8);       // 16-byte chunks per lane per row
    const CROCINFER_GLOBAL uint16_t* wrow[RS];
#pragma unroll
    for (int r = 0; r < RS; ++r)
      wrow[r] = p.w + static_cast<size_t>(sycl::min(row0 + r, p.N - 1)) * p.K + ks * kslice + ln * 8;
    const CROCINFER_GLOBAL uint16_t* xrow = p.x + ks * kslice + ln * 8;

    float acc[RS][M];
#pragma unroll
    for (int r = 0; r < RS; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

    int i = 0;
    for (; i + U <= cpl; i += U) step<U>(wrow, xrow, i, acc);
    for (; i < cpl; ++i) step<1>(wrow, xrow, i, acc);

    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)red.template get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
    for (int r = 0; r < RS; ++r)
#pragma unroll
      for (int m = 0; m < M; ++m) sm[(sg * (RS * M) + r * M + m) * 16 + ln] = acc[r][m];
    slm_barrier(it);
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
        if (p.round) v = rbf(v);
        if (p.scale) v *= p.scale[m];
        if (p.yb)
          p.yb[static_cast<size_t>(m) * p.ldy + row] = float_to_bf16(v);
        else
          p.yf[static_cast<size_t>(m) * p.ldy + row] = v;
      }
    }
  }
};

template <int M, int RS, int KSW>
sycl::event launch(sycl::queue& q, const Params& kp) {
  constexpr int ROWS = (8 / KSW) * RS;
  const int nwg = (kp.N + ROWS - 1) / ROWS;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(8 * RS * M * 16), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * kWg, kWg), Kernel<M, RS, KSW>{kp, red});
  });
}

template <int M>
sycl::event dispatch(sycl::queue& q, const Params& kp, const GemvBf16Config& c) {
  if (c.rs == 4 && c.ksw == 1) return launch<M, 4, 1>(q, kp);
  if (c.rs == 2 && c.ksw == 1) return launch<M, 2, 1>(q, kp);
  if (c.rs == 1 && c.ksw == 1) return launch<M, 1, 1>(q, kp);
  if (c.rs == 2 && c.ksw == 2) return launch<M, 2, 2>(q, kp);
  if (c.rs == 1 && c.ksw == 4) return launch<M, 1, 4>(q, kp);
  return launch<M, 1, 8>(q, kp);
}

}  // namespace

GemvBf16Config gemv_bf16_choose(const GemvBf16& d) {
  // Measured (test_moe_glue sweep): 2 rows per sub-group with K split over 2 sub-groups is best or
  // within 0.3 us for the router / shared shapes; lm_head-sized matrices stream at ~600 GB/s with
  // any config but rs2/ksw1 (ksw8 falls to 340 GB/s at M = 8).
  if (static_cast<long>(d.N) * d.K >= (32l << 20)) return {2, 1};
  if (d.K % 256 == 0) return {2, 2};
  return {1, 1};
}

bool gemv_bf16_supported(const GemvBf16& d, const GemvBf16Config& c) {
  const bool cfg = (c.rs == 4 && c.ksw == 1) || (c.rs == 2 && c.ksw == 1) || (c.rs == 1 && c.ksw == 1) ||
                   (c.rs == 2 && c.ksw == 2) || (c.rs == 1 && c.ksw == 4) || (c.rs == 1 && c.ksw == 8);
  const int cpl = d.K % (128 * c.ksw) == 0 ? d.K / (128 * c.ksw) : 0;
  return cfg && d.M >= 1 && d.M <= 8 && d.N >= 1 && cpl >= 1 &&
         d.ldx % 8 == 0 && (reinterpret_cast<uintptr_t>(d.x) % 16) == 0 && (reinterpret_cast<uintptr_t>(d.w) % 16) == 0;
}

sycl::event gemv_bf16(sycl::queue& q, const GemvBf16& d, const GemvBf16Config& c) {
  Params kp{};
  kp.x = G(d.x), kp.w = G(d.w);
  kp.yf = d.y_bf16 ? nullptr : G(static_cast<float*>(d.y));
  kp.yb = d.y_bf16 ? G(static_cast<uint16_t*>(d.y)) : nullptr;
  kp.scale = G(d.row_scale);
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

}  // namespace crocinfer

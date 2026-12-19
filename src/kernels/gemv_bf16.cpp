// SPDX-License-Identifier: Apache-2.0
// BF16 row GEMV, see include/crocinfer/gemv_bf16.h.
#include "crocinfer/gemv_bf16.h"

#include "dev_util.h"

namespace crocinfer {
namespace {

constexpr int kWg = 256;
constexpr int kLpr = 8;                       // lanes per row
constexpr int kRows = kWg / kLpr;             // 32 rows per work-group
constexpr int kChunks = kRowGemvSlice / (kLpr * 8);  // 8 loads of 8 bf16 per lane
constexpr int kCtrStride = 64;                // uint32 between counters (one 256 B line each)

struct P {
  const uint16_t* x;
  const uint16_t* w;
  const uint16_t* w2;
  uint16_t* out;
  float* inj;
  float* part;
  uint32_t* cnt;
  int K, N, n_split, ldx, ldo, S, epi;
  float inv_hc;
};

template <int M>
inline void epilogue(const P& p, int m, int n, float y) {
  if (p.epi == static_cast<int>(RowGemvEpilogue::Bf16)) {
    p.out[static_cast<size_t>(m) * p.ldo + n] = dev::float_to_bf16(y);
    return;
  }
  const float t = dev::rbf(dev::rbf(y) * p.inv_hc);  // Linear output bf16, then / hc_count in bf16
  if (n < p.n_split) {
    p.out[static_cast<size_t>(m) * p.n_split + n] = dev::float_to_bf16(dev::siluf(t));
  } else {
    p.inj[static_cast<size_t>(m) * (p.N - p.n_split) + (n - p.n_split)] = dev::rbf(2.0f * dev::rbf(dev::sigmoidf(t)));
  }
}

template <int M>
struct RowGemvKernel {
  P p;
  sycl::local_accessor<float, 1> xs;   // [M][512]
  sycl::local_accessor<float, 1> red;  // [M][256]
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int rg = wg / p.S, s = wg % p.S;  // row group, K slice
    const int rr = lid / kLpr, sub = lid % kLpr;
    const int n = rg * kRows + rr;
    const int nc = n < p.N ? n : p.N - 1;
    const uint16_t* wrow = nc < p.n_split ? p.w + static_cast<size_t>(nc) * p.K
                                          : p.w2 + static_cast<size_t>(nc - p.n_split) * p.K;
    const int k0 = s * kRowGemvSlice;
    // weights first: 8 independent 16-byte loads per lane
    sycl::uint4 wv[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) wv[c] = dev::ld16(wrow + k0 + c * (kLpr * 8) + sub * 8);
    // stage the x slice in SLM as fp32
    for (int t = lid; t < M * (kRowGemvSlice / 8); t += kWg) {
      const int m = t / (kRowGemvSlice / 8), ch = t % (kRowGemvSlice / 8);
      float f[8];
      dev::unpack8(dev::ld16(p.x + static_cast<size_t>(m) * p.ldx + k0 + ch * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) xs[m * kRowGemvSlice + ch * 8 + j] = f[j];
    }
    sycl::group_barrier(it.get_group());
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      float wf[8];
      dev::unpack8(wv[c], wf);
      const int kk = c * (kLpr * 8) + sub * 8;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(&xs[m * kRowGemvSlice + kk]);
        const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(&xs[m * kRowGemvSlice + kk + 4]);
        acc[m] += wf[0] * a[0] + wf[1] * a[1] + wf[2] * a[2] + wf[3] * a[3] + wf[4] * b[0] + wf[5] * b[1] +
                  wf[6] * b[2] + wf[7] * b[3];
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[m * kWg + lid] = acc[m];
    sycl::group_barrier(it.get_group());
    // lanes (m, row) sum the 8 lanes of a row
    float y = 0.f;
    const int om = lid / kRows, orr = lid % kRows, on = rg * kRows + orr;
    const bool own = lid < M * kRows && on < p.N;
    if (lid < M * kRows) {
#pragma unroll
      for (int j = 0; j < kLpr; ++j) y += red[om * kWg + orr * kLpr + j];
    }
    if (p.S == 1) {
      if (own) epilogue<M>(p, om, on, y);
      return;
    }
    if (own) p.part[(static_cast<size_t>(s) * M + om) * p.N + on] = y;
    // last arriver of the row group sums the slices in order
    dev::release_lanes();
    sycl::group_barrier(it.get_group());
    uint32_t last = 0;
    if (lid == 0) {
      dev::dev_atomic<uint32_t> ctr(p.cnt[static_cast<size_t>(rg) * kCtrStride]);
      const uint32_t old = ctr.fetch_add(1u);
      last = old == static_cast<uint32_t>(p.S - 1) ? 1u : 0u;
      if (last) ctr.store(0u);
    }
    last = sycl::group_broadcast(it.get_group(), last, 0);
    if (!last) return;
    if (it.get_sub_group().get_group_linear_id() == 0) dev::acquire_l1();
    sycl::group_barrier(it.get_group());
    if (own) {
      float t = 0.f;
      for (int q = 0; q < p.S; ++q) t += p.part[(static_cast<size_t>(q) * M + om) * p.N + on];
      epilogue<M>(p, om, on, t);
    }
  }
};

template <int M>
sycl::event launch(sycl::queue& q, const P& p) {
  const int groups = (p.N + kRows - 1) / kRows;
  return q.submit([&](sycl::handler& cg) {
    RowGemvKernel<M> k{p, sycl::local_accessor<float, 1>(sycl::range<1>(M * kRowGemvSlice), cg),
                       sycl::local_accessor<float, 1>(sycl::range<1>(M * kWg), cg)};
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * p.S * kWg, kWg), k);
  });
}

}  // namespace

const char* row_gemv_check(const RowGemvDesc& d) {
  if (d.M < 1 || d.M > 8) return "M must be 1..8";
  if (d.K % kRowGemvSlice) return "K % 512 != 0";
  if (d.N < 1 || d.n_split < 0 || d.n_split > d.N) return "bad N / n_split";
  if (d.n_split < d.N && !d.w2) return "rows >= n_split need w2";
  if (d.ldx % 8 || d.ldx < d.K) return "ldx";
  if (!d.x || !d.w) return "null pointer";
  if (d.epi == RowGemvEpilogue::Bf16 && (!d.out || d.ldo < d.N)) return "out / ldo";
  if (d.epi == RowGemvEpilogue::HcDown && (!d.out || (d.n_split < d.N && !d.inj))) return "act / inj";
  return "";
}

size_t row_gemv_part_floats(const RowGemvDesc& d) {
  return static_cast<size_t>(d.K / kRowGemvSlice) * d.M * d.N;
}
size_t row_gemv_counter_words(const RowGemvDesc& d) {
  return static_cast<size_t>((d.N + kRows - 1) / kRows) * kCtrStride;
}

sycl::event row_gemv(sycl::queue& q, const RowGemvDesc& d, float* part, uint32_t* counters) {
  P p{d.x, d.w, d.w2 ? d.w2 : d.w, d.out, d.inj, part, counters, d.K, d.N, d.n_split, d.ldx, d.ldo,
      d.K / kRowGemvSlice, static_cast<int>(d.epi), 1.0f / d.hc};
  switch (d.M) {
    case 1: return launch<1>(q, p);
    case 2: return launch<2>(q, p);
    case 3: return launch<3>(q, p);
    case 4: return launch<4>(q, p);
    case 5: return launch<5>(q, p);
    case 6: return launch<6>(q, p);
    case 7: return launch<7>(q, p);
    default: return launch<8>(q, p);
  }
}

}  // namespace crocinfer

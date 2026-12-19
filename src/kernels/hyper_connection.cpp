// SPDX-License-Identifier: Apache-2.0
// Hyper-connection GatedResidual kernels, see include/crocinfer/hyper_connection.h.
#include "crocinfer/hyper_connection.h"

#include "crocinfer/gemv_bf16.h"
#include "crocinfer/rmsnorm.h"
#include "dev_util.h"

namespace crocinfer {
namespace {

constexpr int kWg = 256;

RowGemvDesc down_desc(int M, const HcWeights& w, HcScratch& s, float* inj) {
  RowGemvDesc d;
  d.M = M;
  d.K = kHcWidth;
  d.N = kHcRank + (w.inject ? kHcCount : 0);
  d.x = s.normed;
  d.ldx = kHcWidth;
  d.w = w.down;
  d.w2 = w.inject;
  d.n_split = kHcRank;
  d.epi = RowGemvEpilogue::HcDown;
  d.out = s.act;
  d.inj = inj;
  d.hc = static_cast<float>(kHcCount);
  return d;
}

// up (K = 256) + sigmoid + weighted mean over the streams. A work-group owns 8 output columns j and
// the 4 up rows s*2048 + j of each (32 rows, 8 lanes per row, 4 loads of 16 bytes per lane).
template <int M>
struct UpMixKernel {
  const uint16_t* up;
  const uint16_t* act;
  const uint16_t* normed;
  uint16_t* mixed;
  sycl::local_accessor<float, 1> as;   // [M][256]
  sycl::local_accessor<float, 1> red;  // [M][256]
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    constexpr int kLpr = 8, kChunks = kHcRank / (kLpr * 8), kCols = kWg / kLpr / kHcCount;  // 4 chunks, 8 cols
    const int lid = static_cast<int>(it.get_local_id(0));
    const int j0 = static_cast<int>(it.get_group(0)) * kCols;
    const int rr = lid / kLpr, sub = lid % kLpr;
    const int row = (rr / kCols) * kHcHidden + j0 + rr % kCols;
    sycl::uint4 wv[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) wv[c] = dev::ld16(up + static_cast<size_t>(row) * kHcRank + c * 64 + sub * 8);
    for (int t = lid; t < M * kHcRank / 8; t += kWg) {
      float f[8];
      dev::unpack8(dev::ld16(act + t * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) as[t * 8 + j] = f[j];
    }
    sycl::group_barrier(it.get_group());
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      float wf[8];
      dev::unpack8(wv[c], wf);
      const int kk = c * 64 + sub * 8;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(&as[m * kHcRank + kk]);
        const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(&as[m * kHcRank + kk + 4]);
        acc[m] += wf[0] * a[0] + wf[1] * a[1] + wf[2] * a[2] + wf[3] * a[3] + wf[4] * b[0] + wf[5] * b[1] +
                  wf[6] * b[2] + wf[7] * b[3];
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) red[m * kWg + lid] = acc[m];
    sycl::group_barrier(it.get_group());
    // lanes (m, row): u -> s = sigmoid(u) -> p = s * normed, all bf16; p goes back to SLM
    float pv = 0.f;
    const int om = lid / 32, orr = lid % 32;
    if (lid < M * 32) {
      float u = 0.f;
#pragma unroll
      for (int j = 0; j < kLpr; ++j) u += red[om * kWg + orr * kLpr + j];
      const int orow = (orr / kCols) * kHcHidden + j0 + orr % kCols;
      const float sg = dev::rbf(dev::sigmoidf(dev::rbf(u)));
      pv = dev::rbf(sg * dev::bf16_to_float(normed[static_cast<size_t>(om) * kHcWidth + orow]));
    }
    sycl::group_barrier(it.get_group());
    if (lid < M * 32) as[om * 32 + orr] = pv;
    sycl::group_barrier(it.get_group());
    if (lid < M * kCols) {
      const int m = lid / kCols, jj = lid % kCols;
      float sum = 0.f;
#pragma unroll
      for (int sidx = 0; sidx < kHcCount; ++sidx) sum += as[m * 32 + sidx * kCols + jj];
      mixed[static_cast<size_t>(m) * kHcHidden + j0 + jj] = dev::float_to_bf16(sum * (1.0f / kHcCount));
    }
  }
};

template <int M>
sycl::event launch_up_mix(sycl::queue& q, const HcWeights& w, const HcScratch& s, uint16_t* mixed) {
  return q.submit([&](sycl::handler& cg) {
    UpMixKernel<M> k{w.up, s.act, s.normed, mixed, sycl::local_accessor<float, 1>(sycl::range<1>(M * kHcRank), cg),
                     sycl::local_accessor<float, 1>(sycl::range<1>(M * kWg), cg)};
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kHcHidden / 8) * kWg, kWg), k);
  });
}

}  // namespace

size_t hc_part_floats() { return static_cast<size_t>(kHcWidth / kRowGemvSlice) * 8 * (kHcRank + kHcCount); }
size_t hc_counter_words() { return 64 * ((kHcRank + kHcCount + kRowGemvRows - 1) / kRowGemvRows); }

sycl::event hc_mix(sycl::queue& q, int M, const HcWeights& w, HcScratch& s, uint16_t* mixed, float* inj,
                   std::vector<sycl::event>* ev) {
  const RowGemvDesc d = down_desc(M, w, s, inj);
  sycl::event e1 = row_gemv(q, d, s.part, s.counters);
  sycl::event e2;
  switch (M) {
    case 1: e2 = launch_up_mix<1>(q, w, s, mixed); break;
    case 2: e2 = launch_up_mix<2>(q, w, s, mixed); break;
    case 3: e2 = launch_up_mix<3>(q, w, s, mixed); break;
    case 4: e2 = launch_up_mix<4>(q, w, s, mixed); break;
    case 5: e2 = launch_up_mix<5>(q, w, s, mixed); break;
    case 6: e2 = launch_up_mix<6>(q, w, s, mixed); break;
    case 7: e2 = launch_up_mix<7>(q, w, s, mixed); break;
    default: e2 = launch_up_mix<8>(q, w, s, mixed); break;
  }
  if (ev) {
    ev->push_back(e1);
    ev->push_back(e2);
  }
  return e2;
}

sycl::event hc_forward(sycl::queue& q, int M, const HcWeights& w, const uint16_t* h, HcScratch& s, uint16_t* mixed,
                       float* inj, std::vector<sycl::event>* ev) {
  RmsNormDesc nd;
  nd.rows = M;
  nd.n = kHcWidth;
  nd.group = kHcHidden;
  nd.x = h;
  nd.ldx = kHcWidth;
  nd.out = s.normed;
  nd.ldo = kHcWidth;
  nd.w = w.norm_w;
  nd.w_len = kHcWidth;
  sycl::event e0 = rmsnorm(q, nd);
  if (ev) ev->push_back(e0);
  return hc_mix(q, M, w, s, mixed, inj, ev);
}

sycl::event hc_combine(sycl::queue& q, int M, const uint16_t* h, const uint16_t* y, const float* inj, uint16_t* out) {
  const size_t chunks = static_cast<size_t>(M) * kHcWidth / 8;
  return q.parallel_for(sycl::nd_range<1>((chunks + kWg - 1) / kWg * kWg, kWg),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                          const size_t t = it.get_global_id(0);
                          if (t >= chunks) return;
                          const size_t e = t * 8;
                          const int m = static_cast<int>(e / kHcWidth), c = static_cast<int>(e % kHcWidth);
                          const float iw = inj[m * kHcCount + c / kHcHidden];
                          float hv[8], yv[8], o[8];
                          dev::unpack8(dev::ld16(h + e), hv);
                          dev::unpack8(dev::ld16(y + static_cast<size_t>(m) * kHcHidden + c % kHcHidden), yv);
#pragma unroll
                          for (int j = 0; j < 8; ++j) o[j] = hv[j] + dev::rbf(yv[j] * iw);
                          dev::st16(out + e, dev::pack8(o));
                        });
}

sycl::event hc_combine_norm(sycl::queue& q, int M, const uint16_t* h, const uint16_t* y, const float* inj,
                            uint16_t* out, const uint16_t* next_norm_w, uint16_t* normed, float eps) {
  // one work-group per (token, stream): 256 lanes x 8 elements = 2048
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHcCount * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int g = static_cast<int>(it.get_group(0));
                      const int m = g / kHcCount, sidx = g % kHcCount;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      const int c = sidx * kHcHidden + lid * 8;
                      const size_t e = static_cast<size_t>(m) * kHcWidth + c;
                      const float iw = inj[m * kHcCount + sidx];
                      float hv[8], yv[8], o[8];
                      dev::unpack8(dev::ld16(h + e), hv);
                      dev::unpack8(dev::ld16(y + static_cast<size_t>(m) * kHcHidden + lid * 8), yv);
                      float ss = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        o[j] = dev::rbf(hv[j] + dev::rbf(yv[j] * iw));
                        ss += o[j] * o[j];
                      }
                      dev::st16(out + e, dev::pack8(o));
                      ss = dev::seg_sum(it, &slm[0], ss, kWg);
                      const float r = sycl::rsqrt(ss * (1.0f / kHcHidden) + eps);
                      float wv[8], nv[8];
                      dev::unpack8(dev::ld16(next_norm_w + c), wv);
#pragma unroll
                      for (int j = 0; j < 8; ++j) nv[j] = (o[j] * r) * (1.0f + wv[j]);
                      dev::st16(normed + e, dev::pack8(nv));
                    });
  });
}

}  // namespace crocinfer

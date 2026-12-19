// SPDX-License-Identifier: Apache-2.0
#include "model/hc_kn.h"

#include "crocinfer/hyper_connection.h"
#include "crocinfer/rmsnorm.h"
#include "kernels/dev_util.h"

namespace crocinfer::model {

namespace {
constexpr int kRank = kHcRank;      // 256
constexpr int kW = kHcWidth;        // 8192
constexpr int kHid = kHcHidden;     // 2048
constexpr int kDnLd = kRank + kHcCount;
}  // namespace

sycl::event hc_kn_mix(sycl::queue& q, int M, const HcKn& w, const HcKnScratch& s, const LinScratch& ls, uint16_t* mixed,
                      float* inj, std::vector<sycl::event>* ev) {
  auto rec = [ev](sycl::event e) {
    if (ev) ev->push_back(e);
    return e;
  };
  rec(linear(q, w.down, M, s.normed, kW, s.dn, kDnLd, LinOut::F32, ls));
  const bool has_inj = w.inject.w != nullptr;
  if (has_inj) rec(linear(q, w.inject, M, s.normed, kW, s.dn + kRank, kDnLd, LinOut::F32, ls));
  {
    const float* dn = s.dn;
    uint16_t* act = s.act;
    const int n = has_inj ? kDnLd : kRank;
    rec(q.parallel_for(sycl::range<2>(M, n), [=](sycl::id<2> i) {
      const int m = i[0], c = i[1];
      const float t = dev::rbf(dev::rbf(dn[m * kDnLd + c]) * 0.25f);
      if (c < kRank) act[m * kRank + c] = dev::float_to_bf16(dev::siluf(t));
      else inj[m * kHcCount + (c - kRank)] = dev::rbf(2.0f * dev::rbf(dev::sigmoidf(t)));
    }));
  }
  rec(linear(q, w.up, M, s.act, kRank, s.u, kW, LinOut::Bf16, ls));
  const uint16_t* u = s.u;
  const uint16_t* normed = s.normed;
  return rec(q.parallel_for(sycl::range<2>(M, kHid / 8), [=](sycl::id<2> i) {
    const int m = i[0], j = i[1] * 8;
    float acc[8] = {};
#pragma unroll
    for (int st = 0; st < kHcCount; ++st) {
      const size_t e = static_cast<size_t>(m) * kW + st * kHid + j;
      float uv[8], nv[8];
      dev::unpack8(dev::ld16(u + e), uv);
      dev::unpack8(dev::ld16(normed + e), nv);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += dev::rbf(dev::rbf(dev::sigmoidf(uv[k])) * nv[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= 1.0f / kHcCount;
    dev::st16(mixed + static_cast<size_t>(m) * kHid + j, dev::pack8(acc));
  }));
}

sycl::event hc_kn_forward(sycl::queue& q, int M, const HcKn& w, const uint16_t* h, const HcKnScratch& s,
                          const LinScratch& ls, uint16_t* mixed, float* inj, std::vector<sycl::event>* ev) {
  RmsNormDesc nd;
  nd.rows = M;
  nd.n = kW;
  nd.group = kHid;
  nd.x = h;
  nd.ldx = kW;
  nd.out = s.normed;
  nd.ldo = kW;
  nd.w = w.norm_w;
  nd.w_len = kW;
  sycl::event e = rmsnorm(q, nd);
  if (ev) ev->push_back(e);
  return hc_kn_mix(q, M, w, s, ls, mixed, inj, ev);
}

}  // namespace crocinfer::model

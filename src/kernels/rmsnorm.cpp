// SPDX-License-Identifier: Apache-2.0
// Zero-centred RMSNorm, see include/crocinfer/rmsnorm.h.
//
// A work-group of 256 lanes covers 2048 elements of the flattened group list; L = min(group / 8, 256)
// lanes share a group, each loading C = group / (8 L) chunks of 16 bytes. The sum of squares is
// reduced through SLM (segmented tree), then every lane scales its own chunks.
#include "crocinfer/rmsnorm.h"

#include "dev_util.h"

namespace crocinfer {
namespace {
constexpr int kWg = 256;
constexpr int kMaxChunks = 4;  // group 8192 -> 4 chunks per lane
}  // namespace

const char* rmsnorm_check(const RmsNormDesc& d) {
  if (d.rows < 1 || d.n < 1 || d.group < 128 || d.group > 8192 || (d.group & (d.group - 1)))
    return "group must be a power of two in [128, 8192]";
  if (d.n % d.group) return "n % group != 0";
  if (d.w_len != d.n && d.w_len != d.group) return "w_len must be n or group";
  if (d.ldx % 8 || d.ldo % 8 || d.ldx < d.n || d.ldo < d.n) return "row strides must be >= n and multiples of 8";
  if (!d.x || !d.out || !d.w) return "null pointer";
  return "";
}

sycl::event rmsnorm(sycl::queue& q, const RmsNormDesc& d) {
  const int L = d.group / 8 < kWg ? d.group / 8 : kWg;
  const int C = d.group / (8 * L);
  const int gpw = kWg / L;  // groups per work-group
  const int gpr = d.n / d.group;
  const long total = static_cast<long>(d.rows) * gpr;
  const long nwg = (total + gpw - 1) / gpw;
  const uint16_t* x = d.x;
  uint16_t* out = d.out;
  const uint16_t* w = d.w;
  const int ldx = d.ldx, ldo = d.ldo, group = d.group, w_len = d.w_len;
  const float eps = d.eps, inv_g = 1.0f / static_cast<float>(d.group);
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int lid = static_cast<int>(it.get_local_id(0));
                      const long g = static_cast<long>(it.get_group(0)) * gpw + lid / L;
                      const bool live = g < total;
                      const long gg = live ? g : total - 1;
                      const long row = gg / gpr;
                      const int k0 = static_cast<int>(gg % gpr) * group + (lid % L) * 8 * C;
                      float v[kMaxChunks][8];
                      float ss = 0.f;
#pragma unroll
                      for (int c = 0; c < kMaxChunks; ++c) {
                        if (c < C) {
                          dev::unpack8(dev::ld16(x + row * ldx + k0 + c * 8), v[c]);
#pragma unroll
                          for (int j = 0; j < 8; ++j) ss += v[c][j] * v[c][j];
                        }
                      }
                      ss = dev::seg_sum(it, &slm[0], ss, L);
                      const float r = sycl::rsqrt(ss * inv_g + eps);
                      if (!live) return;
#pragma unroll
                      for (int c = 0; c < kMaxChunks; ++c) {
                        if (c < C) {
                          const int k = k0 + c * 8;
                          float wv[8], o[8];
                          dev::unpack8(dev::ld16(w + (k % w_len)), wv);
#pragma unroll
                          for (int j = 0; j < 8; ++j) o[j] = (v[c][j] * r) * (1.0f + wv[j]);
                          dev::st16(out + row * ldo + k, dev::pack8(o));
                        }
                      }
                    });
  });
}

}  // namespace crocinfer

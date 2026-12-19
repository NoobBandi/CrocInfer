// SPDX-License-Identifier: Apache-2.0
// Qwen4 vision tower kernels other than the attention (vision_attn.cpp), see include/crocinfer/vision.h.
//
#include "crocinfer/vision.h"

#include "dev_util.h"

namespace crocinfer::vision {
namespace {

using namespace crocinfer::dev;

// Segment containing row p (segments ascending by start, the first at 0).
inline int find_segment(const Segment* segs, int nseg, int p) {
  int lo = 0, hi = nseg - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (segs[mid].start <= p) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// (patch row, patch col) of row p in 2x2 merge-block order.
inline void patch_pos(const Segment& s, int p, int& row, int& col) {
  const int within = p - s.start, w2 = s.w >> 1, blk = within >> 2;
  row = 2 * (blk / w2) + ((within >> 1) & 1);
  col = 2 * (blk % w2) + (within & 1);
}

// get_vision_interpolation_indices_and_weights, bilinear, align_corners = True, one axis
inline void axis_taps(int idx, int size, int& t0, int& t1, float& w0, float& w1) {
  const float src = static_cast<float>(idx) * static_cast<float>(kPosSide - 1) /
                    static_cast<float>(size - 1 > 1 ? size - 1 : 1);
  const float fl = sycl::floor(src);
  const int f = static_cast<int>(fl);
  t0 = f < 0 ? 0 : (f > kPosSide - 1 ? kPosSide - 1 : f);
  t1 = f + 1 < 0 ? 0 : (f + 1 > kPosSide - 1 ? kPosSide - 1 : f + 1);
  const float d = src - fl;
  w0 = sycl::fmax(1.0f - sycl::fabs(d), 0.0f);
  w1 = sycl::fmax(1.0f - sycl::fabs(d - 1.0f), 0.0f);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------

sycl::event layernorm(sycl::queue& q, const uint16_t* x, int M, const uint16_t* gamma, const uint16_t* beta,
                      float eps, uint16_t* out) {
  constexpr int kChunks = kHidden / 128;  // 8 bf16 per lane and chunk, 16 lanes per row
  const size_t rows = (static_cast<size_t>(M) + 7) / 8 * 8;
  return q.parallel_for(sycl::nd_range<1>(rows * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int row = static_cast<int>(it.get_global_id(0) / 16);
    if (row >= M) return;  // uniform over the sub-group
    auto sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const uint16_t* xr = x + static_cast<size_t>(row) * kHidden;
    float v[kChunks * 8];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) unpack8(ld16(xr + (c * 16 + lane) * 8), v + c * 8);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kChunks * 8; ++i) s += v[i];
    const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) * (1.0f / kHidden);
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < kChunks * 8; ++i) {
      const float d = v[i] - mean;
      s2 += d * d;
    }
    const float var = sycl::reduce_over_group(sg, s2, sycl::plus<float>()) * (1.0f / kHidden);
    const float rstd = 1.0f / sycl::sqrt(var + eps);
    uint16_t* orow = out + static_cast<size_t>(row) * kHidden;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int off = (c * 16 + lane) * 8;
      float gv[8], bv[8], y[8];
      unpack8(ld16(gamma + off), gv);
      unpack8(ld16(beta + off), bv);
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = (v[c * 8 + i] - mean) * rstd * gv[i] + bv[i];
      st16(orow + off, pack8(y));
    }
  });
}

sycl::event pos_embed(sycl::queue& q, const Segment* segs, int nseg, int N, const uint16_t* table,
                      uint16_t* out) {
  constexpr int kC = kHidden / 8;
  return q.parallel_for(sycl::range<1>(static_cast<size_t>(N) * kC), [=](sycl::id<1> id) {
    const int p = static_cast<int>(id[0] / kC), c = static_cast<int>(id[0] % kC);
    const Segment s = segs[find_segment(segs, nseg, p)];
    int row, col;
    patch_pos(s, p, row, col);
    int h0, h1, w0, w1;
    float a0, a1, b0, b1;
    axis_taps(row, s.h, h0, h1, a0, a1);
    axis_taps(col, s.w, w0, w1, b0, b1);
    const int idx[4] = {h0 * kPosSide + w0, h0 * kPosSide + w1, h1 * kPosSide + w0, h1 * kPosSide + w1};
    const float wt[4] = {a0 * b0, a0 * b1, a1 * b0, a1 * b1};
    float acc[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      float e[8];
      unpack8(ld16(table + static_cast<size_t>(idx[t]) * kHidden + c * 8), e);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = t == 0 ? e[i] * wt[0] : acc[i] + e[i] * wt[t];
    }
    st16(out + static_cast<size_t>(p) * kHidden + c * 8, pack8(acc));
  });
}

sycl::event rope_table(sycl::queue& q, const Segment* segs, int nseg, int N, const float* tab_cos,
                       const float* tab_sin, int max_pos, float* cos, float* sin) {
  constexpr int kF = 2 * kRopeFreqs;
  return q.parallel_for(sycl::range<1>(static_cast<size_t>(N) * kF), [=](sycl::id<1> id) {
    const int p = static_cast<int>(id[0] / kF), f = static_cast<int>(id[0] % kF);
    const Segment s = segs[find_segment(segs, nseg, p)];
    int row, col;
    patch_pos(s, p, row, col);
    int pos = f < kRopeFreqs ? row : col;
    pos = pos < max_pos ? pos : max_pos - 1;  // the host checks the grid against max_pos
    const int ff = f < kRopeFreqs ? f : f - kRopeFreqs;
    cos[id[0]] = tab_cos[pos * kRopeFreqs + ff];
    sin[id[0]] = tab_sin[pos * kRopeFreqs + ff];
  });
}

sycl::event rope_split(sycl::queue& q, const uint16_t* qkv, int N, const float* cos, const float* sin,
                       uint16_t* qh, uint16_t* kh, uint16_t* vt, int ld) {
  // One work-group per 32 rows and 8 heads. q / k: lanes over (row, head, 4 dim pairs), coalesced along
  // the qkv row; v: staged in SLM, then written as 64-byte rows (32 rows) of the transposed layout.
  constexpr int kHalf = kHeadDim / 2;  // 36
  constexpr int kRows = 32, kHg = 8, kWg = 256;
  constexpr int kCh = kHg * kHeadDim;             // 576 channels of a head group
  constexpr int kRopeTasks = kRows * kHg * (kHalf / 4);  // per part: 2304
  const size_t groups = static_cast<size_t>((N + kRows - 1) / kRows) * (kHeads / kHg);
  return q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint16_t, 1> slm(sycl::range<1>(kRows * kCh), cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int p0 = (g >> 1) * kRows, h0 = (g & 1) * kHg;
      // q and k: rope in fp32, rounded
      for (int t = lid; t < 2 * kRopeTasks; t += kWg) {
        const int part = t / kRopeTasks, r = t % kRopeTasks;
        const int p = p0 + r / (kHg * 9), rem = r % (kHg * 9);
        const int h = h0 + rem / 9, j0 = (rem % 9) * 4;
        if (p >= N) continue;
        const uint16_t* x = qkv + static_cast<size_t>(p) * 3 * kHidden + part * kHidden + h * kHeadDim;
        const sycl::uint2 lo = *reinterpret_cast<const sycl::uint2*>(x + j0);
        const sycl::uint2 hi = *reinterpret_cast<const sycl::uint2*>(x + kHalf + j0);
        const sycl::float4 cv = *reinterpret_cast<const sycl::float4*>(cos + static_cast<size_t>(p) * kHalf + j0);
        const sycl::float4 sv = *reinterpret_cast<const sycl::float4*>(sin + static_cast<size_t>(p) * kHalf + j0);
        const float a[4] = {bf16_lo(lo[0]), bf16_hi(lo[0]), bf16_lo(lo[1]), bf16_hi(lo[1])};
        const float b[4] = {bf16_lo(hi[0]), bf16_hi(hi[0]), bf16_lo(hi[1]), bf16_hi(hi[1])};
        uint32_t ra[4], rb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          // q * cos + rotate_half(q) * sin, rotate_half(q) = (-q[36:], q[:36])
          ra[i] = float_to_bf16(a[i] * cv[i] + (-b[i]) * sv[i]);
          rb[i] = float_to_bf16(b[i] * cv[i] + a[i] * sv[i]);
        }
        uint16_t* o = (part == 0 ? qh : kh) + (static_cast<size_t>(h) * ld + p) * kHeadDim;
        *reinterpret_cast<sycl::uint2*>(o + j0) = sycl::uint2(ra[0] | (ra[1] << 16), ra[2] | (ra[3] << 16));
        *reinterpret_cast<sycl::uint2*>(o + kHalf + j0) = sycl::uint2(rb[0] | (rb[1] << 16), rb[2] | (rb[3] << 16));
      }
      // v -> SLM [row][576]
      for (int t = lid; t < kRows * (kCh / 8); t += kWg) {
        const int r = t / (kCh / 8), c = (t % (kCh / 8)) * 8, p = p0 + r;
        sycl::uint4 v(0u);
        if (p < N) v = ld16(qkv + static_cast<size_t>(p) * 3 * kHidden + 2 * kHidden + h0 * kHeadDim + c);
        *reinterpret_cast<sycl::uint4*>(&slm[r * kCh + c]) = v;
      }
      sycl::group_barrier(it.get_group());
      // vt rows (head, dim): 32 rows x 2 bytes, 16 bytes per lane
      for (int t = lid; t < kCh * 4; t += kWg) {
        const int ch = t >> 2, seg = (t & 3) * 8;
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          w[i] = static_cast<uint32_t>(slm[(seg + 2 * i) * kCh + ch]) | (static_cast<uint32_t>(slm[(seg + 2 * i + 1) * kCh + ch]) << 16);
        const int h = h0 + ch / kHeadDim, d = ch % kHeadDim;
        st16(vt + (static_cast<size_t>(h) * kHeadDim + d) * ld + p0 + seg, sycl::uint4(w[0], w[1], w[2], w[3]));
      }
    });
  });
}

}  // namespace crocinfer::vision

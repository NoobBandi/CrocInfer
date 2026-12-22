// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano vision encoder kernels between the projections: see include/crocinfer/pixtral.h.
#include "crocinfer/pixtral.h"

#include <cmath>
#include <cstring>

namespace crocinfer::pixtral {
namespace {

inline float bf2f(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf(float f) {  // round to nearest even (finite inputs)
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

constexpr int kNormWg = 256, kNormPer = kHidden / kNormWg;  // 8 elements a lane: one 16-byte load

struct PixtralNormKernel {
  const uint16_t* x;
  const uint16_t* w;
  uint16_t* out;
  float eps;
  void operator()(sycl::nd_item<1> it) const {
    const size_t row = it.get_group(0);
    const int l = static_cast<int>(it.get_local_id(0));
    const sycl::vec<uint16_t, 8> v = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(x + row * kHidden + l * kNormPer);
    float f[kNormPer], ss = 0.f;
#pragma unroll
    for (int i = 0; i < kNormPer; ++i) f[i] = bf2f(v[i]), ss += f[i] * f[i];
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / static_cast<float>(kHidden) + eps);
    const sycl::vec<uint16_t, 8> wv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(w + l * kNormPer);
    sycl::vec<uint16_t, 8> o;
#pragma unroll
    for (int i = 0; i < kNormPer; ++i) o[i] = f2bf(bf2f(f2bf(f[i] * inv)) * bf2f(wv[i]));
    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(out + row * kHidden + l * kNormPer) = o;
  }
};

struct PixtralRopeKernel {
  const uint16_t* qkv;
  const float* tab;
  uint16_t *qh, *kh, *vh;
  int gw, G, ld;
  void operator()(sycl::nd_item<1> it) const {
    const int p = static_cast<int>(it.get_local_id(0));  // pair 0..63
    const int g = static_cast<int>(it.get_group(0) % G);
    const int i = static_cast<int>(it.get_group(0) / G);  // row
    const int pos = p < kRopePairs / 2 ? i / gw : i % gw;
    const float c = tab[pos * kRopePairs + p], s = tab[(kMaxSide + pos) * kRopePairs + p];
    const size_t in_row = static_cast<size_t>(i) * 3 * G * kHeadDim;
    const size_t out_at = (static_cast<size_t>(g) * ld + i) * kHeadDim + 2 * p;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(qkv + in_row + g * kHeadDim + 2 * p);
    const size_t part = static_cast<size_t>(G) * kHeadDim / 2;  // uint32 between q, k and v
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint32_t pr = src[t * part];
      const float a = bf2f(static_cast<uint16_t>(pr & 0xFFFFu)), b = bf2f(static_cast<uint16_t>(pr >> 16));
      const uint32_t o = static_cast<uint32_t>(f2bf(a * c - b * s)) | static_cast<uint32_t>(f2bf(a * s + b * c)) << 16;
      *reinterpret_cast<uint32_t*>((t == 0 ? qh : kh) + out_at) = o;
    }
    *reinterpret_cast<uint32_t*>(vh + out_at) = src[2 * part];
  }
};

struct PixtralSiluMulKernel {
  const uint16_t *g, *u;
  uint16_t* a;
  int n, ld;
  void operator()(sycl::item<2> it) const {
    const size_t at = it.get_id(0) * ld + it.get_id(1);
    const float x = bf2f(g[at]);
    a[at] = f2bf(x / (1.f + sycl::exp(-x)) * bf2f(u[at]));
  }
};

struct PixtralMergeKernel {
  const uint16_t* x;
  uint16_t* out;
  int gw;
  void operator()(sycl::item<2> it) const {
    const int r = static_cast<int>(it.get_id(0)), d = static_cast<int>(it.get_id(1));
    const int bw = gw / 2, bi = r / bw, bj = r % bw;
    sycl::vec<uint16_t, 4> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = x[(static_cast<size_t>(2 * bi + k / 2) * gw + 2 * bj + k % 2) * kHidden + d];
    *reinterpret_cast<sycl::vec<uint16_t, 4>*>(out + static_cast<size_t>(r) * kMergeIn + d * 4) = o;
  }
};

}  // namespace

sycl::event rmsnorm(sycl::queue& q, const uint16_t* x, int M, const uint16_t* w, float eps, uint16_t* out) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kNormWg, kNormWg), PixtralNormKernel{x, w, out, eps});
}

void rope_table(float theta, float* tab) {
  float f[kRopePairs];
  for (int i = 0; i < kRopePairs; ++i)
    f[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
  for (int pos = 0; pos < kMaxSide; ++pos)
    for (int p = 0; p < kRopePairs; ++p) {
      const float fr = p < kRopePairs / 2 ? f[2 * p] : f[2 * (p - kRopePairs / 2) + 1];
      const float ang = static_cast<float>(pos) * fr;
      tab[pos * kRopePairs + p] = static_cast<float>(std::cos(static_cast<double>(ang)));
      tab[(kMaxSide + pos) * kRopePairs + p] = static_cast<float>(std::sin(static_cast<double>(ang)));
    }
}

sycl::event rope_split(sycl::queue& q, const uint16_t* qkv, int N, int gw, int G, const float* tab, uint16_t* qh,
                       uint16_t* kh, uint16_t* vh, int ld) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * G * kRopePairs, kRopePairs),
                        PixtralRopeKernel{qkv, tab, qh, kh, vh, gw, G, ld});
}

sycl::event silu_mul(sycl::queue& q, const uint16_t* g, const uint16_t* u, int M, int n, int ld, uint16_t* a) {
  return q.parallel_for(sycl::range<2>(M, n), PixtralSiluMulKernel{g, u, a, n, ld});
}

sycl::event merge(sycl::queue& q, const uint16_t* x, int gh, int gw, uint16_t* out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(gh / 2) * (gw / 2), kHidden), PixtralMergeKernel{x, out, gw});
}

}  // namespace crocinfer::pixtral

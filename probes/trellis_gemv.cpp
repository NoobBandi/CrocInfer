// SPDX-License-Identifier: Apache-2.0
// probe_trellis_gemv: mul1 trellis GEMV (M=1) with the multiply-accumulate on DPAS. One ESIMD thread = 16
// output rows; each SIMD16 op decodes the same weight index of all 16 rows. Tile = 256 consecutive k of
// one row, a tail-biting ring of 16*K halfwords (MSB-first). Layout: [row/16][tile][halfword 16K][16 rows]
// uint16. A weight's 16-bit window always lies inside (H[i-1] << 16 | H[i]), so it costs one shift;
// dp4a(state * 0x83DCD12D, 0x01010101, 0x6400) is the fp16 value 1024 + bytesum, fed to DPAS as is;
// y = (acc - 1534 * sum(x)) / 147.7 afterwards.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using half = sycl::half;

static inline float cb_host(uint32_t s) {
  uint32_t p = s * 0x83DCD12Du;
  int b = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
  return (b - 510) / 147.7f;
}

template <int K>
struct TrellisXmx {
  const uint16_t* w;
  const half* x;
  float* y;
  int tiles;
  float xsum;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int NH = 16 * K;  // halfwords per row per tile
    const int blk = it.get_global_linear_id();
    const uint16_t* p = w + (size_t)blk * tiles * NH * 16;
    esimd::simd<float, 16> acc = 0.f;
    for (int t = 0; t < tiles; ++t) {
      esimd::simd<uint16_t, NH * 16> H;
#pragma unroll
      for (int c = 0; c < NH * 16 / 128; ++c)
        H.template select<128, 1>(c * 128) =
            esimd::block_load<uint16_t, 128>(p + ((size_t)t * NH * 16 + c * 128), esimd::overaligned_tag<16>{});
      esimd::simd<half, 256> xt = esimd::block_load<half, 256>(x + t * 256, esimd::overaligned_tag<16>{});
#pragma unroll
      for (int st = 0; st < 16; ++st) {  // 16 DPAS steps of 16 weights
        esimd::simd<uint32_t, 128> B;
        auto B16 = B.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
          const int j = st * 16 + jj;
          const int e = (j + 1) * K;           // window = ring bits [e-16, e)
          const int i = (e - 1) / 16;          // halfword holding bit e-1
          const int sh = 16 * (i + 1) - e;     // bits after the window in H[i]
          esimd::simd<uint32_t, 16> hi = H.template select<16, 1>(((i + NH - 1) % NH) * 16);
          esimd::simd<uint32_t, 16> lo = H.template select<16, 1>(i * 16);
          esimd::simd<uint32_t, 16> pair = (hi << 16) | lo;
          esimd::simd<uint16_t, 16> s = pair >> sh;
          esimd::simd<uint32_t, 16> pr = esimd::simd<uint32_t, 16>(s) * 0x83DCD12Du;
          esimd::simd<uint32_t, 16> v = esimd::dp4a<uint32_t, uint32_t, uint32_t, uint32_t, 16>(
              esimd::simd<uint32_t, 16>(0x6400u), pr, esimd::simd<uint32_t, 16>(0x01010101u));
          // B dword (r, n) = {k = 2r, 2r + 1} of row n: halfword 2 * (r * 16 + n) + (jj & 1)
          B16.template select<16, 2>((jj >> 1) * 32 + (jj & 1)) = v;
        }
        esimd::simd<half, 16> A = xt.template select<16, 1>(st * 16);
        acc = xmx::dpas<8, 1, float, float, half, half>(acc, B.template bit_cast_view<half>().read(), A);
      }
    }
    esimd::simd<float, 16> out = (acc - 1534.f * xsum) * (1.f / 147.7f);
    esimd::block_store<float, 16>(y + blk * 16, out);
  }
};

template <int K>
void run(sycl::queue& q, int rows, int cols) {
  const int tiles = cols / 256, NH = 16 * K;
  const size_t hw = (size_t)rows * tiles * NH;
  std::mt19937 rng(K);
  std::vector<uint16_t> nat(hw), il(hw);
  for (auto& v : nat) v = rng() & 0xFFFF;
  for (int r = 0; r < rows; ++r)
    for (int t = 0; t < tiles; ++t)
      for (int i = 0; i < NH; ++i)
        il[(((size_t)(r / 16) * tiles + t) * NH + i) * 16 + r % 16] = nat[((size_t)r * tiles + t) * NH + i];
  std::vector<half> x(cols);
  std::normal_distribution<float> nd;
  double xs = 0;
  for (auto& v : x) v = (half)nd(rng), xs += (float)v;
  auto* dw = sycl::malloc_device<uint16_t>(hw, q);
  auto* dx = sycl::malloc_device<half>(cols, q);
  auto* dy = sycl::malloc_device<float>(rows, q);
  q.memcpy(dw, il.data(), hw * 2).wait();
  q.memcpy(dx, x.data(), cols * 2).wait();
  TrellisXmx<K> k{dw, dx, dy, tiles, (float)xs};
  auto launch = [&] { return q.parallel_for(sycl::nd_range<1>(rows / 16, 8), k); };
  launch().wait();
  std::vector<float> y(rows);
  q.memcpy(y.data(), dy, rows * 4).wait();
  double maxrel = 0;
  for (int r = 0; r < rows; r += rows / 7 + 1) {
    double ref = 0, mag = 0;
    for (int t = 0; t < tiles; ++t) {
      const uint16_t* ring = &nat[((size_t)r * tiles + t) * NH];
      auto bit = [&](int b) { b = (b % (256 * K) + 256 * K) % (256 * K); return (ring[b / 16] >> (15 - b % 16)) & 1u; };
      for (int i = 0; i < 256; ++i) {
        uint32_t s = 0;
        for (int b = (i + 1) * K - 16; b < (i + 1) * K; ++b) s = (s << 1) | bit(b);
        const double v = cb_host(s) * (float)x[t * 256 + i];
        ref += v, mag += std::fabs(v);
      }
    }
    maxrel = std::max(maxrel, std::fabs(ref - y[r]) / mag);
  }
  const int iters = 50;
  for (int i = 0; i < 5; ++i) launch();
  q.wait();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) launch();
  q.wait();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
  std::printf("xmx K=%d  %d x %d  %.1f MB  %.1f us  %.0f GB/s  %.0f G weights/s  check %.1e\n", K, rows, cols,
              hw * 2 / 1e6, s * 1e6, hw * 2.0 / s / 1e9, (double)rows * cols / s / 1e9, maxrel);
  sycl::free(dw, q), sycl::free(dx, q), sycl::free(dy, q);
}

int main() {
  sycl::queue q{sycl::gpu_selector_v};
  const int rows = 65536, cols = 4096;
  run<2>(q, rows, cols);
  run<3>(q, rows, cols);
  run<4>(q, rows, cols);
}

// SPDX-License-Identifier: Apache-2.0
// Correctness (CPU fp64 reference) and timing of b70::gemv_mx8 on the NemoChonk Nano per-rank MXFP8
// shapes.
//
//   test_gemv_mx8 [iters]      (MX8_CFG=<rs><ksw>, e.g. 22, forces a config)

#include "b70/gemv_mx8.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

float e4m3(uint8_t b) {
  int s = b >> 7, ex = (b >> 3) & 15, m = b & 7;
  float v = ex == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + m / 8.0f, ex - 7);
  return s ? -v : v;
}
float bf16f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t fbf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  struct Shape { const char* name; int N, K; };
  const Shape shapes[] = {{"mqa qkv", 2560, 3072}, {"mqa wo", 3072, 2048}, {"idx wq", 512, 3072}, {"shared w1", 2048, 3072},
                          {"shared w2", 3072, 2048}, {"dense w1", 6144, 3072}, {"dense w2", 3072, 6144}, {"mtp linear", 3072, 3072}};
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::mt19937 g(3);
  bool ok = true;
  for (const auto& sh : shapes) {
    const int N = sh.N, K = sh.K;
    std::vector<uint8_t> w(static_cast<size_t>(N) * K), s(static_cast<size_t>(N) * K / 32);
    for (auto& b : w) {
      do b = static_cast<uint8_t>(g()); while ((b & 0x7F) == 0x7F);
    }
    std::uniform_int_distribution<int> sd(110, 120);
    for (auto& b : s) b = static_cast<uint8_t>(sd(g));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(static_cast<size_t>(8) * K);
    for (auto& v : x) v = fbf16(nd(g));
    auto* dw = sycl::malloc_device<uint8_t>(w.size(), q);
    auto* ds = sycl::malloc_device<uint8_t>(s.size(), q);
    auto* dx = sycl::malloc_device<uint16_t>(x.size(), q);
    auto* dy = sycl::malloc_device<float>(static_cast<size_t>(8) * N, q);
    q.memcpy(dw, w.data(), w.size());
    q.memcpy(ds, s.data(), s.size());
    q.memcpy(dx, x.data(), x.size() * 2).wait();
    for (int M : {1, 2, 4, 8}) {
      b70::GemvMx8 d;
      d.M = M, d.K = K, d.N = N, d.x = dx, d.ldx = K, d.w = dw, d.s = ds, d.y = dy, d.ldy = N;
      auto cfg = b70::gemv_mx8_choose(d);
      if (const char* e = std::getenv("MX8_CFG")) cfg = {e[0] - '0', e[1] - '0'};
      if (!b70::gemv_mx8_supported(d, cfg)) {
        std::printf("%s M=%d: unsupported\n", sh.name, M);
        ok = false;
        continue;
      }
      b70::gemv_mx8(q, d).wait();
      std::vector<float> y(static_cast<size_t>(M) * N);
      q.memcpy(y.data(), dy, y.size() * 4).wait();
      double num = 0, den = 0;
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; n += 7) {
          double acc = 0;
          for (int k = 0; k < K; ++k)
            acc += static_cast<double>(e4m3(w[static_cast<size_t>(n) * K + k])) * std::ldexp(1.0, s[static_cast<size_t>(n) * (K / 32) + k / 32] - 127) *
                   bf16f(x[static_cast<size_t>(m) * K + k]);
          const double dd = y[static_cast<size_t>(m) * N + n] - acc;
          num += dd * dd, den += acc * acc;
        }
      const double rel = std::sqrt(num / den);
      for (int i = 0; i < 10; ++i) b70::gemv_mx8(q, d);
      q.wait();
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) b70::gemv_mx8(q, d);
      q.wait();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
      const double bytes = static_cast<double>(N) * K * (1.0 + 1.0 / 32);
      std::printf("%-10s %5d x %5d M=%d: rel %.2e, %6.1f us, %4.0f GB/s\n", sh.name, N, K, M, rel, us, bytes / us / 1e3);
      ok = ok && rel < 1e-5;
    }
    {  // prefill helper: dequant-transpose to bf16 KN, bit-exact vs the CPU decode
      auto* kn = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * K, q);
      b70::mx8_to_kn_bf16(q, dw, ds, N, K, kn, N).wait();
      std::vector<uint16_t> h(static_cast<size_t>(N) * K);
      q.memcpy(h.data(), kn, h.size() * 2).wait();
      size_t bad = 0;
      for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
          const float want = e4m3(w[static_cast<size_t>(n) * K + k]) * std::ldexp(1.0f, s[static_cast<size_t>(n) * (K / 32) + k / 32] - 127);
          bad += fbf16(want) != h[static_cast<size_t>(k) * N + n];
        }
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i) b70::mx8_to_kn_bf16(q, dw, ds, N, K, kn, N);
      q.wait();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
      std::printf("%-10s dequant to KN bf16: %zu mismatches, %.1f us (%.0f GB/s moved)\n", sh.name, bad, us,
                  static_cast<double>(N) * K * 3.03 / us / 1e3);
      ok = ok && bad == 0;
      sycl::free(kn, q);
    }
    sycl::free(dw, q), sycl::free(ds, q), sycl::free(dx, q), sycl::free(dy, q);
  }
  std::printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

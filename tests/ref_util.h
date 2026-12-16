// SPDX-License-Identifier: Apache-2.0
// Host-side helpers for the layer-kernel tests: bf16 emulation, random data, the CPU reference
// RMSNorm, error statistics and device timing from profiling events.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace ref {

inline float bf(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t tobf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float r(float v) { return bf(tobf(v)); }  // round through bf16
inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float e4m3(uint8_t b) {
  int s = b >> 7, ex = (b >> 3) & 15, m = b & 7;
  float v = ex == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + m / 8.0f, ex - 7);
  return s ? -v : v;
}

inline std::vector<uint16_t> rand_bf16(std::mt19937& g, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = tobf(u(g));
  return v;
}
inline std::vector<uint16_t> randn_bf16(std::mt19937& g, size_t n, float sd) {
  std::normal_distribution<float> u(0.f, sd);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = tobf(u(g));
  return v;
}
inline std::vector<float> to_f(const std::vector<uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = bf(v[i]);
  return o;
}

// HF zero-centred RMSNorm on one group: out = bf16((x * rsqrt(mean(x^2) + eps)) * (1 + w)).
inline void rmsnorm_group(const float* x, const float* w, float* out, int n, float eps = 1e-6f) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float rr = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = r((x[i] * rr) * (1.0f + w[i]));
}

// Error of a bf16 device result against a reference already rounded to bf16 at the same place.
struct Err {
  double max_abs = 0, max_rel = 0, sum2 = 0, ref2 = 0;
  long n = 0, ulp_gt1 = 0;
  void add(float got, float want) {
    const double d = std::fabs(static_cast<double>(got) - want);
    max_abs = std::max(max_abs, d);
    const double scale = std::max(std::fabs(static_cast<double>(want)), 1e-3);
    max_rel = std::max(max_rel, d / scale);
    sum2 += d * d;
    ref2 += static_cast<double>(want) * want;
    ++n;
    // bf16 ulp of the reference value
    const double ulp = std::ldexp(1.0, std::max(std::ilogb(std::max(std::fabs(want), 1e-30f)), -126) - 7);
    if (d > ulp * 1.01) ++ulp_gt1;
  }
  double rel_rms() const { return ref2 > 0 ? std::sqrt(sum2 / ref2) : std::sqrt(sum2); }
  void print(const char* name) const {
    std::printf("  %-28s max_abs %.3g  max_rel %.3g  rel_rms %.3g  >1ulp %ld/%ld\n", name, max_abs, max_rel, rel_rms(),
                ulp_gt1, n);
  }
};

inline double ev_us(const sycl::event& e) {
  return (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
          e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
}

// Device time of `enqueue` (which appends every kernel event of one call to its vector): per-kernel
// medians over iters (robust against clock ramps and a neighbour on the card), their sum, and the
// median first-start-to-last-end span.
struct Timing {
  double kernels_us = 0, span_us = 0;
  std::vector<double> per_kernel;  // medians
};
inline double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
inline Timing time_it(sycl::queue& q, int iters, const std::function<void(std::vector<sycl::event>&)>& enqueue) {
  // warm up for ~100 ms so the clocks have ramped
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 5 || std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(100); ++i) {
    std::vector<sycl::event> w;
    enqueue(w);
    if (i % 16 == 15) q.wait();
  }
  q.wait();
  std::vector<std::vector<sycl::event>> evs(iters);
  for (int i = 0; i < iters; ++i) enqueue(evs[i]);
  q.wait();
  Timing t;
  const size_t nk = evs.empty() ? 0 : evs[0].size();
  std::vector<double> span;
  for (size_t k = 0; k < nk; ++k) {
    std::vector<double> v;
    for (auto& e : evs) v.push_back(ev_us(e[k]));
    t.per_kernel.push_back(median(v));
    t.kernels_us += t.per_kernel.back();
  }
  for (auto& v : evs)
    if (!v.empty())
      span.push_back((v.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
                      v.front().get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
  t.span_us = median(span);
  return t;
}

inline sycl::queue make_queue() {
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  return q;
}

template <typename T>
T* to_dev(sycl::queue& q, const std::vector<T>& v) {
  T* p = sycl::malloc_device<T>(std::max<size_t>(v.size(), 1), q);
  if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  return p;
}
template <typename T>
std::vector<T> from_dev(sycl::queue& q, const T* p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}

}  // namespace ref

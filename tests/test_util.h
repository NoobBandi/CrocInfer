// SPDX-License-Identifier: Apache-2.0
// Small helpers shared by the kernel tests: bf16 conversion, raw case files, device timing.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tu {

inline float bf(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t tobf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float rbf(float v) { return bf(tobf(v)); }

// Reads a raw little-endian file of exactly n elements; exits with a message otherwise.
template <class T>
std::vector<T> read_file(const std::string& path, size_t n) {
  std::vector<T> v(n);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  const size_t got = std::fread(v.data(), sizeof(T), n, f);
  const bool extra = std::fgetc(f) != EOF;
  std::fclose(f);
  if (got != n || extra) {
    std::fprintf(stderr, "%s: expected %zu elements of %zu bytes\n", path.c_str(), n, sizeof(T));
    std::exit(2);
  }
  return v;
}

template <class T>
T* upload(sycl::queue& q, const std::vector<T>& v) {
  T* d = sycl::malloc_device<T>(std::max<size_t>(v.size(), 1), q);
  q.memcpy(d, v.data(), v.size() * sizeof(T)).wait();
  return d;
}
template <class T>
std::vector<T> download(sycl::queue& q, const T* d, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), d, n * sizeof(T)).wait();
  return v;
}

inline double event_us(const sycl::event& e) {
  return (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
          e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
}

// Max abs error and the count of elements outside atol + rtol * |ref|.
struct Cmp {
  double max_abs = 0, max_rel = 0;
  size_t bad = 0, n = 0;
  void add(double got, double ref, double atol, double rtol) {
    const double d = std::abs(got - ref);
    max_abs = std::max(max_abs, d);
    if (std::abs(ref) > 1e-3) max_rel = std::max(max_rel, d / std::abs(ref));
    if (!(d <= atol + rtol * std::abs(ref))) ++bad;
    ++n;
  }
  bool ok() const { return bad == 0; }
  void print(const char* what) const {
    std::printf("  %-22s max abs %.3g  max rel %.3g  bad %zu / %zu  %s\n", what, max_abs, max_rel, bad, n,
                ok() ? "OK" : "FAIL");
  }
};

inline double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

// Keeps the GPU busy for ~ms so the clock ramps up before timing (bounded spin).
inline void warm_up(sycl::queue& q, int ms = 300) {
  namespace sx = sycl::ext::oneapi::experimental;
  const uint64_t ticks = static_cast<uint64_t>(ms) * 2800000ull / 20;
  for (int r = 0; r < 20; ++r)
    q.parallel_for(sycl::nd_range<1>(32 * 128, 128), [=](sycl::nd_item<1>) {
      const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
      while (sx::clock<sx::clock_scope::sub_group>() - t0 < ticks) {
      }
    });
  q.wait();
}

}  // namespace tu

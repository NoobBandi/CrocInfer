// SPDX-License-Identifier: Apache-2.0
// hello_esimd: smallest possible toolchain probe for the b70-engine build image.
//
// Runs one ordinary SYCL kernel and one ESIMD kernel on the selected GPU and
// checks both results on the host. Exit code 0 means the compiler, the AOT
// backend (ocloc/IGC) and the Level Zero runtime all work together.
//
// Build (AOT for Battlemage G31 / Arc Pro B70):
//   icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg-g31" -O3 \
//        hello_esimd.cpp -o hello_esimd
// Run on one card:
//   ONEAPI_DEVICE_SELECTOR=level_zero:1 ./hello_esimd

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <cstdio>
#include <cstdlib>

namespace esimd = sycl::ext::intel::esimd;

int main() {
  constexpr size_t N = 1 << 16;  // elements
  constexpr int VL = 16;         // floats per ESIMD work-item (one 64-byte block)
  static_assert(N % VL == 0, "N must be a multiple of VL");

  sycl::queue q{sycl::gpu_selector_v};
  auto dev = q.get_device();
  std::printf("device : %s\n", dev.get_info<sycl::info::device::name>().c_str());
  std::printf("driver : %s\n", dev.get_info<sycl::info::device::driver_version>().c_str());
  std::printf("backend: %s\n",
              dev.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "other");

  float *a = sycl::malloc_shared<float>(N, q);
  float *b = sycl::malloc_shared<float>(N, q);
  float *c = sycl::malloc_shared<float>(N, q);  // SYCL kernel output
  float *d = sycl::malloc_shared<float>(N, q);  // ESIMD kernel output
  if (!a || !b || !c || !d) {
    std::fprintf(stderr, "USM allocation failed\n");
    return 2;
  }
  for (size_t i = 0; i < N; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = static_cast<float>(2 * i + 1);
    c[i] = d[i] = -1.0f;
  }

  // 1) Ordinary SYCL kernel: c = a + b
  q.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> i) { c[i] = a[i] + b[i]; }).wait();

  // 2) ESIMD kernel: d = a + b, 16 floats per work-item via block load/store
  q.parallel_for(sycl::range<1>{N / VL}, [=](sycl::id<1> i) SYCL_ESIMD_KERNEL {
     const size_t off = i[0] * VL;
     esimd::simd<float, VL> va = esimd::block_load<float, VL>(a + off);
     esimd::simd<float, VL> vb = esimd::block_load<float, VL>(b + off);
     esimd::block_store<float, VL>(d + off, va + vb);
   }).wait();

  size_t bad_sycl = 0, bad_esimd = 0;
  for (size_t i = 0; i < N; ++i) {
    const float want = static_cast<float>(3 * i + 1);
    bad_sycl += (c[i] != want);
    bad_esimd += (d[i] != want);
  }
  std::printf("sycl  kernel: %s (%zu/%zu mismatches)\n", bad_sycl ? "FAIL" : "OK", bad_sycl, N);
  std::printf("esimd kernel: %s (%zu/%zu mismatches)\n", bad_esimd ? "FAIL" : "OK", bad_esimd, N);

  sycl::free(a, q);
  sycl::free(b, q);
  sycl::free(c, q);
  sycl::free(d, q);
  return (bad_sycl || bad_esimd) ? 1 : 0;
}

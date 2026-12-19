// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM (include/crocinfer/gemm.h) against a CPU reference (bf16 x, e4m3 x column scale or bf16 W,
// fp64 sums), on the model's KN projection shapes; then timing.
//   test_gemm [check|time [M]]
#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "crocinfer/gemm.h"
#include "crocinfer/linear.h"
#include "test_util.h"

using namespace tu;

namespace {

float e4m3(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b & 0x80) ? -v : v;
}

struct Shape {
  const char* name;
  int K, N;
  bool fp8;
};

const Shape kShapes[] = {
    {"gdn proj_in qkv|z", 2048, 6144, true}, {"gdn proj_in a|b", 2048, 32, false},
    {"attn proj_in", 2048, 5248, true},      {"proj_out", 2048, 2048, true},
    {"hc down", 8192, 256, true},            {"hc up", 256, 8192, true},
    {"router|sgate", 2048, 272, false},      {"shared gate|up", 2048, 512, true},
    {"shared down", 256, 2048, true},        {"bf16 wide", 2048, 1024, false},
};

struct Data {
  std::vector<uint16_t> x;
  std::vector<uint8_t> w8;
  std::vector<uint16_t> w16;
  std::vector<float> sc;
};

Data make(const Shape& s, int M, std::mt19937& g) {
  Data d;
  std::normal_distribution<float> nd(0.f, 1.f);
  d.x.resize(static_cast<size_t>(M) * s.K);
  for (auto& v : d.x) v = tobf(nd(g));
  if (s.fp8) {
    d.w8.resize(static_cast<size_t>(s.K) * s.N);
    std::uniform_int_distribution<int> ub(0, 255);
    for (auto& v : d.w8) {
      int b;
      do b = ub(g);
      while ((b & 0x7F) == 0x7F);  // no NaN
      v = static_cast<uint8_t>(b);
    }
    d.sc.resize(s.N);
    std::uniform_real_distribution<float> us(0.001f, 0.01f);
    for (auto& v : d.sc) v = us(g);
  } else {
    d.w16.resize(static_cast<size_t>(s.K) * s.N);
    for (auto& v : d.w16) v = tobf(nd(g) * 0.05f);
  }
  return d;
}

int check(sycl::queue& q) {
  std::mt19937 g(5);
  bool ok = true;
  for (const int M : {9, 40, 100, 512}) {
    for (const auto& s : kShapes) {
      Data d = make(s, M, g);
      uint16_t* x = upload(q, d.x);
      void* w = s.fp8 ? static_cast<void*>(upload(q, d.w8)) : static_cast<void*>(upload(q, d.w16));
      float* sc = s.fp8 ? upload(q, d.sc) : nullptr;
      float* outf = sycl::malloc_device<float>(static_cast<size_t>(M) * s.N, q);
      uint16_t* outb = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * s.N, q);
      crocinfer::gemm::Desc de;
      de.M = M, de.K = s.K, de.N = s.N, de.x = x, de.ldx = s.K, de.w = w, de.scale = sc, de.ldo = s.N;
      de.ws = sycl::malloc_device(crocinfer::gemm::workspace_bytes(M, s.K), q);
      de.out = outf, de.out_mode = crocinfer::gemm::kF32;
      crocinfer::gemm::run(q, de).wait();
      de.out = outb, de.out_mode = crocinfer::gemm::kBf16;
      crocinfer::gemm::run(q, de).wait();
      const auto gf = download(q, outf, static_cast<size_t>(M) * s.N);
      const auto gb = download(q, outb, static_cast<size_t>(M) * s.N);
      // reference on a subset of rows (all columns)
      Cmp cf, cb;
      std::vector<double> wcol(s.K);
      for (int n = 0; n < s.N; ++n) {
        for (int k = 0; k < s.K; ++k)
          wcol[k] = s.fp8 ? static_cast<double>(e4m3(d.w8[static_cast<size_t>(k) * s.N + n])) * d.sc[n]
                          : bf(d.w16[static_cast<size_t>(k) * s.N + n]);
        for (int m = 0; m < M; m += (M > 64 ? 7 : 1)) {
          double ref = 0, mag = 0;
          for (int k = 0; k < s.K; ++k) {
            const double t = bf(d.x[static_cast<size_t>(m) * s.K + k]) * wcol[k];
            ref += t;
            mag += std::abs(t);
          }
          const size_t i = static_cast<size_t>(m) * s.N + n;
          cf.add(gf[i], ref, 1e-5 * mag + 1e-6, 1e-5);
          cb.add(bf(gb[i]), ref, 1e-5 * mag + 1e-6, 1.0 / 128);
        }
      }
      const bool good = cf.ok() && cb.ok();
      ok &= good;
      std::printf("M %4d  %-18s K %5d N %5d %s: f32 max rel %.2g (bad %zu), bf16 bad %zu  %s\n", M, s.name, s.K, s.N,
                  s.fp8 ? "fp8 " : "bf16", cf.max_rel, cf.bad, cb.bad, good ? "OK" : "FAIL");
      sycl::free(x, q), sycl::free(w, q), sycl::free(outf, q), sycl::free(outb, q), sycl::free(de.ws, q);
      if (sc) sycl::free(sc, q);
    }
  }
  // linear() at M > 8 with N < 16: the per-row reduction (HC inject, 8192 -> 4)
  for (const bool fp8 : {false, true}) {
    const Shape s{"skinny", 8192, 4, fp8};
    const int M = 300;
    Data d = make(s, M, g);
    uint16_t* x = upload(q, d.x);
    void* w = fp8 ? static_cast<void*>(upload(q, d.w8)) : static_cast<void*>(upload(q, d.w16));
    float* sc = fp8 ? upload(q, d.sc) : nullptr;
    float* out = sycl::malloc_device<float>(static_cast<size_t>(M) * 260, q);
    crocinfer::Linear l;
    l.K = s.K, l.N = s.N, l.w = w, l.scale = sc;
    crocinfer::linear(q, l, M, x, s.K, out + 256, 260, crocinfer::LinOut::F32, crocinfer::LinScratch{}).wait();
    const auto got = download(q, out, static_cast<size_t>(M) * 260);
    Cmp c;
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < s.N; ++n) {
        double ref = 0, mag = 0;
        for (int k = 0; k < s.K; ++k) {
          const double wv = fp8 ? static_cast<double>(e4m3(d.w8[static_cast<size_t>(k) * s.N + n])) * d.sc[n]
                                : bf(d.w16[static_cast<size_t>(k) * s.N + n]);
          const double t = bf(d.x[static_cast<size_t>(m) * s.K + k]) * wv;
          ref += t, mag += std::abs(t);
        }
        c.add(got[static_cast<size_t>(m) * 260 + 256 + n], ref, 1e-5 * mag + 1e-6, 1e-5);
      }
    ok &= c.ok();
    std::printf("linear M %d K 8192 N 4 %s (row reduction): max rel %.2g bad %zu  %s\n", M, fp8 ? "fp8 " : "bf16",
                c.max_rel, c.bad, c.ok() ? "OK" : "FAIL");
    sycl::free(x, q), sycl::free(w, q), sycl::free(out, q);
    if (sc) sycl::free(sc, q);
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}

int timing(sycl::queue& q, int M) {
  std::mt19937 g(6);
  warm_up(q);
  for (const auto& s : kShapes) {
    Data d = make(s, M, g);
    uint16_t* x = upload(q, d.x);
    void* w = s.fp8 ? static_cast<void*>(upload(q, d.w8)) : static_cast<void*>(upload(q, d.w16));
    float* sc = s.fp8 ? upload(q, d.sc) : nullptr;
    uint16_t* out = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * s.N, q);
    crocinfer::gemm::Desc de;
    de.M = M, de.K = s.K, de.N = s.N, de.x = x, de.ldx = s.K, de.w = w, de.scale = sc, de.ldo = s.N, de.out = out;
    de.ws = sycl::malloc_device(crocinfer::gemm::workspace_bytes(M, s.K), q);
    std::vector<double> us;
    for (int r = 0; r < 20; ++r) {
      // whole call: the FP8 pre-pass and the GEMM
      const auto t0 = std::chrono::steady_clock::now();
      crocinfer::gemm::run(q, de).wait();
      us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    q.wait();
    const double t = median(us);
    const double flops = 2.0 * M * s.K * s.N;
    const double bytes = static_cast<double>(s.K) * s.N * (s.fp8 ? 1 : 2) + 2.0 * M * (s.K + s.N);
    std::printf("M %4d  %-18s K %5d N %5d %s: %8.1f us  %6.1f TFLOPS  %6.1f GB/s\n", M, s.name, s.K, s.N,
                s.fp8 ? "fp8 " : "bf16", t, flops / t * 1e-6, bytes / t * 1e-3);
    sycl::free(x, q), sycl::free(w, q), sycl::free(out, q), sycl::free(de.ws, q);
    if (sc) sycl::free(sc, q);
  }
  {  // the skinny path (HC inject: K 8192, N 4, BF16, fp32 out)
    const Shape s{"hc inject (skinny)", 8192, 4, false};
    Data d = make(s, M, g);
    uint16_t* x = upload(q, d.x);
    uint16_t* w = upload(q, d.w16);
    float* out = sycl::malloc_device<float>(static_cast<size_t>(M) * 4, q);
    crocinfer::Linear l;
    l.K = s.K, l.N = s.N, l.w = w;
    std::vector<double> us;
    for (int r = 0; r < 20; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      crocinfer::linear(q, l, M, x, s.K, out, 4, crocinfer::LinOut::F32, crocinfer::LinScratch{}).wait();
      us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    const double t = median(us);
    std::printf("M %4d  %-18s K %5d N %5d bf16: %8.1f us  %6.1f GB/s\n", M, s.name, s.K, s.N, t,
                2.0 * M * s.K / t * 1e-3);
    sycl::free(x, q), sycl::free(w, q), sycl::free(out, q);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  if (mode == "time") return timing(q, argc > 2 ? std::atoi(argv[2]) : 512);
  return check(q);
}

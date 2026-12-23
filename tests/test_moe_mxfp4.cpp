// SPDX-License-Identifier: Apache-2.0
// Correctness (against a CPU reference with the same rounding points) and device timing of
// crocinfer::moe_mxfp4_decode. Shapes default to NemoChonk Nano per card at TP=2: E=512, K=768 (latent),
// I=2048 (half of 4096), top-10. With "qwen4": SwiGLU experts at Qwen4-35B-A3B's shape per card at TP=2
// (E=256, K=2048, I=256, top-8; "qwen4-1" one card, I=512), bf16 output with a gated add.
//
//   test_moe_mxfp4 [M] [iters] [nano|qwen4|qwen4-1]

#include "crocinfer/moe_mxfp4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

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
float rbf16(float f) { return bf16f(fbf16(f)); }
float fp4(int n) {
  static const float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (n & 8) ? -v[n & 7] : v[n & 7];
}
float e8m0(uint8_t s) { return s == 0 ? 0.f : std::ldexp(1.0f, static_cast<int>(s) - 127); }
// element c of an MXFP4 row (bytes w, scales sc)
float elem(const uint8_t* w, const uint8_t* sc, int c) {
  const uint8_t b = w[c / 2];
  return fp4(c % 2 ? b >> 4 : b & 15) * e8m0(sc[c / 32]);
}

}  // namespace

int main(int argc, char** argv) {
  const int M = argc > 1 ? std::atoi(argv[1]) : 1;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  const std::string kind = argc > 3 ? argv[3] : "nano";
  crocinfer::MoeMxfp4Shape s{M, 768, 2048, 512, 10, 16.0f};
  if (kind != "nano") s = {M, 2048, kind == "qwen4-1" ? 512 : 256, 256, 8, 16.0f, true};
  const bool sw = s.swiglu;
  const int W1R = sw ? 2 * s.I : s.I;  // W1 rows per expert
  if (!crocinfer::moe_mxfp4_supported(s)) {
    std::printf("shape not supported\n");
    return 1;
  }
  const int K = s.K, I = s.I, E = s.E, T = s.topk, R = M * T;
  std::mt19937 g(7);
  const size_t w1b = static_cast<size_t>(E) * W1R * K / 2, w2b = static_cast<size_t>(E) * K * I / 2;
  std::vector<uint8_t> w1(w1b), w2(w2b), s1(static_cast<size_t>(E) * W1R * K / 32), s2(static_cast<size_t>(E) * K * I / 32);
  for (auto& b : w1) b = static_cast<uint8_t>(g());
  for (auto& b : w2) b = static_cast<uint8_t>(g());
  std::uniform_int_distribution<int> sd(118, 123);
  for (auto& b : s1) b = static_cast<uint8_t>(sd(g));
  for (auto& b : s2) b = static_cast<uint8_t>(sd(g));
  for (size_t i = 0; i < s1.size(); i += 997) s1[i] = 0;  // a few all-zero blocks
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = fbf16(nd(g));
  std::vector<float> add(static_cast<size_t>(M) * K), adds(M);
  for (auto& v : add) v = nd(g);
  for (auto& v : adds) v = std::uniform_real_distribution<float>(0.f, 1.f)(g);
  std::vector<int32_t> ids(R);
  std::vector<float> tw(R);
  for (int m = 0; m < M; ++m) {
    std::vector<int> pool(E);
    for (int e = 0; e < E; ++e) pool[e] = e;
    std::shuffle(pool.begin(), pool.end(), g);
    float sum = 0;
    for (int t = 0; t < T; ++t) ids[m * T + t] = pool[t], tw[m * T + t] = std::uniform_real_distribution<float>(0.1f, 1.f)(g), sum += tw[m * T + t];
    for (int t = 0; t < T; ++t) tw[m * T + t] *= 3.16f / sum;
  }

  // CPU reference
  std::vector<double> ref(static_cast<size_t>(M) * K, 0.0);
  for (int r = 0; r < R; ++r) {
    const int tok = r / T, e = ids[r];
    std::vector<float> h(I);
    auto dot1 = [&](size_t row) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += static_cast<double>(elem(&w1[row * K / 2], &s1[row * K / 32], k)) * bf16f(x[tok * K + k]);
      return acc;
    };
    for (int n = 0; n < I; ++n) {
      const size_t row = static_cast<size_t>(e) * W1R + n;
      const double acc = dot1(row);
      if (sw) {
        const float gv = static_cast<float>(acc), uv = static_cast<float>(dot1(row + I));
        h[n] = rbf16(gv / (1.0f + std::exp(-gv)) * uv);
        continue;
      }
      const float a0 = rbf16(static_cast<float>(acc));
      const float c = rbf16(16.0f * std::tanh(a0 / 16.0f));
      const float rl = c > 0 ? c : 0;
      h[n] = rbf16(rl * rl);
    }
    for (int j = 0; j < K; ++j) {
      const size_t row = static_cast<size_t>(e) * K + j;
      double acc = 0;
      for (int n = 0; n < I; ++n) acc += static_cast<double>(elem(&w2[row * I / 2], &s2[row * I / 32], n)) * h[n];
      ref[tok * K + j] += tw[r] * acc;
    }
  }

  sycl::queue q{sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
  auto* dw1 = sycl::malloc_device<uint8_t>(w1.size(), q);
  auto* dw2 = sycl::malloc_device<uint8_t>(w2.size(), q);
  auto* ds1 = sycl::malloc_device<uint8_t>(s1.size(), q);
  auto* ds2 = sycl::malloc_device<uint8_t>(s2.size(), q);
  auto* dx = sycl::malloc_device<uint16_t>(x.size(), q);
  auto* dids = sycl::malloc_device<int32_t>(R, q);
  auto* dtw = sycl::malloc_device<float>(R, q);
  auto* dout = sycl::malloc_device<float>(static_cast<size_t>(M) * K, q);
  auto* dout16 = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * K, q);
  auto* dadd = sycl::malloc_device<float>(add.size(), q);
  auto* dadds = sycl::malloc_device<float>(M, q);
  q.memcpy(dadd, add.data(), add.size() * 4);
  q.memcpy(dadds, adds.data(), M * 4);
  auto* ws = reinterpret_cast<float*>(sycl::malloc_device<uint8_t>(crocinfer::moe_mxfp4_workspace_bytes(s), q));
  q.memcpy(dw1, w1.data(), w1.size());
  q.memcpy(dw2, w2.data(), w2.size());
  q.memcpy(ds1, s1.data(), s1.size());
  q.memcpy(ds2, s2.data(), s2.size());
  q.memcpy(dx, x.data(), x.size() * 2);
  q.memcpy(dids, ids.data(), R * 4);
  q.memcpy(dtw, tw.data(), R * 4).wait();
  crocinfer::MoeMxfp4Args a{dout, dx, dw1, ds1, dw2, ds2, dtw, dids, ws};
  if (sw) {  // Qwen4's call: bf16 output with the gated shared expert added
    a.out_bf16 = dout16, a.add = dadd, a.add_scale = dadds;
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) ref[m * K + k] += static_cast<double>(add[m * K + k]) * adds[m];
  }
  crocinfer::moe_mxfp4_decode(q, s, a).wait();
  std::vector<float> got(static_cast<size_t>(M) * K);
  if (sw) {
    std::vector<uint16_t> g16(got.size());
    q.memcpy(g16.data(), dout16, g16.size() * 2).wait();
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16f(g16[i]);
  } else {
    q.memcpy(got.data(), dout, got.size() * 4).wait();
  }
  double num = 0, den = 0, maxd = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - ref[i];
    num += d * d, den += ref[i] * ref[i], maxd = std::max(maxd, std::fabs(d));
  }
  const double rel = std::sqrt(num / std::max(den, 1e-30));
  std::printf("M=%d: rel_rms %.3e, max abs diff %.3e (ref rms %.3e)\n", M, rel, maxd, std::sqrt(den / got.size()));

  // timing: routing over all 512 experts, new ids per iteration so L2 does not hold them
  std::vector<int32_t> all_ids(static_cast<size_t>(iters) * R);
  for (auto& v : all_ids) v = static_cast<int32_t>(g() % E);
  auto* dall = sycl::malloc_device<int32_t>(all_ids.size(), q);
  q.memcpy(dall, all_ids.data(), all_ids.size() * 4).wait();
  for (int i = 0; i < 10; ++i) crocinfer::moe_mxfp4_decode(q, s, a);
  q.wait();
  std::vector<std::vector<sycl::event>> evs(iters);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    crocinfer::MoeMxfp4Args ai = a;
    ai.topk_ids = dall + static_cast<size_t>(i) * R;
    crocinfer::moe_mxfp4_decode(q, s, ai, &evs[i]);
  }
  q.wait();
  double kt[3] = {0, 0, 0};
  for (auto& ev : evs)
    for (int k = 0; k < 3; ++k)
      kt[k] += (ev[k].get_profiling_info<sycl::info::event_profiling::command_end>() -
                ev[k].get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3 / iters;
  std::printf("M=%d: up %.1f us, down %.1f us, sum %.1f us\n", M, kt[0], kt[1], kt[2]);
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
  const double bytes = static_cast<double>(R) * (static_cast<double>(W1R + I) * K / 2 + static_cast<double>(W1R + I) * K / 32);
  std::printf("M=%d: %.1f us per call, %.0f GB/s of expert weights (%.1f MB)\n", M, us, bytes / us / 1e3, bytes / 1e6);
  const bool ok = rel < (sw ? 4e-3 : 2e-3);  // bf16 output: its rounding
  std::printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

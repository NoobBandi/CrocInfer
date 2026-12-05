// SPDX-License-Identifier: Apache-2.0
// Correctness (against a CPU fp32 reference) and device timing of b70::moe_decode.
// Shapes default to Qwen4-35B-A3B per card at TP=2: E=256, K=H=2048, N2=512, top-8.
//
//   test_moe_decode [M] [iters] [xscale 0|1]

#include "b70/moe_decode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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
uint8_t rand_e4m3(std::mt19937& g) {
  for (;;) {
    uint8_t b = static_cast<uint8_t>(g());
    if ((b & 0x7F) != 0x7F) return b;  // skip NaN encodings
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int M = argc > 1 ? std::atoi(argv[1]) : 1;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  const bool use_xs = argc > 3 ? std::atoi(argv[3]) != 0 : true;
  b70::MoeDecodeShape s{M, 2048, 512, 2048, 256, 8};
  if (!b70::moe_decode_supported(s)) {
    std::printf("shape not supported\n");
    return 1;
  }
  const int K = s.K, N2 = s.N2, H = s.H, E = s.E, T = s.topk, I = N2 / 2;

  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::mt19937 g(1234);
  std::uniform_real_distribution<float> uni(0.5f, 1.5f);
  std::vector<uint8_t> w13(static_cast<size_t>(E) * K * N2), w2(static_cast<size_t>(E) * I * H);
  for (auto& b : w13) b = rand_e4m3(g);
  for (auto& b : w2) b = rand_e4m3(g);
  // scales chosen so values stay O(1): random e4m3 spans +-448
  std::vector<float> s13(static_cast<size_t>(E) * (K / 128) * (N2 / 128)), s2(static_cast<size_t>(E) * (I / 128) * (H / 128));
  for (auto& v : s13) v = uni(g) * 1e-3f;
  for (auto& v : s2) v = uni(g) * 1e-3f;

  // activations: fp8 + per-128 scale, or bf16
  std::vector<uint8_t> x8(static_cast<size_t>(M) * K);
  std::vector<float> xsc(static_cast<size_t>(M) * (K / 128));
  std::vector<uint16_t> x16(static_cast<size_t>(M) * K);
  for (auto& b : x8) b = rand_e4m3(g);
  for (auto& v : xsc) v = uni(g) * 4e-3f;
  for (int t = 0; t < M; ++t)
    for (int k = 0; k < K; ++k) x16[t * K + k] = fbf16(e4m3(x8[t * K + k]) * xsc[t * (K / 128) + k / 128]);

  // one set of routing decisions per iteration so the weights are not all L2 resident
  const int sets = std::max(iters, 1);
  std::vector<int32_t> ids(static_cast<size_t>(sets) * M * T);
  std::vector<float> wts(static_cast<size_t>(sets) * M * T);
  std::vector<int> perm(E);
  for (int si = 0; si < sets; ++si)
    for (int t = 0; t < M; ++t) {
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), g);
      float z = 0.f;
      for (int j = 0; j < T; ++j) {
        ids[(static_cast<size_t>(si) * M + t) * T + j] = perm[j];
        float w = std::exp(uni(g));
        wts[(static_cast<size_t>(si) * M + t) * T + j] = w;
        z += w;
      }
      for (int j = 0; j < T; ++j) wts[(static_cast<size_t>(si) * M + t) * T + j] /= z;
    }

  auto* d_w13 = sycl::malloc_device<uint8_t>(w13.size(), q);
  auto* d_w2 = sycl::malloc_device<uint8_t>(w2.size(), q);
  auto* d_s13 = sycl::malloc_device<float>(s13.size(), q);
  auto* d_s2 = sycl::malloc_device<float>(s2.size(), q);
  auto* d_x8 = sycl::malloc_device<uint8_t>(x8.size(), q);
  auto* d_xs = sycl::malloc_device<float>(xsc.size(), q);
  auto* d_x16 = sycl::malloc_device<uint16_t>(x16.size(), q);
  auto* d_ids = sycl::malloc_device<int32_t>(ids.size(), q);
  auto* d_wts = sycl::malloc_device<float>(wts.size(), q);
  auto* d_out = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * H, q);
  auto* d_ws = static_cast<float*>(sycl::malloc_device(b70::moe_decode_workspace_bytes(s), q));
  if (!d_w13 || !d_w2 || !d_ws) {
    std::printf("device allocation failed\n");
    return 1;
  }
  q.memcpy(d_w13, w13.data(), w13.size());
  q.memcpy(d_w2, w2.data(), w2.size());
  q.memcpy(d_s13, s13.data(), s13.size() * 4);
  q.memcpy(d_s2, s2.data(), s2.size() * 4);
  q.memcpy(d_x8, x8.data(), x8.size());
  q.memcpy(d_xs, xsc.data(), xsc.size() * 4);
  q.memcpy(d_x16, x16.data(), x16.size() * 2);
  q.memcpy(d_ids, ids.data(), ids.size() * 4);
  q.memcpy(d_wts, wts.data(), wts.size() * 4);
  q.wait();

  auto args_for = [&](int si) {
    b70::MoeDecodeArgs a{};
    a.out = d_out;
    a.x = use_xs ? static_cast<const void*>(d_x8) : static_cast<const void*>(d_x16);
    a.x_scale = use_xs ? d_xs : nullptr;
    a.w13 = d_w13;
    a.s13 = d_s13;
    a.w2 = d_w2;
    a.s2 = d_s2;
    a.topk_w = d_wts + static_cast<size_t>(si) * M * T;
    a.topk_ids = d_ids + static_cast<size_t>(si) * M * T;
    a.workspace = d_ws;
    return a;
  };

  // correctness on set 0
  b70::moe_decode(q, s, args_for(0)).wait();
  std::vector<uint16_t> out(static_cast<size_t>(M) * H);
  q.memcpy(out.data(), d_out, out.size() * 2).wait();
  double num = 0, den = 0;
  for (int t = 0; t < M; ++t) {
    std::vector<double> ref(H, 0.0);
    for (int j = 0; j < T; ++j) {
      const int e = ids[t * T + j];
      const float rw = wts[t * T + j];
      std::vector<double> gu(N2, 0.0);
      for (int k = 0; k < K; ++k) {
        const double xv = use_xs ? static_cast<double>(e4m3(x8[t * K + k])) * xsc[t * (K / 128) + k / 128]
                                 : static_cast<double>(bf16f(x16[t * K + k]));
        const uint8_t* wr = &w13[(static_cast<size_t>(e) * K + k) * N2];
        const float* sr = &s13[(static_cast<size_t>(e) * (K / 128) + k / 128) * (N2 / 128)];
        for (int n = 0; n < N2; ++n) gu[n] += xv * e4m3(wr[n]) * sr[n / 128];
      }
      for (int i = 0; i < I; ++i) {
        const double gg = gu[i], uu = gu[I + i];
        const float av = bf16f(fbf16(static_cast<float>(gg / (1.0 + std::exp(-gg)) * uu)));
        const uint8_t* wr = &w2[(static_cast<size_t>(e) * I + i) * H];
        const float* sr = &s2[(static_cast<size_t>(e) * (I / 128) + i / 128) * (H / 128)];
        for (int n = 0; n < H; ++n) ref[n] += static_cast<double>(rw) * av * e4m3(wr[n]) * sr[n / 128];
      }
    }
    for (int n = 0; n < H; ++n) {
      const double d = bf16f(out[t * H + n]) - ref[n];
      num += d * d;
      den += ref[n] * ref[n];
    }
  }
  const double rel = std::sqrt(num / den);
  std::printf("M=%d xscale=%d rel err %.5f %s\n", M, use_xs, rel, rel < 1e-2 ? "OK" : "FAIL");

  // timing: per-kernel device time from profiling events, different routing every iteration
  for (int w = 0; w < 10; ++w) b70::moe_decode(q, s, args_for(w % sets));
  q.wait();
  std::vector<sycl::event> evs(static_cast<size_t>(iters) * 3);
  for (int i = 0; i < iters; ++i) b70::moe_decode(q, s, args_for(i % sets), &evs[static_cast<size_t>(i) * 3]);
  q.wait();
  double tk[3] = {0, 0, 0};
  for (int i = 0; i < iters; ++i)
    for (int k = 0; k < 3; ++k) {
      auto& e = evs[static_cast<size_t>(i) * 3 + k];
      tk[k] += (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
    }
  const double first = evs[0].get_profiling_info<sycl::info::event_profiling::command_start>();
  const double last = evs.back().get_profiling_info<sycl::info::event_profiling::command_end>();
  for (double& v : tk) v /= iters;
  const double bytes = static_cast<double>(M) * T * (static_cast<double>(K) * N2 + static_cast<double>(I) * H);
  const double sum = tk[0] + tk[1] + tk[2];
  std::printf("M=%d gate_up %.1f us  down %.1f us  sum %.1f us  -> kernels %.1f us (%.0f GB/s weights, upper bound by distinct experts)  wall/iter %.1f us\n",
              M, tk[0], tk[1], tk[2], sum, bytes / (sum * 1e3), (last - first) * 1e-3 / iters);
  return rel < 1e-2 ? 0 : 2;
}

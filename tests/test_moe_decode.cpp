// SPDX-License-Identifier: Apache-2.0
// Correctness (against a CPU fp32 reference) and device timing of crocinfer::moe_decode.
// Shapes default to Qwen4-35B-A3B per card at TP=2: E=256, K=H=2048, N2=512, top-8.
//
//   test_moe_decode [M] [iters] [xscale 0|1]

#include "crocinfer/moe_decode.h"

#include <algorithm>
#include <chrono>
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
  // experts on the device (routing draws from all of them; expert e holds the data of e % 256): a
  // large count spreads the weights like a whole model's (40 layers x 402 MB per card)
  const int E_dev = argc > 4 ? std::atoi(argv[4]) : 256;
  crocinfer::MoeDecodeShape s{M, 2048, 512, 2048, E_dev, 8};
  if (!crocinfer::moe_decode_supported(s)) {
    std::printf("shape not supported\n");
    return 1;
  }
  const int K = s.K, N2 = s.N2, H = s.H, E = 256, T = s.topk, I = N2 / 2;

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
      perm.resize(E_dev);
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

  const size_t rep_n = static_cast<size_t>(E_dev) / E;
  auto* d_w13 = sycl::malloc_device<uint8_t>(w13.size() * rep_n, q);
  auto* d_w2 = sycl::malloc_device<uint8_t>(w2.size() * rep_n, q);
  auto* d_s13 = sycl::malloc_device<float>(s13.size() * rep_n, q);
  auto* d_s2 = sycl::malloc_device<float>(s2.size() * rep_n, q);
  auto* d_x8 = sycl::malloc_device<uint8_t>(x8.size(), q);
  auto* d_xs = sycl::malloc_device<float>(xsc.size(), q);
  auto* d_x16 = sycl::malloc_device<uint16_t>(x16.size(), q);
  auto* d_ids = sycl::malloc_device<int32_t>(ids.size(), q);
  auto* d_wts = sycl::malloc_device<float>(wts.size(), q);
  auto* d_out = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * H, q);
  auto* d_ws = static_cast<float*>(sycl::malloc_device(crocinfer::moe_decode_workspace_bytes(s), q));
  if (!d_w13 || !d_w2 || !d_ws) {
    std::printf("device allocation failed\n");
    return 1;
  }
  for (size_t c = 0; c < rep_n; ++c) {
    q.memcpy(d_w13 + c * w13.size(), w13.data(), w13.size());
    q.memcpy(d_w2 + c * w2.size(), w2.data(), w2.size());
    q.memcpy(d_s13 + c * s13.size(), s13.data(), s13.size() * 4);
    q.memcpy(d_s2 + c * s2.size(), s2.data(), s2.size() * 4);
    q.wait();
  }
  q.memcpy(d_x8, x8.data(), x8.size());
  q.memcpy(d_xs, xsc.data(), xsc.size() * 4);
  q.memcpy(d_x16, x16.data(), x16.size() * 2);
  q.memcpy(d_ids, ids.data(), ids.size() * 4);
  q.memcpy(d_wts, wts.data(), wts.size() * 4);
  q.wait();

  auto args_for = [&](int si) {
    crocinfer::MoeDecodeArgs a{};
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
  crocinfer::moe_decode(q, s, args_for(0)).wait();
  std::vector<uint16_t> out(static_cast<size_t>(M) * H);
  q.memcpy(out.data(), d_out, out.size() * 2).wait();
  double num = 0, den = 0;
  for (int t = 0; t < M; ++t) {
    std::vector<double> ref(H, 0.0);
    for (int j = 0; j < T; ++j) {
      const int e = ids[t * T + j] % E;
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
  std::printf("M=%d xscale=%d experts %d rel err %.5f %s\n", M, use_xs, E_dev, rel, rel < 1e-2 ? "OK" : "FAIL");

  // Graph wall time per call with L2 flushed before every call (as in a decode step, where the
  // other 39 layers run in between); the flushes are timed alone and subtracted.
  {
    namespace syclex = sycl::ext::oneapi::experimental;
    const size_t fl_n = (size_t(256) << 20) / 16;
    auto* fl = sycl::malloc_device<sycl::uint4>(fl_n, q);
    auto* sink = sycl::malloc_device<uint32_t>(1, q);
    q.memset(fl, 0, fl_n * 16).wait();
    auto flush = [&] {
      q.parallel_for(sycl::range<1>(fl_n), [=](sycl::id<1> i) {
        const sycl::uint4 v = fl[i];
        if (v[0] == 0x12345u) sink[0] = v[1];
      });
    };
    const int n = std::min(iters, 40);
    auto replay = [&](bool with_moe) {
      syclex::command_graph<syclex::graph_state::modifiable> gr(q.get_context(), q.get_device());
      gr.begin_recording(q);
      for (int i = 0; i < n; ++i) {
        flush();
        if (with_moe) crocinfer::moe_decode(q, s, args_for(i % sets));
      }
      gr.end_recording(q);
      auto ex = gr.finalize();
      q.ext_oneapi_graph(ex).wait();
      double best = 1e30;
      for (int t = 0; t < 5; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        q.ext_oneapi_graph(ex).wait();
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
      }
      return best / n;
    };
    const double base = replay(false), with = replay(true);
    std::printf("M=%d cold (L2 flushed) graph wall %.1f us per call\n", M, with - base);
    sycl::free(fl, q);
    sycl::free(sink, q);
  }

  // timing: per-kernel device time from profiling events, different routing every iteration
  for (int w = 0; w < 10; ++w) crocinfer::moe_decode(q, s, args_for(w % sets));
  q.wait();
  std::vector<sycl::event> evs(static_cast<size_t>(iters) * 3);
  for (int i = 0; i < iters; ++i) crocinfer::moe_decode(q, s, args_for(i % sets), &evs[static_cast<size_t>(i) * 3]);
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

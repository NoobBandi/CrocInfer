// SPDX-License-Identifier: Apache-2.0
// crocinfer::moe_mxfp4_prefill against crocinfer::moe_mxfp4_decode (M = 1..8) and a CPU reference with the same
// rounding points (sampled tokens at every M), determinism and chunk invariance, then timing with
// uniform and skewed routing. Shapes: NemoChonk Nano per card at TP=2 (E=512, K=768, I=2048, top-10).
//
// Two input sets: "exact" (x on a coarse grid, W1 scales 2^-3..2^0) makes every W1 dot product exact in
// fp32 in any order, so h is identical to decode's and only the down projection's summation order can
// differ; "random" (x ~ N(0, 1), scales 2^-9..2^-4) shows the bf16 rounding points flipping with the
// summation order, as decode does against the CPU.
//
//   test_moe_mxfp4_prefill [iters]

#include "crocinfer/moe_mxfp4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

constexpr int K = 768, I = 2048, E = 512, T = 10;

struct Weights {
  std::vector<uint8_t> w1, w2, s1, s2;
};

struct Routing {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> tw;
};

// top-10 distinct experts per token, weights summing to 3.16; skew: even tokens take 6 of their 10 from
// the 16 hot experts 0..15
Routing make_routing(int M, bool exact_x, bool skew, std::mt19937& g) {
  Routing r;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> grid(-16, 16);
  r.x.resize(static_cast<size_t>(M) * K);
  for (auto& v : r.x) v = fbf16(exact_x ? grid(g) / 8.0f : nd(g));
  r.ids.resize(static_cast<size_t>(M) * T);
  r.tw.resize(static_cast<size_t>(M) * T);
  std::vector<int> pool(E);
  for (int m = 0; m < M; ++m) {
    for (int e = 0; e < E; ++e) pool[e] = e;
    if (skew && m % 2 == 0) {
      std::shuffle(pool.begin(), pool.begin() + 16, g);
      std::shuffle(pool.begin() + 16, pool.end(), g);
      for (int j = 0; j < 4; ++j) std::swap(pool[6 + j], pool[16 + j]);
    } else {
      std::shuffle(pool.begin(), pool.end(), g);
    }
    float sum = 0;
    for (int t = 0; t < T; ++t) {
      r.ids[m * T + t] = pool[t];
      sum += r.tw[m * T + t] = std::uniform_real_distribution<float>(0.1f, 1.f)(g);
    }
    for (int t = 0; t < T; ++t) r.tw[m * T + t] *= 3.16f / sum;
  }
  return r;
}

// CPU reference for one token (double accumulation, decode's rounding points with std::tanh)
void ref_token(const Weights& W, const uint8_t* s1, const Routing& r, int m, double* out) {
  static float lut[256][2];
  static bool init = false;
  if (!init) {
    for (int b = 0; b < 256; ++b) lut[b][0] = fp4(b & 15), lut[b][1] = fp4(b >> 4);
    init = true;
  }
  std::vector<float> xf(K), h(I);
  for (int k = 0; k < K; ++k) xf[k] = bf16f(r.x[static_cast<size_t>(m) * K + k]);
  for (int j = 0; j < K; ++j) out[j] = 0;
  for (int t = 0; t < T; ++t) {
    const int e = r.ids[m * T + t];
    for (int n = 0; n < I; ++n) {
      const size_t row = static_cast<size_t>(e) * I + n;
      const uint8_t* w = &W.w1[row * K / 2];
      double acc = 0;
      for (int kb = 0; kb < K / 32; ++kb) {
        double blk = 0;
        for (int i = 0; i < 16; ++i) {
          const uint8_t b = w[kb * 16 + i];
          blk += static_cast<double>(lut[b][0]) * xf[kb * 32 + 2 * i] + static_cast<double>(lut[b][1]) * xf[kb * 32 + 2 * i + 1];
        }
        acc += blk * e8m0(s1[row * K / 32 + kb]);
      }
      const float a0 = rbf16(static_cast<float>(acc));
      const float c = rbf16(16.0f * std::tanh(a0 / 16.0f));
      const float rl = c > 0 ? c : 0;
      h[n] = rbf16(rl * rl);
    }
    for (int j = 0; j < K; ++j) {
      const size_t row = static_cast<size_t>(e) * K + j;
      const uint8_t* w = &W.w2[row * I / 2];
      double acc = 0;
      for (int nb = 0; nb < I / 32; ++nb) {
        double blk = 0;
        for (int i = 0; i < 16; ++i) {
          const uint8_t b = w[nb * 16 + i];
          blk += static_cast<double>(lut[b][0]) * h[nb * 32 + 2 * i] + static_cast<double>(lut[b][1]) * h[nb * 32 + 2 * i + 1];
        }
        acc += blk * e8m0(W.s2[row * I / 32 + nb]);
      }
      out[j] += r.tw[m * T + t] * acc;
    }
  }
}

struct Diff {
  double rel = 0, maxd = 0;
};
template <typename A, typename B>
Diff diff(const A* got, const B* ref, size_t n) {
  double num = 0, den = 0, maxd = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += d * d, den += static_cast<double>(ref[i]) * ref[i], maxd = std::max(maxd, std::fabs(d));
  }
  return {std::sqrt(num / std::max(den, 1e-30)), maxd};
}

struct Dev {
  sycl::queue q{sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  uint8_t *w1 = nullptr, *w2 = nullptr, *s1 = nullptr, *s1x = nullptr, *s2 = nullptr;
  uint8_t* ws = nullptr;
  size_t ws_bytes = 0;
  uint8_t* ws_dec = nullptr;

  void ensure_ws(size_t b) {
    if (b <= ws_bytes) return;
    if (ws) sycl::free(ws, q);
    ws = sycl::malloc_device<uint8_t>(b, q);
    ws_bytes = b;
  }
};

struct Run {
  std::vector<float> out;
  double us = 0;
};

Run run_prefill(Dev& d, const Routing& r, int M, bool exact, int chunk, int iters = 0) {
  crocinfer::MoeMxfp4Shape s{M, K, I, E, T, 16.0f};
  d.ensure_ws(crocinfer::moe_mxfp4_prefill_workspace_bytes(s, chunk));
  auto* dx = sycl::malloc_device<uint16_t>(r.x.size(), d.q);
  auto* dids = sycl::malloc_device<int32_t>(r.ids.size(), d.q);
  auto* dtw = sycl::malloc_device<float>(r.tw.size(), d.q);
  auto* dout = sycl::malloc_device<float>(static_cast<size_t>(M) * K, d.q);
  d.q.memcpy(dx, r.x.data(), r.x.size() * 2);
  d.q.memcpy(dids, r.ids.data(), r.ids.size() * 4);
  d.q.memcpy(dtw, r.tw.data(), r.tw.size() * 4);
  d.q.memset(dout, 0xFF, static_cast<size_t>(M) * K * 4).wait();  // NaN: every element must be written
  crocinfer::MoeMxfp4Args a{dout, dx, d.w1, exact ? d.s1x : d.s1, d.w2, d.s2, dtw, dids, reinterpret_cast<float*>(d.ws)};
  crocinfer::moe_mxfp4_prefill(d.q, s, a, chunk).wait();
  Run res;
  res.out.resize(static_cast<size_t>(M) * K);
  d.q.memcpy(res.out.data(), dout, res.out.size() * 4).wait();
  if (iters > 0) {
    for (int i = 0; i < 2; ++i) crocinfer::moe_mxfp4_prefill(d.q, s, a, chunk);
    d.q.wait();
    std::vector<std::vector<sycl::event>> evs(iters);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) crocinfer::moe_mxfp4_prefill(d.q, s, a, chunk, &evs[i]);
    d.q.wait();
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    // per-kernel device time (summed over launches of the same position in the sequence)
    const size_t nk = evs[0].size();
    std::vector<double> kt(nk, 0.0);
    double dev = 0;
    for (auto& ev : evs) {
      for (size_t k = 0; k < nk; ++k)
        kt[k] += (ev[k].get_profiling_info<sycl::info::event_profiling::command_end>() -
                  ev[k].get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3 / iters;
      dev += (ev.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
              ev.front().get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3 / iters;
    }
    res.us = dev;
    // kernels: lut, then per pass hist, scan, scatter (the plan), gather, up, down, sum
    double plan = 0, gat = 0, up = 0, dn = 0, sum = 0;
    for (size_t k = 1; k < nk; ++k) {
      switch ((k - 1) % 7) {
        case 0: case 1: case 2: plan += kt[k]; break;
        case 3: gat += kt[k]; break;
        case 4: up += kt[k]; break;
        case 5: dn += kt[k]; break;
        default: sum += kt[k]; break;
      }
    }
    std::printf("    device %.0f us (wall %.0f): lut %.0f plan %.0f gather %.0f up %.0f down %.0f sum %.0f\n", dev, wall,
                kt[0], plan, gat, up, dn, sum);
  }
  sycl::free(dx, d.q);
  sycl::free(dids, d.q);
  sycl::free(dtw, d.q);
  sycl::free(dout, d.q);
  return res;
}

std::vector<float> run_decode(Dev& d, const Routing& r, int M, bool exact) {
  crocinfer::MoeMxfp4Shape s{M, K, I, E, T, 16.0f};
  if (!d.ws_dec) d.ws_dec = sycl::malloc_device<uint8_t>(crocinfer::moe_mxfp4_workspace_bytes({8, K, I, E, T, 16.0f}), d.q);
  auto* dx = sycl::malloc_device<uint16_t>(r.x.size(), d.q);
  auto* dids = sycl::malloc_device<int32_t>(r.ids.size(), d.q);
  auto* dtw = sycl::malloc_device<float>(r.tw.size(), d.q);
  auto* dout = sycl::malloc_device<float>(static_cast<size_t>(M) * K, d.q);
  d.q.memcpy(dx, r.x.data(), static_cast<size_t>(M) * K * 2);
  d.q.memcpy(dids, r.ids.data(), static_cast<size_t>(M) * T * 4);
  d.q.memcpy(dtw, r.tw.data(), static_cast<size_t>(M) * T * 4).wait();
  crocinfer::MoeMxfp4Args a{dout, dx, d.w1, exact ? d.s1x : d.s1, d.w2, d.s2, dtw, dids, reinterpret_cast<float*>(d.ws_dec)};
  crocinfer::moe_mxfp4_decode(d.q, s, a).wait();
  std::vector<float> out(static_cast<size_t>(M) * K);
  d.q.memcpy(out.data(), dout, out.size() * 4).wait();
  sycl::free(dx, d.q);
  sycl::free(dids, d.q);
  sycl::free(dtw, d.q);
  sycl::free(dout, d.q);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 10;
  bool ok = true;
  std::mt19937 g(7);
  std::mt19937_64 g64(11);
  Weights W;
  W.w1.resize(static_cast<size_t>(E) * I * K / 2);
  W.w2.resize(static_cast<size_t>(E) * K * I / 2);
  W.s1.resize(static_cast<size_t>(E) * I * K / 32);
  W.s2.resize(static_cast<size_t>(E) * K * I / 32);
  for (auto* v : {&W.w1, &W.w2})
    for (size_t i = 0; i < v->size(); i += 8) {
      const uint64_t r = g64();
      std::memcpy(v->data() + i, &r, 8);
    }
  std::uniform_int_distribution<int> sd(118, 123), sdx(124, 127);
  for (auto& b : W.s1) b = static_cast<uint8_t>(sd(g));
  for (auto& b : W.s2) b = static_cast<uint8_t>(sd(g));
  std::vector<uint8_t> s1x(W.s1.size());
  for (auto& b : s1x) b = static_cast<uint8_t>(sdx(g));
  for (size_t i = 0; i < W.s1.size(); i += 997) W.s1[i] = 0, s1x[i] = 0;  // a few all-zero blocks
  for (size_t i = 0; i < W.s2.size(); i += 1009) W.s2[i] = 0;

  Dev d;
  if (!crocinfer::moe_mxfp4_prefill_supported({1, K, I, E, T, 16.0f})) {
    std::printf("shape not supported\n");
    return 1;
  }
  d.w1 = sycl::malloc_device<uint8_t>(W.w1.size(), d.q);
  d.w2 = sycl::malloc_device<uint8_t>(W.w2.size(), d.q);
  d.s1 = sycl::malloc_device<uint8_t>(W.s1.size(), d.q);
  d.s1x = sycl::malloc_device<uint8_t>(s1x.size(), d.q);
  d.s2 = sycl::malloc_device<uint8_t>(W.s2.size(), d.q);
  d.q.memcpy(d.w1, W.w1.data(), W.w1.size());
  d.q.memcpy(d.w2, W.w2.data(), W.w2.size());
  d.q.memcpy(d.s1, W.s1.data(), W.s1.size());
  d.q.memcpy(d.s1x, s1x.data(), s1x.size());
  d.q.memcpy(d.s2, W.s2.data(), W.s2.size()).wait();

  // 1. against decode, M = 1..8, both input sets
  for (int exact = 1; exact >= 0; --exact) {
    const Routing r = make_routing(8, exact, false, g);
    double worst = 0;
    bool same_rows = true;
    const Run full = run_prefill(d, r, 8, exact, 0);
    for (int M = 1; M <= 8; ++M) {
      const std::vector<float> dec = run_decode(d, r, M, exact);
      const Run pf = run_prefill(d, r, M, exact, 0);
      const Diff df = diff(pf.out.data(), dec.data(), dec.size());
      worst = std::max(worst, df.rel);
      same_rows &= std::memcmp(pf.out.data(), full.out.data(), pf.out.size() * 4) == 0;
      std::printf("%s M=%d: prefill vs decode rel_rms %.3e max abs %.3e\n", exact ? "exact " : "random", M, df.rel, df.maxd);
    }
    std::printf("%s: rows of M=1..7 bit identical to the same rows of M=8: %s\n", exact ? "exact " : "random", same_rows ? "yes" : "NO");
    ok &= same_rows && worst < (exact ? 2e-6 : 2e-3);
  }

  // 2. against the CPU reference on sampled tokens, determinism, chunk invariance
  for (int M : {1, 37, 256, 1024, 4096}) {
    for (int skew = 0; skew <= (M >= 256 ? 1 : 0); ++skew) {
      const Routing r = make_routing(M, false, skew, g);
      const Run a = run_prefill(d, r, M, false, 0);
      const Run b = run_prefill(d, r, M, false, 0);
      const bool det = std::memcmp(a.out.data(), b.out.data(), a.out.size() * 4) == 0;
      bool chunk_ok = true;
      if (M >= 256) {
        const Run c = run_prefill(d, r, M, false, 96);
        chunk_ok = std::memcmp(a.out.data(), c.out.data(), a.out.size() * 4) == 0;
      }
      const int ns = std::min(M, 12);
      std::vector<double> ref(static_cast<size_t>(ns) * K);
      std::vector<float> got(static_cast<size_t>(ns) * K);
      for (int i = 0; i < ns; ++i) {
        const int m = static_cast<int>((static_cast<long>(i) * (M - 1)) / std::max(ns - 1, 1));
        ref_token(W, W.s1.data(), r, m, &ref[static_cast<size_t>(i) * K]);
        std::memcpy(&got[static_cast<size_t>(i) * K], &a.out[static_cast<size_t>(m) * K], K * 4);
      }
      const Diff df = diff(got.data(), ref.data(), got.size());
      std::printf("M=%d%s: vs CPU (%d tokens) rel_rms %.3e max abs %.3e; deterministic %s; chunk 96 identical %s\n", M,
                  skew ? " skew" : "", ns, df.rel, df.maxd, det ? "yes" : "NO", chunk_ok ? "yes" : "NO");
      ok &= det && chunk_ok && df.rel < 2e-3;
    }
  }

  // 3. timing
  if (iters > 0) {
    const double wbytes = 2.0 * E * (static_cast<double>(I) * K / 2 + static_cast<double>(I) * K / 32);
    for (int M : {64, 256, 1024, 4096, 8192}) {
      for (int skew = 0; skew <= (M <= 4096 ? 1 : 0); ++skew) {
        const Routing r = make_routing(M, false, skew, g);
        std::vector<int> cnt(E, 0);
        for (int v : r.ids) cnt[v]++;
        const int touched = static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; }));
        const int maxc = *std::max_element(cnt.begin(), cnt.end());
        std::printf("M=%d %s (experts touched %d, max rows %d):\n", M, skew ? "skewed" : "uniform", touched, maxc);
        const Run t = run_prefill(d, r, M, false, 0, iters);
        const double flop = 2.0 * 2.0 * M * T * static_cast<double>(I) * K;
        std::printf("  M=%d %s: %.0f us, %.0f GB/s of touched weights, %.1f TFLOP/s\n", M, skew ? "skewed" : "uniform", t.us,
                    wbytes * touched / E / t.us / 1e3, flop / t.us / 1e6);
        if (M >= 4096 && !skew) {
          std::printf("  M=%d chunk 4096 (workspace %.0f MB vs %.0f MB):\n", M,
                      crocinfer::moe_mxfp4_prefill_workspace_bytes({M, K, I, E, T, 16.0f}, 4096) / 1e6,
                      crocinfer::moe_mxfp4_prefill_workspace_bytes({M, K, I, E, T, 16.0f}) / 1e6);
          run_prefill(d, r, M, false, 4096, iters);
        }
      }
    }
  }
  std::printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

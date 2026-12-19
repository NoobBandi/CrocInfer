// SPDX-License-Identifier: Apache-2.0
// Correctness (CPU fp64 reference) and timing of crocinfer::gemv_mx8 on the NemoChonk Nano per-rank MXFP8
// shapes, M = 1 .. 8, every epilogue; the XMX path (default for M >= 2) against the SIMT path and
// the reference.
//
//   test_gemv_mx8 [reps]       timing reps per measurement (default 5)
//   test_gemv_mx8 sweep        XMX tile sweep (timing only) per shape and M = 1, 2, 4, 8, vs the default
//   MX8_SHAPES=name,...        restrict the shapes (e.g. "in_q,qkv")
//
// Checks per shape and M:
//   - each epilogue the model uses on that shape (y fp32 / bf16 / fp32 + add / act_clamp ReLU^2 with
//     bf16 y / fp32 round_bf16), XMX and SIMT vs the fp64 reference: fp32 outputs by rel rms error,
//     bf16 outputs by the number of values more than 1 bf16 ulp off (rounded outputs may differ by
//     one ulp where the fp32 sum sits next to a rounding boundary; more only where cancellation
//     makes the sum small next to sum |w x|, within a random-walk fp32 error bound); act_clamp vs the epilogue
//     applied on the CPU to the same path's bf16 pre-activation (1 ulp: std::tanh vs sycl::tanh);
//   - XMX vs SIMT: fp32 outputs differ only by summation order (rel rms);
//   - exact sums (one nonzero x per 32-input block, sums exact in fp32 in any order) built on bf16
//     rounding ties, both signs, above and below the clamp: XMX and SIMT bit-identical in every
//     epilogue, and the pre-activation rounding equal to the reference's.
// Timing: device time of one call (event profiling), weights L2-cold: every call of a batch reads a
// different copy of W / S from a 256 MB arena (L2 holds 16 .. 32 MB); x stays L2-resident.

#include "crocinfer/gemv_mx8.h"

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
float rbf(float f) { return bf16f(fbf16(f)); }
// e4m3 code of an exactly representable value (search; test setup only)
uint8_t e4m3_code(float v) {
  for (int c = 0; c < 256; ++c)
    if ((c & 0x7F) != 0x7F && e4m3(static_cast<uint8_t>(c)) == v && !(v == 0.f && c != 0)) return static_cast<uint8_t>(c);
  std::fprintf(stderr, "no e4m3 code for %g\n", v);
  std::exit(2);
}

enum Epi { kF32, kBf16, kAdd, kAct, kRound };
const char* epi_name(Epi e) {
  static const char* n[] = {"fp32", "bf16", "fp32+add", "act/bf16", "fp32/rbf"};
  return n[e];
}
constexpr float kClamp = 16.0f;

// The epilogue applied to an fp32 sum (the GEMV's rounding points; std::tanh in place of sycl::tanh).
float ref_epi(Epi e, float v, float add) {
  if (e == kAdd) v += add;
  if (e == kAct) {
    const float a = rbf(v);
    const float c = std::fmax(rbf(kClamp * std::tanh(a / kClamp)), 0.f);
    return rbf(c * c);
  }
  if (e == kBf16 || e == kRound) return rbf(v);
  return v;
}

struct Shape {
  const char* name;
  int N, K, ldy;
  Epi epi;
};

struct Gpu {
  sycl::queue q{sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
};

struct Run {  // one shape's device buffers
  sycl::queue* q;
  int N, K, ldy;
  uint8_t *w, *s;
  uint16_t* x;
  float* add;
  void* y;
};

crocinfer::GemvMx8 desc(const Run& r, int M, Epi e, const uint8_t* w, const uint8_t* s) {
  crocinfer::GemvMx8 d;
  d.M = M, d.K = r.K, d.N = r.N, d.x = r.x, d.ldx = r.K, d.w = w, d.s = s, d.y = r.y, d.ldy = r.ldy;
  d.y_bf16 = e == kBf16 || e == kAct;
  d.round_bf16 = e == kRound;
  d.add = e == kAdd ? r.add : nullptr;
  d.act_clamp = e == kAct ? kClamp : 0.f;
  return d;
}
crocinfer::GemvMx8Config simt_cfg(const crocinfer::GemvMx8& d) {  // the SIMT path's own choice (pre-XMX gemv_mx8_choose)
  if (d.K % 512 == 0 && static_cast<long>(d.N) * d.K < (8l << 20)) return {2, 2};
  return {2, 1};
}

std::vector<float> run_get(const Run& r, const crocinfer::GemvMx8& d, const crocinfer::GemvMx8Config& c) {
  const bool bf = d.y_bf16;
  r.q->memset(r.y, 0xFF, static_cast<size_t>(d.M) * r.ldy * (bf ? 2 : 4));
  crocinfer::gemv_mx8(*r.q, d, c).wait();
  std::vector<float> out(static_cast<size_t>(d.M) * r.N);
  if (bf) {
    std::vector<uint16_t> h(static_cast<size_t>(d.M) * r.ldy);
    r.q->memcpy(h.data(), r.y, h.size() * 2).wait();
    for (int m = 0; m < d.M; ++m)
      for (int n = 0; n < r.N; ++n) out[static_cast<size_t>(m) * r.N + n] = bf16f(h[static_cast<size_t>(m) * r.ldy + n]);
  } else {
    std::vector<float> h(static_cast<size_t>(d.M) * r.ldy);
    r.q->memcpy(h.data(), r.y, h.size() * 4).wait();
    for (int m = 0; m < d.M; ++m)
      for (int n = 0; n < r.N; ++n) out[static_cast<size_t>(m) * r.N + n] = h[static_cast<size_t>(m) * r.ldy + n];
  }
  return out;
}

// bf16 ulp distance of two bf16-representable floats (same sign side, or 0 when equal)
int ulp_bf16(float a, float b) {
  if (a == b) return 0;
  if (std::isnan(a) || std::isnan(b)) return 1 << 20;
  auto key = [](float f) {
    const int32_t u = fbf16(f);
    return (u & 0x8000) ? -(u & 0x7FFF) : u;
  };
  return std::abs(key(a) - key(b));
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Device time per call (us), each call of a batch on a different copy of W / S (L2-cold weights).
double time_cfg(Gpu& g, const Run& r, uint8_t* arena, size_t stride, int ncopy, int M, Epi e,
                const crocinfer::GemvMx8Config& c, int reps) {
  const size_t wb = static_cast<size_t>(r.N) * r.K;
  const int R = std::min(ncopy, 48);
  std::vector<double> per;
  int base = 0;
  // warm-up: kernel loaded, clocks up (>= 20 ms of back-to-back calls, in batches of R)
  const auto t0 = std::chrono::steady_clock::now();
  do {
    for (int i = 0; i < R; ++i) {
      const uint8_t* cw = arena + static_cast<size_t>(i % ncopy) * stride;
      crocinfer::gemv_mx8(g.q, desc(r, M, e, cw, cw + wb), c);
    }
    g.q.wait();
  } while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20));
  for (int rep = 0; rep < reps; ++rep) {
    std::vector<sycl::event> ev;
    for (int i = 0; i < R; ++i) {
      const uint8_t* cw = arena + static_cast<size_t>((base + i) % ncopy) * stride;
      ev.push_back(crocinfer::gemv_mx8(g.q, desc(r, M, e, cw, cw + wb), c));
    }
    base += R;
    g.q.wait();
    std::vector<double> t;
    for (auto& x : ev)
      t.push_back(1e-3 * static_cast<double>(x.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                             x.get_profiling_info<sycl::info::event_profiling::command_start>()));
    per.push_back(median(t));
  }
  return *std::min_element(per.begin(), per.end());
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const bool sweep = argc > 1 && std::string(argv[1]) == "sweep";
  const int reps = argc > 1 && !sweep ? std::atoi(argv[1]) : 5;
  // per rank (N x K), with the epilogue and ldy of the model's call
  const Shape shapes[] = {{"in_q", 9216, 3072, 9264, kBf16},      {"qkv", 2560, 3072, 2560, kBf16},
                          {"wo", 3072, 2048, 3072, kF32},         {"idx_wq", 512, 3072, 512, kBf16},
                          {"sh_w1", 2048, 3072, 2048, kAct},      {"sh_w2", 3072, 2048, 3072, kAdd},
                          {"dense_w1", 6144, 3072, 6144, kAct},   {"dense_w2", 3072, 6144, 3072, kF32},
                          {"mtp", 3072, 3072, 3072, kF32},        {"odd_n", 1000, 2048, 1008, kRound}};
  std::vector<std::string> only;
  if (const char* e = std::getenv("MX8_SHAPES")) {
    std::string s = e;
    for (size_t a = 0, b; a <= s.size(); a = b + 1) {
      b = s.find(',', a);
      if (b == std::string::npos) b = s.size();
      only.push_back(s.substr(a, b - a));
    }
  }
  Gpu g;
  size_t kArena = size_t(256) << 20;
  if (const char* e = std::getenv("MX8_ARENA_MB")) kArena = static_cast<size_t>(std::atoi(e)) << 20;
  auto* arena = sycl::aligned_alloc_device<uint8_t>(4096, kArena, g.q);
  std::mt19937 rng(3);
  bool ok = true;
  struct Row {
    std::string name;
    int M;
    double simt, xmx;
  };
  std::vector<Row> table;
  for (const auto& sh : shapes) {
    if (!only.empty() && std::find(only.begin(), only.end(), sh.name) == only.end()) continue;
    const int N = sh.N, K = sh.K, ldy = sh.ldy;
    const size_t wb = static_cast<size_t>(N) * K, sb = wb / 32;
    std::vector<uint8_t> w(wb), s(sb);
    for (auto& b : w) {
      do b = static_cast<uint8_t>(rng()); while ((b & 0x7F) == 0x7F);
    }
    std::uniform_int_distribution<int> sd(110, 120);
    for (auto& b : s) b = static_cast<uint8_t>(sd(rng));
    for (size_t i = 0; i < sb; i += 97) s[i] = 0;  // some all-zero-scale blocks (E8M0 0 reads as 0)
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(static_cast<size_t>(8) * K);
    for (auto& v : x) v = fbf16(nd(rng));
    std::vector<float> add(static_cast<size_t>(8) * ldy);
    for (auto& v : add) v = nd(rng) * 4.f;
    Run r{&g.q, N, K, ldy, nullptr, nullptr, nullptr, nullptr, nullptr};
    r.w = sycl::aligned_alloc_device<uint8_t>(4096, wb + sb, g.q);
    r.s = r.w + wb;
    r.x = sycl::aligned_alloc_device<uint16_t>(4096, x.size(), g.q);
    r.add = sycl::malloc_device<float>(add.size(), g.q);
    r.y = sycl::malloc_device<float>(static_cast<size_t>(8) * ldy, g.q);
    g.q.memcpy(r.w, w.data(), wb);
    g.q.memcpy(r.s, s.data(), sb);
    g.q.memcpy(r.x, x.data(), x.size() * 2);
    g.q.memcpy(r.add, add.data(), add.size() * 4).wait();
    const size_t stride = (wb + sb + 4095) / 4096 * 4096;
    const int ncopy = static_cast<int>(kArena / stride);
    for (int i = 0; i < ncopy; ++i) g.q.memcpy(arena + static_cast<size_t>(i) * stride, r.w, wb + sb);
    g.q.wait();

    if (sweep) {
      for (int M : {1, 2, 4, 8}) {
        double best = 1e30;
        crocinfer::GemvMx8Config bc;
        for (int nb : {1, 2})
          for (int kt : {32, 64, 128})
            for (int t = 1; t <= 32; ++t) {
              crocinfer::GemvMx8Config c;
              c.xmx = true, c.nb = nb, c.kt = kt, c.sgs = t;
              const auto d = desc(r, M, sh.epi, r.w, r.s);
              if (!crocinfer::gemv_mx8_supported(d, c)) continue;
              const double us = time_cfg(g, r, arena, stride, ncopy, M, sh.epi, c, 3);
              if (us < best) best = us, bc = c;
            }
        const double base = time_cfg(g, r, arena, stride, ncopy, M, sh.epi, crocinfer::gemv_mx8_choose(desc(r, M, sh.epi, r.w, r.s)), 3);
        std::printf("%-9s M=%d: best nb=%d kt=%d sgs=%d %.1f us (default %.1f us)\n", sh.name, M, bc.nb, bc.kt, bc.sgs, best, base);
      }
      sycl::free(r.w, g.q), sycl::free(r.x, g.q), sycl::free(r.add, g.q), sycl::free(r.y, g.q);
      continue;
    }

    // fp64 reference sums, all 8 rows
    std::vector<double> ref(static_cast<size_t>(8) * N), refabs(static_cast<size_t>(8) * N);  // sum, sum |w x|
    {
      std::vector<double> xd(static_cast<size_t>(8) * K);
      for (size_t i = 0; i < xd.size(); ++i) xd[i] = bf16f(x[i]);
      std::vector<double> wr(K);
      for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k)
          wr[k] = static_cast<double>(e4m3(w[static_cast<size_t>(n) * K + k])) *
                  (s[static_cast<size_t>(n) * (K / 32) + k / 32] == 0 ? 0.0 : std::ldexp(1.0, s[static_cast<size_t>(n) * (K / 32) + k / 32] - 127));
        for (int m = 0; m < 8; ++m) {
          double a = 0, aa = 0;
          const double* xr = xd.data() + static_cast<size_t>(m) * K;
          for (int k = 0; k < K; ++k) a += wr[k] * xr[k], aa += std::fabs(wr[k] * xr[k]);
          ref[static_cast<size_t>(m) * N + n] = a;
          refabs[static_cast<size_t>(m) * N + n] = aa;
        }
      }
    }
    for (int M = 1; M <= 8; ++M) {
      // act shapes: the bf16 pre-activation first (vs the reference), then act vs that a
      std::vector<Epi> epis;
      if (sh.epi == kAct) epis = {kBf16, kAct, kF32};
      else epis = {sh.epi};
      if (sh.epi != kF32 && sh.epi != kAct) epis.push_back(kF32);  // the plain sums, for the summation-order check
      std::vector<float> f32[2], pre[2];
      for (Epi e : epis) {
        const auto d = desc(r, M, e, r.w, r.s);
        crocinfer::GemvMx8Config cx = crocinfer::gemv_mx8_choose(d);
        if (!cx.xmx) {  // M = 1 defaults to SIMT: check the XMX path anyway
          cx.xmx = true, cx.nb = 1, cx.kt = 128, cx.sgs = 4;
        }
        const crocinfer::GemvMx8Config cs = simt_cfg(d);
        const crocinfer::GemvMx8Config cfg[2] = {cs, cx};
        for (int pth = 0; pth < 2; ++pth) {
          if (!crocinfer::gemv_mx8_supported(d, cfg[pth])) {
            std::printf("%s M=%d %s: unsupported config\n", sh.name, M, pth ? "xmx" : "simt");
            ok = false;
            continue;
          }
          const auto y = run_get(r, d, cfg[pth]);
          double num = 0, den = 0;
          size_t bad = 0;
          int maxulp = 0;
          for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
              const size_t i = static_cast<size_t>(m) * N + n;
              const double want = e == kAdd ? ref[i] + add[static_cast<size_t>(m) * ldy + n] : ref[i];
              if (e == kF32 || e == kAdd) {
                num += (y[i] - want) * (y[i] - want), den += want * want;
              } else {
                // act: from this path's own a = bf16(sum) (std::tanh vs sycl::tanh: allow 1 ulp)
                const float rv = e == kAct ? ref_epi(kAct, pre[pth][i], 0.f) : ref_epi(e, static_cast<float>(ref[i]), 0.f);
                const int u = ulp_bf16(y[i], rv);
                maxulp = std::max(maxulp, u);
                // > 1 ulp is a fail unless fp32 summation order explains it (cancellation: the sum
                // is small next to sum |w x|; 8 sqrt(K) 2^-24 sum |w x| is a generous random-walk bound)
                bad += u > 1 && (e == kAct || std::fabs(y[i] - ref[i]) >
                                                  std::ldexp(std::fabs(ref[i]), -8) + 8 * std::sqrt(K) * 0x1p-24 * refabs[i]);
              }
            }
          if (e == kF32) f32[pth] = y;
          if (e == kBf16) pre[pth] = y;
          if (e == kF32 || e == kAdd) {
            const double rel = std::sqrt(num / den);
            std::printf("%-9s %5d x %5d M=%d %-4s %-8s: rel %.2e\n", sh.name, N, K, M, pth ? "xmx" : "simt", epi_name(e), rel);
            ok = ok && rel < 2e-6;
          } else {
            std::printf("%-9s %5d x %5d M=%d %-4s %-8s: %zu values > 1 ulp beyond fp32 order, max %d ulp%s\n", sh.name, N, K, M,
                        pth ? "xmx" : "simt", epi_name(e), bad, maxulp, e == kAct ? " (vs act of its own bf16 sum)" : "");
            ok = ok && bad == 0;
          }
        }
      }
      {  // summation order only: XMX vs SIMT fp32 sums
        double num = 0, den = 0;
        for (size_t i = 0; i < f32[0].size() && i < f32[1].size(); ++i)
          num += (static_cast<double>(f32[0][i]) - f32[1][i]) * (static_cast<double>(f32[0][i]) - f32[1][i]),
              den += static_cast<double>(f32[0][i]) * f32[0][i];
        std::printf("%-9s M=%d xmx vs simt fp32: rel %.2e\n", sh.name, M, std::sqrt(num / den));
        ok = ok && std::sqrt(num / den) < 2e-6 && !f32[0].empty() && !f32[1].empty();
      }
      const auto d = desc(r, M, sh.epi, r.w, r.s);
      // simt, chosen, simt again: the first timing after the CPU-side checks can run on low clocks
      double ts = time_cfg(g, r, arena, stride, ncopy, M, sh.epi, simt_cfg(d), reps);
      const auto cn = crocinfer::gemv_mx8_choose(d);
      const double tn = time_cfg(g, r, arena, stride, ncopy, M, sh.epi, cn, reps);
      ts = std::min(ts, time_cfg(g, r, arena, stride, ncopy, M, sh.epi, simt_cfg(d), reps));
      table.push_back({sh.name, M, ts, tn});
      std::printf("%-9s M=%d: simt %.1f us, chosen (%s) %.1f us\n", sh.name, M, ts, cn.xmx ? "xmx" : "simt", tn);
    }

    // exact sums on bf16 ties: one nonzero x per 32-input block, weights picked so every product is
    // a small dyadic number; the sum is exact in fp32 in any order
    {
      std::vector<uint8_t> w2(wb, 0), s2(sb, 127);
      std::vector<uint16_t> x2(static_cast<size_t>(8) * K, 0);
      // x: x[m][32 j] = 1 for blocks j < 4, others 0
      for (int m = 0; m < 8; ++m)
        for (int j = 0; j < 4; ++j) x2[static_cast<size_t>(m) * K + 32 * j + (m % 2) * 5] = fbf16(1.0f);
      // row n: value v_n = sign * (big + (2t + 1) * 2^(e - 8)) with big = 2^e: an exact bf16 tie
      // (8 mantissa bits + the half ulp); spread over the 4 blocks as e4m3 terms times scales
      std::vector<double> want(N);
      for (int n = 0; n < N; ++n) {
        const int e = (n % 9) - 2;      // 2^-2 .. 2^6: below and above the clamp (16)
        const int t = (n / 9) % 64;     // tie between mantissas 2t and 2t + 1 (ties to even both ways)
        const float sgn = (n / 576) % 2 ? -1.f : 1.f;
        // v = 2^e + (2t + 1) 2^(e - 8) = 2^e (1 + 2t 2^-8) + 2^(e-8): terms 2^e, t 2^(e-7) (t = a 8 + b), 2^(e-8)
        const int a = t / 8, b = t % 8;
        const float terms[4] = {1.0f, a ? static_cast<float>(a) : 0.f, b ? static_cast<float>(b) : 0.f, 1.0f};
        const int texp[4] = {e, e - 4, e - 7, e - 8};  // scale exponent per block
        double v = 0;
        for (int j = 0; j < 4; ++j) {
          for (int c = 0; c < 2; ++c) {
            const size_t k = static_cast<size_t>(32 * j + c * 5);
            w2[static_cast<size_t>(n) * K + k] = terms[j] == 0.f ? 0 : e4m3_code(sgn * terms[j]);
          }
          s2[static_cast<size_t>(n) * (K / 32) + j] = static_cast<uint8_t>(127 + texp[j]);
          v += sgn * terms[j] * std::ldexp(1.0, texp[j]);
        }
        want[n] = v;
      }
      g.q.memcpy(r.w, w2.data(), wb);
      g.q.memcpy(r.s, s2.data(), sb);
      g.q.memcpy(r.x, x2.data(), x2.size() * 2).wait();
      size_t diff = 0, refbad = 0;
      for (Epi e : {kF32, kBf16, kAdd, kAct, kRound}) {
        for (int M : {1, 3, 8}) {
          const auto d = desc(r, M, e, r.w, r.s);
          crocinfer::GemvMx8Config cx;
          cx.xmx = true, cx.nb = 1, cx.kt = 128, cx.sgs = 4;
          const auto ys = run_get(r, d, simt_cfg(d));
          crocinfer::GemvMx8Config cc = crocinfer::gemv_mx8_choose(d);
          if (!cc.xmx) cc = cx;
          const auto yx = run_get(r, d, cc);
          for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
              const size_t i = static_cast<size_t>(m) * N + n;
              diff += std::memcmp(&ys[i], &yx[i], 4) != 0;
              const float rv = ref_epi(e, static_cast<float>(want[n]), add[static_cast<size_t>(m) * ldy + n]);
              if (e != kAct) refbad += std::memcmp(&yx[i], &rv, 4) != 0;
              else refbad += ulp_bf16(yx[i], rv) > 1;
            }
        }
      }
      std::printf("%-9s exact-sum ties: xmx vs simt %zu bit differences, %zu off the reference\n", sh.name, diff, refbad);
      ok = ok && diff == 0 && refbad == 0;
    }

    {  // prefill helper: dequant-transpose to bf16 KN, bit-exact vs the CPU decode
      g.q.memcpy(r.w, w.data(), wb);
      g.q.memcpy(r.s, s.data(), sb).wait();
      auto* kn = sycl::malloc_device<uint16_t>(wb, g.q);
      crocinfer::mx8_to_kn_bf16(g.q, r.w, r.s, N - N % 64, K, kn, N - N % 64).wait();
      const int Nn = N - N % 64;
      std::vector<uint16_t> h(static_cast<size_t>(Nn) * K);
      g.q.memcpy(h.data(), kn, h.size() * 2).wait();
      size_t bad = 0;
      for (int k = 0; k < K; ++k)
        for (int n = 0; n < Nn; ++n) {
          const uint8_t sc = s[static_cast<size_t>(n) * (K / 32) + k / 32];
          const float want = sc == 0 ? 0.f : e4m3(w[static_cast<size_t>(n) * K + k]) * std::ldexp(1.0f, sc - 127);
          bad += fbf16(want) != h[static_cast<size_t>(k) * Nn + n] && !(want == 0.f && (h[static_cast<size_t>(k) * Nn + n] & 0x7FFF) == 0);
        }
      std::printf("%-9s dequant to KN bf16: %zu mismatches\n", sh.name, bad);
      ok = ok && bad == 0;
      sycl::free(kn, g.q);
    }
    sycl::free(r.w, g.q), sycl::free(r.x, g.q), sycl::free(r.add, g.q), sycl::free(r.y, g.q);
  }
  if (!table.empty()) {
    std::printf("\n%-9s %3s %10s %10s %7s\n", "shape", "M", "simt us", "chosen us", "speedup");
    for (const auto& t : table) std::printf("%-9s %3d %10.1f %10.1f %6.2fx\n", t.name.c_str(), t.M, t.simt, t.xmx, t.simt / t.xmx);
  }
  sycl::free(arena, g.q);
  std::printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

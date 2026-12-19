// SPDX-License-Identifier: Apache-2.0
// crocinfer::moe_prefill against crocinfer::moe_decode run on 8-row slices (the decode kernels are checked
// against a CPU reference in test_moe_decode), with uniform and skewed routing; then timing of both.
//   test_moe_prefill [M]
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "crocinfer/moe_decode.h"
#include "crocinfer/moe_prefill.h"
#include "ref_util.h"
#include "test_util.h"

using namespace tu;

namespace {

uint8_t rand_e4m3(std::mt19937& g) {
  for (;;) {
    const uint8_t b = static_cast<uint8_t>(g());
    if ((b & 0x7F) != 0x7F) return b;
  }
}

struct Case {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> w, add, adds;
};

// top-8 distinct experts per token; skew: half the tokens draw from the first 16 experts
Case make_case(int M, bool skew, std::mt19937& g) {
  Case c;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  c.x.resize(static_cast<size_t>(M) * 2048);
  for (auto& v : c.x) v = tobf(nd(g));
  c.ids.resize(static_cast<size_t>(M) * 8);
  c.w.resize(static_cast<size_t>(M) * 8);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(256);
    for (int e = 0; e < 256; ++e) pool[e] = e;
    const int span = skew && (t % 2 == 0) ? 16 : 256;
    std::shuffle(pool.begin(), pool.begin() + span, g);
    float s = 0;
    for (int j = 0; j < 8; ++j) c.ids[t * 8 + j] = pool[j], s += (c.w[t * 8 + j] = ud(g) + 0.05f);
    for (int j = 0; j < 8; ++j) c.w[t * 8 + j] = rbf(c.w[t * 8 + j] / s);
  }
  c.add.resize(static_cast<size_t>(M) * 2048);
  for (auto& v : c.add) v = nd(g) * 0.1f;
  c.adds.resize(M);
  for (auto& v : c.adds) v = rbf(ud(g));
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  const int Mt = argc > 1 ? std::atoi(argv[1]) : 1024;
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  constexpr int K = 2048, N2 = 512, H = 2048, E = 256, I = 256;
  std::mt19937 g(7);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);
  std::vector<uint8_t> w13(static_cast<size_t>(E) * K * N2), w2(static_cast<size_t>(E) * I * H);
  for (auto& b : w13) b = rand_e4m3(g);
  for (auto& b : w2) b = rand_e4m3(g);
  std::vector<float> s13(static_cast<size_t>(E) * (K / 128) * (N2 / 128)), s2(static_cast<size_t>(E) * (I / 128) * (H / 128));
  for (auto& v : s13) v = us(g) * 1e-3f;
  for (auto& v : s2) v = us(g) * 1e-3f;
  uint8_t* dw13 = upload(q, w13);
  uint8_t* dw2 = upload(q, w2);
  float* ds13 = upload(q, s13);
  float* ds2 = upload(q, s2);

  bool ok = true;
  for (const int M : {9, 100, Mt}) {
    for (const bool skew : {false, true}) {
      Case c = make_case(M, skew, g);
      uint16_t* x = upload(q, c.x);
      int32_t* ids = upload(q, c.ids);
      float* w = upload(q, c.w);
      float* add = upload(q, c.add);
      float* adds = upload(q, c.adds);
      uint16_t* o_ref = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * H, q);
      uint16_t* o_new = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * H, q);
      crocinfer::MoeDecodeShape s8{8, K, N2, H, E, 8};
      float* ws8 = sycl::malloc_device<float>(crocinfer::moe_decode_workspace_bytes(s8) / 4 + 1, q);
      for (int m0 = 0; m0 < M; m0 += 8) {
        crocinfer::MoeDecodeShape sm{std::min(8, M - m0), K, N2, H, E, 8};
        crocinfer::MoeDecodeArgs a{o_ref + static_cast<size_t>(m0) * H, x + static_cast<size_t>(m0) * K, nullptr, dw13, ds13, dw2,
                             ds2, w + m0 * 8, ids + m0 * 8, ws8, add + static_cast<size_t>(m0) * H, adds + m0};
        crocinfer::moe_decode(q, sm, a);
      }
      crocinfer::MoeDecodeShape sp{M, K, N2, H, E, 8};
      void* wsp = sycl::malloc_device(crocinfer::moe_prefill_workspace_bytes(sp), q);
      crocinfer::MoeDecodeArgs ap{o_new, x, nullptr, dw13, ds13, dw2, ds2, w, ids, static_cast<float*>(wsp), add, adds};
      crocinfer::moe_prefill(q, sp, ap, K).wait();
      const auto r = download(q, o_ref, static_cast<size_t>(M) * H);
      const auto n = download(q, o_new, static_cast<size_t>(M) * H);
      Cmp cmp;
      double rms = 0;
      for (size_t i = 0; i < r.size(); ++i) rms += static_cast<double>(bf(r[i])) * bf(r[i]);
      rms = std::sqrt(rms / r.size());
      // fp32 order differs before the bf16 roundings (act, then the output): an element may land one
      // bf16 step apart, and a flipped act rounding moves an output by one act step times its weight
      // (~3e-3 rms here). Bad: more than 2 bf16 steps of the larger value plus 4e-3 rms.
      size_t flips = 0;
      for (size_t i = 0; i < r.size(); ++i) {
        const double a = bf(n[i]), b = bf(r[i]);
        const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(a), std::fabs(b)) + 1e-30) - 7);
        flips += a != b;
        const size_t before = cmp.bad;
        cmp.add(a, b, 2 * ulp + 4e-3 * rms, 0);
        if (cmp.bad != before && cmp.bad <= 3)
          std::printf("  bad: token %zu col %zu: prefill %.6g, decode %.6g\n", i / H, i % H, a, b);
      }
      ok &= cmp.ok();
      std::printf("  (%zu elements one or more bf16 steps apart)\n", flips);
      std::printf("M %5d %-7s: max abs %.3g (rms %.3g)  bad %zu / %zu  %s\n", M, skew ? "skewed" : "uniform",
                  cmp.max_abs, rms, cmp.bad, cmp.n, cmp.ok() ? "OK" : "FAIL");
      if (M == Mt && !skew) {
        warm_up(q);
        std::vector<double> td, tp;
        for (int rep = 0; rep < 5; ++rep) {
          auto t0 = std::chrono::steady_clock::now();
          for (int m0 = 0; m0 < M; m0 += 8) {
            crocinfer::MoeDecodeShape sm{std::min(8, M - m0), K, N2, H, E, 8};
            crocinfer::MoeDecodeArgs a{o_ref + static_cast<size_t>(m0) * H, x + static_cast<size_t>(m0) * K, nullptr, dw13, ds13,
                                 dw2, ds2, w + m0 * 8, ids + m0 * 8, ws8, add + static_cast<size_t>(m0) * H, adds + m0};
            crocinfer::moe_decode(q, sm, a);
          }
          q.wait();
          td.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
          t0 = std::chrono::steady_clock::now();
          crocinfer::moe_prefill(q, sp, ap, K).wait();
          tp.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("time M %d: moe_decode x %d slices %.2f ms, moe_prefill %.3f ms (%.1fx)\n", M, (M + 7) / 8, median(td),
                    median(tp), median(td) / median(tp));
        auto t = ref::time_it(q, 20, [&](std::vector<sycl::event>& e) { crocinfer::moe_prefill(q, sp, ap, K, &e); });
        std::printf("  device: count %.1f plan %.1f gather %.1f gate_up %.1f down %.1f combine %.1f = %.1f us\n",
                    t.per_kernel[0], t.per_kernel[1], t.per_kernel[2], t.per_kernel[3], t.per_kernel[4], t.per_kernel[5],
                    t.kernels_us);
      }
      for (void* p : {static_cast<void*>(x), static_cast<void*>(ids), static_cast<void*>(w), static_cast<void*>(add),
                      static_cast<void*>(adds), static_cast<void*>(o_ref), static_cast<void*>(o_new),
                      static_cast<void*>(ws8), wsp})
        sycl::free(p, q);
    }
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}

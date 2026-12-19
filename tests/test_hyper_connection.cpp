// SPDX-License-Identifier: Apache-2.0
// Hyper-connection GatedResidual (crocinfer::hc_forward / hc_mix / hc_combine / hc_combine_norm) against a CPU
// reference of Qwen4ExpTextGatedResidual with bf16 rounding at every HF tensor op, at the real shapes
// (hc 4, hidden 2048, rank 256), M = 1..8, plus decode timing.
//
//   test_hyper_connection [iters]
#include "crocinfer/hyper_connection.h"

#include "ref_util.h"

#include <cstdlib>

namespace {

using ref::r;

constexpr int W = crocinfer::kHcWidth, H = crocinfer::kHcHidden, R = crocinfer::kHcRank, C = crocinfer::kHcCount;

struct RefOut {
  std::vector<float> normed, mixed, inj;
};

RefOut ref_hc(int M, const std::vector<float>& h, const std::vector<float>& nw, const std::vector<float>& down,
              const std::vector<float>& up, const std::vector<float>* inject) {
  RefOut o;
  o.normed.resize(static_cast<size_t>(M) * W);
  o.mixed.resize(static_cast<size_t>(M) * H);
  o.inj.resize(static_cast<size_t>(M) * C);
  for (int m = 0; m < M; ++m) {
    float* nm = &o.normed[static_cast<size_t>(m) * W];
    for (int s = 0; s < C; ++s) ref::rmsnorm_group(&h[static_cast<size_t>(m) * W + s * H], &nw[s * H], nm + s * H, H);
    std::vector<float> act(R);
    for (int j = 0; j < R; ++j) {
      double d = 0;
      for (int k = 0; k < W; ++k) d += static_cast<double>(nm[k]) * down[static_cast<size_t>(j) * W + k];
      act[j] = r(ref::silu(r(r(static_cast<float>(d)) / C)));
    }
    std::vector<float> p(W);
    for (int row = 0; row < W; ++row) {
      double u = 0;
      for (int k = 0; k < R; ++k) u += static_cast<double>(act[k]) * up[static_cast<size_t>(row) * R + k];
      const float sg = r(ref::sigm(r(static_cast<float>(u))));
      p[row] = r(sg * nm[row]);
    }
    for (int j = 0; j < H; ++j) {
      float sum = 0.f;
      for (int s = 0; s < C; ++s) sum += p[s * H + j];
      o.mixed[static_cast<size_t>(m) * H + j] = r(sum / C);
    }
    if (inject) {
      for (int s = 0; s < C; ++s) {
        double d = 0;
        for (int k = 0; k < W; ++k) d += static_cast<double>(nm[k]) * (*inject)[static_cast<size_t>(s) * W + k];
        o.inj[m * C + s] = r(2.0f * r(ref::sigm(r(r(static_cast<float>(d)) / C))));
      }
    }
  }
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  sycl::queue q = ref::make_queue();
  std::mt19937 g(42);
  // weights with roughly the real scales: outputs O(1)
  auto nw = ref::randn_bf16(g, W, 0.2f);
  auto down = ref::randn_bf16(g, static_cast<size_t>(R) * W, 1.0f / std::sqrt(static_cast<float>(W)) * 2.f);
  auto up = ref::randn_bf16(g, static_cast<size_t>(W) * R, 1.0f / std::sqrt(static_cast<float>(R)) * 2.f);
  auto inject = ref::randn_bf16(g, static_cast<size_t>(C) * W, 1.0f / std::sqrt(static_cast<float>(W)) * 4.f);
  auto nw2 = ref::randn_bf16(g, W, 0.2f);
  const auto nwf = ref::to_f(nw), downf = ref::to_f(down), upf = ref::to_f(up), injf = ref::to_f(inject),
             nw2f = ref::to_f(nw2);

  uint16_t* d_nw = ref::to_dev(q, nw);
  uint16_t* d_nw2 = ref::to_dev(q, nw2);
  uint16_t* d_down = ref::to_dev(q, down);
  uint16_t* d_up = ref::to_dev(q, up);
  uint16_t* d_inject = ref::to_dev(q, inject);
  crocinfer::HcScratch s;
  s.normed = sycl::malloc_device<uint16_t>(8 * W, q);
  s.act = sycl::malloc_device<uint16_t>(8 * R, q);
  s.part = sycl::malloc_device<float>(crocinfer::hc_part_floats(), q);
  s.counters = sycl::malloc_device<uint32_t>(crocinfer::hc_counter_words(), q);
  q.memset(s.counters, 0, crocinfer::hc_counter_words() * 4).wait();
  uint16_t* d_h = sycl::malloc_device<uint16_t>(8 * W, q);
  uint16_t* d_y = sycl::malloc_device<uint16_t>(8 * H, q);
  uint16_t* d_mixed = sycl::malloc_device<uint16_t>(8 * H, q);
  uint16_t* d_out = sycl::malloc_device<uint16_t>(8 * W, q);
  uint16_t* d_normed2 = sycl::malloc_device<uint16_t>(8 * W, q);
  float* d_inj = sycl::malloc_device<float>(8 * C, q);

  bool ok = true;
  for (int M = 1; M <= 8; ++M) {
    auto h = ref::randn_bf16(g, static_cast<size_t>(M) * W, 1.0f);
    auto y = ref::randn_bf16(g, static_cast<size_t>(M) * H, 0.5f);
    const auto hf = ref::to_f(h), yf = ref::to_f(y);
    q.memcpy(d_h, h.data(), h.size() * 2);
    q.memcpy(d_y, y.data(), y.size() * 2).wait();
    std::printf("M=%d\n", M);
    for (int variant = 0; variant < 2; ++variant) {
      const bool with_inject = variant == 0;
      crocinfer::HcWeights w{d_nw, d_down, d_up, with_inject ? d_inject : nullptr};
      crocinfer::hc_forward(q, M, w, d_h, s, d_mixed, d_inj);
      q.wait();
      RefOut o = ref_hc(M, hf, nwf, downf, upf, with_inject ? &injf : nullptr);
      auto gm = ref::from_dev(q, d_mixed, static_cast<size_t>(M) * H);
      auto gn = ref::from_dev(q, s.normed, static_cast<size_t>(M) * W);
      ref::Err en, em, ei;
      for (size_t i = 0; i < gn.size(); ++i) en.add(ref::bf(gn[i]), o.normed[i]);
      for (size_t i = 0; i < gm.size(); ++i) em.add(ref::bf(gm[i]), o.mixed[i]);
      std::printf(" %s\n", with_inject ? "GatedResidual (with inject)" : "final mixer (no inject)");
      en.print("normed");
      em.print("mixed");
      ok &= en.max_rel < 1.6e-2 && em.rel_rms() < 5e-3 && em.max_abs < 0.05;
      if (with_inject) {
        auto gi = ref::from_dev(q, d_inj, static_cast<size_t>(M) * C);
        for (size_t i = 0; i < gi.size(); ++i) ei.add(gi[i], o.inj[i]);
        ei.print("inj");
        ok &= ei.max_abs < 0.02;
        // combine and combine+norm, fed with the reference injection so they are tested alone
        std::vector<float> injr = o.inj;
        q.memcpy(d_inj, injr.data(), injr.size() * 4).wait();
        crocinfer::hc_combine(q, M, d_h, d_y, d_inj, d_out).wait();
        auto gc = ref::from_dev(q, d_out, static_cast<size_t>(M) * W);
        crocinfer::hc_combine_norm(q, M, d_h, d_y, d_inj, d_out, d_nw2, d_normed2).wait();
        auto gc2 = ref::from_dev(q, d_out, static_cast<size_t>(M) * W);
        auto gcn = ref::from_dev(q, d_normed2, static_cast<size_t>(M) * W);
        ref::Err ec, ec2, ecn;
        std::vector<float> comb(static_cast<size_t>(M) * W), combn(comb.size());
        for (int m = 0; m < M; ++m)
          for (int c = 0; c < W; ++c) {
            const size_t i = static_cast<size_t>(m) * W + c;
            comb[i] = r(hf[i] + r(yf[static_cast<size_t>(m) * H + c % H] * injr[m * C + c / H]));
          }
        for (int m = 0; m < M; ++m)
          for (int sidx = 0; sidx < C; ++sidx)
            ref::rmsnorm_group(&comb[static_cast<size_t>(m) * W + sidx * H], &nw2f[sidx * H],
                               &combn[static_cast<size_t>(m) * W + sidx * H], H);
        for (size_t i = 0; i < comb.size(); ++i) {
          ec.add(ref::bf(gc[i]), comb[i]);
          ec2.add(ref::bf(gc2[i]), comb[i]);
          ecn.add(ref::bf(gcn[i]), combn[i]);
        }
        ec.print("combine");
        ec2.print("combine_norm: stream");
        ecn.print("combine_norm: normed");
        ok &= ec.max_abs == 0 && ec2.max_abs == 0 && ecn.max_rel < 1.6e-2;
      }
    }
    if (M == 1 || M == 2 || M == 4 || M == 8) {
      crocinfer::HcWeights w{d_nw, d_down, d_up, d_inject};
      auto t = ref::time_it(q, iters, [&](std::vector<sycl::event>& ev) { crocinfer::hc_forward(q, M, w, d_h, s, d_mixed, d_inj, &ev); });
      std::printf(" time hc_forward: norm %.1f + down/inject %.1f + up/mix %.1f = %.1f us (median kernels; span %.1f us), %.0f GB/s weights\n",
                  t.per_kernel[0], t.per_kernel[1], t.per_kernel[2], t.kernels_us, t.span_us,
                  (2.0 * R * W + 2.0 * C * W) * 2 / (t.kernels_us * 1e3));
      auto tc = ref::time_it(q, iters, [&](std::vector<sycl::event>& ev) {
        ev.push_back(crocinfer::hc_combine_norm(q, M, d_h, d_y, d_inj, d_out, d_nw2, d_normed2));
      });
      std::printf(" time hc_combine_norm %.1f us\n", tc.kernels_us);
    }
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

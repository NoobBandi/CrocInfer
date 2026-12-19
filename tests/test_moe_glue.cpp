// SPDX-License-Identifier: Apache-2.0
// gemv_bf16 and moe_glue (router + shared expert) against CPU references, and the whole MoE block
// (moe_glue + moe_decode with the shared partial added) against the HF oracle dumps.
//
//   test_moe_glue check          random inputs: gemv_bf16 configs, router / top-k / shared expert
//   test_moe_glue oracle [dir]   layer 0 of the oracle (tests/oracle/export_cases.py output,
//                                default build/oracle): both TP ranks, summed, vs the HF MoE block
//   test_moe_glue time [iters]   decode timing of gemv_bf16 shapes, moe_glue and glue + moe_decode

#include "crocinfer/gemv_nk.h"
#include "crocinfer/moe_decode.h"
#include "crocinfer/moe_glue.h"
#include "test_util.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdlib>
#include <random>
#include <set>

using tu::bf;
using tu::rbf;
using tu::tobf;

namespace {

std::vector<uint16_t> rand_bf16(std::mt19937& g, size_t n, float sd) {
  std::normal_distribution<float> d(0.f, sd);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = tobf(d(g));
  return v;
}

// ------------------------------------------------------------------------------------------------
bool check_gemv(sycl::queue& q, std::mt19937& g, int M, int K, int N, crocinfer::GemvBf16Config c, bool round,
                bool scale, bool ybf) {
  auto x = rand_bf16(g, static_cast<size_t>(M) * K, 1.f);
  auto w = rand_bf16(g, static_cast<size_t>(N) * K, 0.05f);
  std::vector<float> sc(M);
  for (int m = 0; m < M; ++m) sc[m] = 0.5f + 0.25f * m;
  auto* dx = tu::upload(q, x);
  auto* dw = tu::upload(q, w);
  auto* ds = tu::upload(q, sc);
  void* dy = sycl::malloc_device(static_cast<size_t>(M) * N * 4, q);
  crocinfer::GemvBf16 d{};
  d.M = M, d.K = K, d.N = N, d.x = dx, d.ldx = K, d.w = dw, d.y = dy, d.ldy = N, d.y_bf16 = ybf;
  d.round_bf16 = round, d.row_scale = scale ? ds : nullptr;
  bool ok = crocinfer::gemv_bf16_supported(d, c);
  if (ok) {
    crocinfer::gemv_bf16(q, d, c).wait();
    std::vector<float> y(static_cast<size_t>(M) * N);
    if (ybf) {
      auto yb = tu::download(q, static_cast<uint16_t*>(dy), y.size());
      for (size_t i = 0; i < y.size(); ++i) y[i] = bf(yb[i]);
    } else {
      y = tu::download(q, static_cast<float*>(dy), y.size());
    }
    tu::Cmp cmp;
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0, mag = 0;
        for (int k = 0; k < K; ++k) {
          const double p = static_cast<double>(bf(x[static_cast<size_t>(m) * K + k])) * bf(w[static_cast<size_t>(n) * K + k]);
          s += p, mag += std::abs(p);
        }
        double ref = s;
        if (round) ref = rbf(static_cast<float>(ref));
        if (scale) ref *= sc[m];
        const bool rounded = round || ybf;
        cmp.add(y[static_cast<size_t>(m) * N + n], ref, 1e-5 * mag * (scale ? sc[m] : 1.0) + 1e-6,
                rounded ? 8e-3 : 1e-5);
      }
    char what[96];
    std::snprintf(what, sizeof what, "gemv M%d K%d N%d rs%d ksw%d%s%s%s", M, K, N, c.rs, c.ksw, round ? " r" : "",
                  scale ? " s" : "", ybf ? " b" : "");
    cmp.print(what);
    ok = cmp.ok();
  } else {
    std::printf("  gemv M%d K%d N%d rs%d ksw%d: unsupported\n", M, K, N, c.rs, c.ksw);
  }
  sycl::free(dx, q), sycl::free(dw, q), sycl::free(ds, q), sycl::free(dy, q);
  return ok;
}

// CPU router: softmax(fp32) over bf16 logits, top-k (ties to the lower id), renorm, bf16.
void ref_route(const float* logits, int E, int topk, int* ids, float* w) {
  float mx = -INFINITY;
  for (int e = 0; e < E; ++e) mx = std::max(mx, logits[e]);
  std::vector<float> p(E);
  float sum = 0;
  for (int e = 0; e < E; ++e) sum += (p[e] = std::exp(logits[e] - mx));
  for (int e = 0; e < E; ++e) p[e] /= sum;
  std::vector<int> ord(E);
  for (int e = 0; e < E; ++e) ord[e] = e;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return logits[a] > logits[b]; });
  float s = 0;
  for (int j = 0; j < topk; ++j) s += p[ord[j]];
  for (int j = 0; j < topk; ++j) ids[j] = ord[j], w[j] = rbf(p[ord[j]] / s);
}

// torch.topk on the CPU (ATen topk_impl_loop for k * 64 > n): std::nth_element then std::sort of the
// first k - 1, comparator "greater", over the fp32 softmax probabilities. The HF reference routes
// with it, so its choice among tied bf16 logits is libstdc++'s introselect order.
void torch_cpu_topk(const float* logits, int E, int topk, int* ids) {
  float mx = -INFINITY;
  for (int e = 0; e < E; ++e) mx = std::max(mx, logits[e]);
  std::vector<std::pair<float, int64_t>> qv(E);
  float sum = 0;
  for (int e = 0; e < E; ++e) sum += (qv[e].first = std::exp(logits[e] - mx)), qv[e].second = e;
  for (auto& v : qv) v.first /= sum;
  auto gt = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first > b.first; };
  if (topk * 64 <= E) {
    std::partial_sort(qv.begin(), qv.begin() + topk, qv.end(), gt);
  } else {
    std::nth_element(qv.begin(), qv.begin() + topk - 1, qv.end(), gt);
    std::sort(qv.begin(), qv.begin() + topk - 1, gt);
  }
  for (int j = 0; j < topk; ++j) ids[j] = static_cast<int>(qv[j].second);
}

bool check_glue(sycl::queue& q, std::mt19937& g, int M) {
  crocinfer::MoeGlueShape s{};
  s.M = M;
  const int Ncat = s.E + 2 * s.Is + 1;
  auto x = rand_bf16(g, static_cast<size_t>(M) * s.K, 1.f);
  auto wcat = rand_bf16(g, static_cast<size_t>(Ncat) * s.K, 0.03f);
  auto wdown = rand_bf16(g, static_cast<size_t>(s.H) * s.Is, 0.05f);
  // A forced tie in token 0: two experts with identical router rows.
  std::copy(wcat.begin() + 7 * s.K, wcat.begin() + 8 * s.K, wcat.begin() + 200 * s.K);
  auto* dx = tu::upload(q, x);
  auto* dwc = tu::upload(q, wcat);
  auto* dwd = tu::upload(q, wdown);
  auto* dtw = sycl::malloc_device<float>(M * s.topk, q);
  auto* dti = sycl::malloc_device<int32_t>(M * s.topk, q);
  auto* dsh = sycl::malloc_device<float>(static_cast<size_t>(M) * s.H, q);
  auto* dlg = sycl::malloc_device<float>(static_cast<size_t>(M) * s.E, q);
  auto* dsg = sycl::malloc_device<float>(M, q);
  void* ws = sycl::malloc_device(crocinfer::moe_glue_workspace_bytes(s), q);
  crocinfer::MoeGlueArgs a{dx, s.K, dwc, dwd, dtw, dti, dsh, ws, dlg, dsg};
  crocinfer::moe_glue(q, s, a).wait();
  auto tw = tu::download(q, dtw, M * s.topk);
  auto ti = tu::download(q, dti, M * s.topk);
  auto sh = tu::download(q, dsh, static_cast<size_t>(M) * s.H);
  auto lg = tu::download(q, dlg, static_cast<size_t>(M) * s.E);
  auto sg = tu::download(q, dsg, M);

  tu::Cmp c_lg, c_w, c_sg, c_sh;
  int id_bad = 0;
  for (int m = 0; m < M; ++m) {
    std::vector<double> y(Ncat);
    for (int n = 0; n < Ncat; ++n) {
      double acc = 0;
      for (int k = 0; k < s.K; ++k) acc += static_cast<double>(bf(x[static_cast<size_t>(m) * s.K + k])) * bf(wcat[static_cast<size_t>(n) * s.K + k]);
      y[n] = rbf(static_cast<float>(acc));
    }
    for (int e = 0; e < s.E; ++e) c_lg.add(lg[m * s.E + e], y[e], 0, 8e-3);
    // Routing from the kernel's own logits (rounding flips in the GEMV must not fail the top-k test).
    int ids[8];
    float w[8];
    ref_route(&lg[m * s.E], s.E, s.topk, ids, w);
    for (int j = 0; j < s.topk; ++j) {
      id_bad += ids[j] != ti[m * s.topk + j];
      c_w.add(tw[m * s.topk + j], w[j], 0, 8e-3);
    }
    const float gate = rbf(1.0f / (1.0f + std::exp(-static_cast<float>(y[Ncat - 1]))));
    c_sg.add(sg[m], gate, 0, 8e-3);
    std::vector<float> act(s.Is);
    for (int i = 0; i < s.Is; ++i) {
      const float gg = static_cast<float>(y[s.E + i]), u = static_cast<float>(y[s.E + s.Is + i]);
      act[i] = rbf(rbf(gg / (1.0f + std::exp(-gg))) * u);
    }
    for (int h = 0; h < s.H; ++h) {
      double acc = 0, mag = 0;
      for (int i = 0; i < s.Is; ++i) {
        const double p = static_cast<double>(act[i]) * bf(wdown[static_cast<size_t>(h) * s.Is + i]);
        acc += p, mag += std::abs(p);
      }
      c_sh.add(sh[static_cast<size_t>(m) * s.H + h], gate * acc, 2e-2 * mag * gate + 1e-6, 1e-3);
    }
  }
  std::printf(" moe_glue M=%d: top-k id mismatches %d\n", M, id_bad);
  c_lg.print("router logits");
  c_w.print("top-k weights");
  c_sg.print("shared gate");
  c_sh.print("gated shared partial");
  sycl::free(dx, q), sycl::free(dwc, q), sycl::free(dwd, q), sycl::free(dtw, q), sycl::free(dti, q);
  sycl::free(dsh, q), sycl::free(dlg, q), sycl::free(dsg, q), sycl::free(ws, q);
  return id_bad == 0 && c_lg.ok() && c_w.ok() && c_sg.ok() && c_sh.ok();
}

int check(sycl::queue& q) {
  std::mt19937 g(1234);
  bool ok = true;
  for (int M : {1, 3, 8}) {
    ok &= check_gemv(q, g, M, 2048, 769, {1, 8}, true, false, false);
    ok &= check_gemv(q, g, M, 2048, 769, {1, 4}, true, false, false);
    ok &= check_gemv(q, g, M, 2048, 1000, {4, 1}, false, false, true);
    ok &= check_gemv(q, g, M, 2048, 1000, {2, 2}, true, true, false);
    ok &= check_gemv(q, g, M, 256, 2048, {2, 1}, false, true, false);
    ok &= check_gemv(q, g, M, 384, 333, {1, 1}, true, false, false);  // tail chunk loop (cpl = 3)
  }
  for (int M : {1, 2, 5, 8}) ok &= check_glue(q, g, M);
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}

// ------------------------------------------------------------------------------------------------
int oracle(sycl::queue& q, const std::string& dir) {
  bool ok = true;
  const int E = 256, K = 2048, H = 2048, Is = 256, N2 = 512, topk = 8;
  struct RankW {
    uint16_t *wcat, *wdown;
    uint8_t *w13, *w2;
    float *s13, *s2;
  } rw[2];
  for (int r = 0; r < 2; ++r) {
    const std::string d = dir + "/moe_w/r" + std::to_string(r) + "/";
    rw[r].wcat = tu::upload(q, tu::read_file<uint16_t>(d + "wcat.bin", static_cast<size_t>(E + 2 * Is + 1) * K));
    rw[r].wdown = tu::upload(q, tu::read_file<uint16_t>(d + "wdown.bin", static_cast<size_t>(H) * Is));
    rw[r].w13 = tu::upload(q, tu::read_file<uint8_t>(d + "w13.bin", static_cast<size_t>(E) * K * N2));
    rw[r].s13 = tu::upload(q, tu::read_file<float>(d + "s13.bin", static_cast<size_t>(E) * (K / 128) * (N2 / 128)));
    rw[r].w2 = tu::upload(q, tu::read_file<uint8_t>(d + "w2.bin", static_cast<size_t>(E) * (N2 / 2) * H));
    rw[r].s2 = tu::upload(q, tu::read_file<float>(d + "s2.bin", static_cast<size_t>(E) * (N2 / 256) * (H / 128)));
  }
  for (const char* step : {"decode1", "prefill"}) {
    const std::string d0 = dir + "/moe_" + step + "/r0/";
    int T = 0;
    {
      FILE* f = std::fopen((d0 + "meta.txt").c_str(), "r");
      if (!f || std::fscanf(f, "%d", &T) != 1) return std::fprintf(stderr, "no %smeta.txt\n", d0.c_str()), 2;
      std::fclose(f);
    }
    auto x = tu::read_file<uint16_t>(d0 + "x.bin", static_cast<size_t>(T) * K);
    auto e_lg = tu::read_file<uint16_t>(d0 + "exp_logits.bin", static_cast<size_t>(T) * E);
    auto e_ids = tu::read_file<int32_t>(d0 + "exp_ids.bin", static_cast<size_t>(T) * topk);
    auto e_w = tu::read_file<uint16_t>(d0 + "exp_w.bin", static_cast<size_t>(T) * topk);
    auto e_sgl = tu::read_file<uint16_t>(d0 + "exp_sgate_logit.bin", T);
    auto e_sh = tu::read_file<uint16_t>(d0 + "exp_shared.bin", static_cast<size_t>(T) * H);
    auto e_ro = tu::read_file<uint16_t>(d0 + "exp_routed.bin", static_cast<size_t>(T) * H);
    auto e_out = tu::read_file<uint16_t>(d0 + "exp_out.bin", static_cast<size_t>(T) * H);

    crocinfer::MoeGlueShape gs{};
    gs.M = T;
    crocinfer::MoeDecodeShape ms{T, K, N2, H, E, topk};
    auto* dx = tu::upload(q, x);
    auto* dtw = sycl::malloc_device<float>(T * topk, q);
    auto* dti = sycl::malloc_device<int32_t>(T * topk, q);
    auto* dsh = sycl::malloc_device<float>(static_cast<size_t>(T) * H, q);
    auto* dlg = sycl::malloc_device<float>(static_cast<size_t>(T) * E, q);
    auto* dsg = sycl::malloc_device<float>(T, q);
    auto* dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * H, q);
    void* gws = sycl::malloc_device(crocinfer::moe_glue_workspace_bytes(gs), q);
    auto* mws = static_cast<float*>(sycl::malloc_device(crocinfer::moe_decode_workspace_bytes(ms), q));

    std::vector<float> ref_w(e_w.size());
    for (size_t i = 0; i < e_w.size(); ++i) ref_w[i] = bf(e_w[i]);
    std::vector<double> sum_out(static_cast<size_t>(T) * H, 0), sum_ro(sum_out.size(), 0), sum_sh(sum_out.size(), 0);
    std::vector<float> lg[2], tw[2], sg[2];
    std::vector<int32_t> ti[2];
    for (int r = 0; r < 2; ++r) {
      crocinfer::MoeGlueArgs ga{dx, K, rw[r].wcat, rw[r].wdown, dtw, dti, dsh, gws, dlg, dsg};
      crocinfer::moe_glue(q, gs, ga);
      lg[r] = tu::download(q, dlg, static_cast<size_t>(T) * E);
      tw[r] = tu::download(q, dtw, T * topk);
      ti[r] = tu::download(q, dti, T * topk);
      sg[r] = tu::download(q, dsg, T);
      // The expert math is checked with the reference's routing (tie order, see torch_cpu_topk).
      q.memcpy(dti, e_ids.data(), e_ids.size() * 4);
      q.memcpy(dtw, ref_w.data(), ref_w.size() * 4).wait();
      crocinfer::MoeDecodeArgs ma{dout, dx, nullptr, rw[r].w13, rw[r].s13, rw[r].w2, rw[r].s2, dtw, dti, mws};
      crocinfer::moe_decode(q, ms, ma).wait();  // routed only
      auto ro = tu::download(q, dout, sum_out.size());
      ma.add = dsh;
      crocinfer::moe_decode(q, ms, ma).wait();  // routed + gated shared
      auto o = tu::download(q, dout, sum_out.size());
      auto sh = tu::download(q, dsh, sum_out.size());
      for (size_t i = 0; i < sum_out.size(); ++i) {
        sum_out[i] += bf(o[i]);
        sum_ro[i] += bf(ro[i]);
        sum_sh[i] += sh[i] / sg[r][i / H];
      }
    }
    std::printf("oracle layer 0 MoE, %s (T = %d), ranks summed:\n", step, T);
    tu::Cmp c_lg, c_w, c_sg, c_sh, c_ro, c_out;
    int lg_exact = 0, set_bad = 0, order_bad = 0, rank_diff = 0, emu_bad = 0, tie_tokens = 0, untied_bad = 0;
    for (int t = 0; t < T; ++t) {
      for (int e = 0; e < E; ++e) {
        const float ref = bf(e_lg[t * E + e]);
        c_lg.add(lg[0][t * E + e], ref, 0, 8e-3);
        lg_exact += lg[0][t * E + e] == ref;
        rank_diff += lg[0][t * E + e] != lg[1][t * E + e];
      }
      std::set<int> a(ti[0].begin() + t * topk, ti[0].begin() + (t + 1) * topk);
      std::set<int> b(e_ids.begin() + t * topk, e_ids.begin() + (t + 1) * topk);
      set_bad += a != b;
      int emu[8];
      torch_cpu_topk(&lg[0][t * E], E, topk, emu);
      for (int j = 0; j < topk; ++j) emu_bad += emu[j] != e_ids[t * topk + j];
      // A boundary tie: the 8th largest logit also occurs outside the top 8.
      const float kth = lg[0][t * E + ti[0][t * topk + topk - 1]];
      int ge = 0;
      for (int e = 0; e < E; ++e) ge += lg[0][t * E + e] >= kth;
      tie_tokens += ge > topk;
      untied_bad += ge <= topk && a != b;
      for (int j = 0; j < topk; ++j) {
        order_bad += ti[0][t * topk + j] != e_ids[t * topk + j];
        rank_diff += ti[0][t * topk + j] != ti[1][t * topk + j];
        // weight of the same expert id in the reference
        for (int jj = 0; jj < topk; ++jj)
          if (e_ids[t * topk + jj] == ti[0][t * topk + j] && a == b)
            c_w.add(tw[0][t * topk + j], bf(e_w[t * topk + jj]), 0, 8e-3);
      }
      c_sg.add(sg[0][t], rbf(1.0f / (1.0f + std::exp(-bf(e_sgl[t])))), 0, 4e-3);
    }
    double amax_out = 0, amax_sh = 0, amax_ro = 0;
    for (size_t i = 0; i < sum_out.size(); ++i) {
      amax_out = std::max(amax_out, static_cast<double>(std::abs(bf(e_out[i]))));
      amax_sh = std::max(amax_sh, static_cast<double>(std::abs(bf(e_sh[i]))));
      amax_ro = std::max(amax_ro, static_cast<double>(std::abs(bf(e_ro[i]))));
    }
    // Tolerance: the reference dequantises the experts to bf16 and rounds every intermediate to
    // bf16 (gate/up, act, down, per-expert index_add); we keep fp32 in the kernels.
    for (size_t i = 0; i < sum_out.size(); ++i) {
      c_out.add(sum_out[i], bf(e_out[i]), 0.01 * amax_out, 0.02);
      c_sh.add(sum_sh[i], bf(e_sh[i]), 0.01 * amax_sh, 0.02);
      c_ro.add(sum_ro[i], bf(e_ro[i]), 0.01 * amax_ro, 0.02);
    }
    std::printf("  router logits bit-exact %d / %d, rank0 vs rank1 diffs %d\n", lg_exact, T * E, rank_diff);
    std::printf("  top-k (ties to lower id): set mismatches %d (tokens with a tie at the top-k boundary %d,"
                " mismatches without one %d), order mismatches %d\n", set_bad, tie_tokens, untied_bad, order_bad);
    std::printf("  torch CPU top-k emulated on our logits: %d id mismatches vs the reference\n", emu_bad);
    c_lg.print("router logits");
    c_w.print("top-k weights");
    c_sg.print("shared gate");
    c_sh.print("shared out (ungated)");
    c_ro.print("routed out (ref route)");
    c_out.print("moe out (ref route)");
    std::printf("  (max |ref|: out %.3g, shared %.3g, routed %.3g)\n", amax_out, amax_sh, amax_ro);
    ok &= untied_bad == 0 && emu_bad == 0 && rank_diff == 0 && c_lg.ok() && c_w.ok() && c_sg.ok() && c_sh.ok() && c_ro.ok() && c_out.ok();
    sycl::free(dx, q), sycl::free(dtw, q), sycl::free(dti, q), sycl::free(dsh, q), sycl::free(dlg, q);
    sycl::free(dsg, q), sycl::free(dout, q), sycl::free(gws, q), sycl::free(mws, q);
  }
  for (auto& w : rw) {
    sycl::free(w.wcat, q), sycl::free(w.wdown, q), sycl::free(w.w13, q), sycl::free(w.s13, q);
    sycl::free(w.w2, q), sycl::free(w.s2, q);
  }
  std::printf(ok ? "ORACLE OK\n" : "ORACLE FAILED\n");
  return ok ? 0 : 1;
}

// ------------------------------------------------------------------------------------------------
int timing(sycl::queue& q, int iters) {
  std::mt19937 g(7);
  constexpr int L = 30;  // layer copies so weights come from VRAM, not L2
  crocinfer::MoeGlueShape s{};
  const int Ncat = s.E + 2 * s.Is + 1, N2 = 512;
  const size_t wc = static_cast<size_t>(Ncat) * s.K, wd = static_cast<size_t>(s.H) * s.Is;
  auto hw = rand_bf16(g, wc + wd, 0.03f);
  auto* dwc = sycl::malloc_device<uint16_t>(wc * L, q);
  auto* dwd = sycl::malloc_device<uint16_t>(wd * L, q);
  for (int l = 0; l < L; ++l) {
    q.memcpy(dwc + wc * l, hw.data(), wc * 2);
    q.memcpy(dwd + wd * l, hw.data() + wc, wd * 2);
  }
  // One expert set (384 MiB), random fp8 without NaN patterns.
  const size_t n13 = static_cast<size_t>(s.E) * s.K * N2, n2 = static_cast<size_t>(s.E) * (N2 / 2) * s.H;
  std::vector<uint8_t> hb(n13);
  for (auto& b : hb) b = static_cast<uint8_t>(g()) & 0xB7u;
  auto* w13 = tu::upload(q, hb);
  hb.resize(n2);
  auto* w2 = tu::upload(q, hb);
  std::vector<float> hs(static_cast<size_t>(s.E) * 16 * 4, 0.01f);
  auto* s13 = tu::upload(q, hs);
  hs.assign(static_cast<size_t>(s.E) * 2 * 16, 0.01f);
  auto* s2 = tu::upload(q, hs);
  auto xs = rand_bf16(g, static_cast<size_t>(L) * 8 * s.K, 1.f);
  auto* dx = tu::upload(q, xs);
  auto* dtw = sycl::malloc_device<float>(64, q);
  auto* dti = sycl::malloc_device<int32_t>(64, q);
  auto* dsh = sycl::malloc_device<float>(8 * s.H, q);
  auto* dout = sycl::malloc_device<uint16_t>(8 * s.H, q);
  s.M = 8;
  crocinfer::MoeDecodeShape ms8{8, s.K, N2, s.H, s.E, s.topk};
  void* gws = sycl::malloc_device(crocinfer::moe_glue_workspace_bytes(s), q);
  auto* mws = static_cast<float*>(sycl::malloc_device(crocinfer::moe_decode_workspace_bytes(ms8), q));
  // lm_head-sized and router-sized plain GEMVs
  const size_t nlm = static_cast<size_t>(124160) * 2048;
  auto* dlm = sycl::malloc_device<uint16_t>(nlm, q);
  q.memset(dlm, 0, nlm * 2);
  auto* dly = sycl::malloc_device<float>(static_cast<size_t>(8) * 124160, q);
  q.wait();
  tu::warm_up(q);

  std::printf("device us (median of %d; per-kernel sum, eager)\n", iters);
  std::printf("  M   lm_head   glue: gemv1  route  gemv2  sum   | moe_decode+add   block\n");
  for (int M = 1; M <= 8; ++M) {
    s.M = M;
    crocinfer::MoeDecodeShape ms{M, s.K, N2, s.H, s.E, s.topk};
    std::vector<double> t_lm, t1, t2, t3, tg, tm;
    for (int it = 0; it < iters; ++it) {
      crocinfer::GemvBf16 d{};
      d.M = M, d.K = 2048, d.N = 124160, d.x = dx, d.ldx = 2048, d.w = dlm, d.y = dly, d.ldy = 124160;
      t_lm.push_back(tu::event_us(crocinfer::gemv_bf16(q, d)));
      for (int l = 0; l < L; ++l) {
        sycl::event ev[3], mev[3];
        crocinfer::MoeGlueArgs a{dx + static_cast<size_t>(l) * 8 * s.K, s.K, dwc + wc * l, dwd + wd * l, dtw, dti, dsh, gws};
        crocinfer::moe_glue(q, s, a, ev);
        crocinfer::MoeDecodeArgs ma{dout, a.x, nullptr, w13, s13, w2, s2, dtw, dti, mws};
        ma.add = dsh;
        crocinfer::moe_decode(q, ms, ma, mev).wait();
        t1.push_back(tu::event_us(ev[0]));
        t2.push_back(tu::event_us(ev[1]));
        t3.push_back(tu::event_us(ev[2]));
        tg.push_back(tu::event_us(ev[0]) + tu::event_us(ev[1]) + tu::event_us(ev[2]));
        tm.push_back(tu::event_us(mev[0]) + tu::event_us(mev[1]) + tu::event_us(mev[2]));
      }
    }
    std::printf("  %d   %7.1f        %5.1f  %5.1f  %5.1f  %5.1f |      %6.1f      %6.1f\n", M, tu::median(t_lm),
                tu::median(t1), tu::median(t2), tu::median(t3), tu::median(tg), tu::median(tm),
                tu::median(tg) + tu::median(tm));
  }
  return 0;
}

// moe_decode at M tokens whose top-8 sets draw from a pool of D distinct experts: the cost of
// reading an expert once per (token, expert) row instead of once per distinct expert.
int pool(sycl::queue& q, int iters) {
  std::mt19937 g(11);
  const int K = 2048, N2 = 512, H = 2048, E = 256, topk = 8;
  const size_t n13 = static_cast<size_t>(E) * K * N2, n2 = static_cast<size_t>(E) * (N2 / 2) * H;
  std::vector<uint8_t> hb(n13);
  for (auto& b : hb) b = static_cast<uint8_t>(g()) & 0xB7u;
  auto* w13 = tu::upload(q, hb);
  hb.resize(n2);
  auto* w2 = tu::upload(q, hb);
  std::vector<float> hs(static_cast<size_t>(E) * 16 * 4, 0.01f);
  auto* s13 = tu::upload(q, hs);
  hs.assign(static_cast<size_t>(E) * 2 * 16, 0.01f);
  auto* s2 = tu::upload(q, hs);
  auto xs = rand_bf16(g, 8 * K, 1.f);
  auto* dx = tu::upload(q, xs);
  auto* dtw = sycl::malloc_device<float>(64, q);
  auto* dti = sycl::malloc_device<int32_t>(64, q);
  auto* dout = sycl::malloc_device<uint16_t>(8 * H, q);
  crocinfer::MoeDecodeShape ms8{8, K, N2, H, E, topk};
  auto* mws = static_cast<float*>(sycl::malloc_device(crocinfer::moe_decode_dedup_workspace_bytes(ms8), q));
  auto* dout2 = sycl::malloc_device<uint16_t>(8 * H, q);
  std::vector<float> tw(64);
  for (auto& w : tw) w = rbf(0.05f + 0.2f * static_cast<float>(g() % 1000) / 1000.f);
  q.memcpy(dtw, tw.data(), 64 * 4).wait();
  tu::warm_up(q);
  const double mb_per_expert = (static_cast<double>(K) * N2 + static_cast<double>(N2 / 2) * H) / 1e6;
  std::printf("moe_decode vs moe_decode_dedup, per-rank shapes; top-8 sets drawn from a pool of D experts\n"
              "(device us, median; dedup output compared bit for bit)\n");
  bool ok = true;
  for (int M : {1, 2, 4, 8}) {
    for (int D : {8, 16, 24, 32, 48, 64}) {
      if (D > 8 * M || (M == 1 && D != 8)) continue;
      std::vector<double> t, td, tp[4], to[3];
      size_t diff = 0;
      for (int it = 0; it < iters; ++it) {
        // D experts at random (so each iteration streams fresh weights), each token picks 8 of them
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), g);
        std::vector<int32_t> ids(M * topk);
        for (int m = 0; m < M; ++m) {
          std::vector<int> pl(all.begin(), all.begin() + D);
          // make sure every pool expert is used: token m takes experts (m * 8 + j) % D first
          for (int j = 0; j < topk; ++j) ids[m * topk + j] = pl[(m * topk + j) % D];
          std::sort(ids.begin() + m * topk, ids.begin() + (m + 1) * topk);
          if (std::unique(ids.begin() + m * topk, ids.begin() + (m + 1) * topk) != ids.begin() + (m + 1) * topk) {
            std::shuffle(pl.begin(), pl.end(), g);
            std::copy(pl.begin(), pl.begin() + topk, ids.begin() + m * topk);
          }
        }
        q.memcpy(dti, ids.data(), ids.size() * 4).wait();
        crocinfer::MoeDecodeShape ms{M, K, N2, H, E, topk};
        crocinfer::MoeDecodeArgs ma{dout, dx, nullptr, w13, s13, w2, s2, dtw, dti, mws};
        sycl::event ev[3];
        crocinfer::moe_decode(q, ms, ma, ev).wait();
        t.push_back(tu::event_us(ev[0]) + tu::event_us(ev[1]) + tu::event_us(ev[2]));
        ma.out = dout2;
        sycl::event ed[4];
        crocinfer::moe_decode_dedup(q, ms, ma, ed).wait();
        td.push_back(tu::event_us(ed[0]) + tu::event_us(ed[1]) + tu::event_us(ed[2]) + tu::event_us(ed[3]));
        for (int i = 0; i < 4; ++i) tp[i].push_back(tu::event_us(ed[i]));
        for (int i = 0; i < 3; ++i) to[i].push_back(tu::event_us(ev[i]));
        auto o1 = tu::download(q, dout, static_cast<size_t>(M) * H);
        auto o2 = tu::download(q, dout2, static_cast<size_t>(M) * H);
        for (size_t i = 0; i < o1.size(); ++i) diff += o1[i] != o2[i];
      }
      ok &= diff == 0;
      std::printf("  M %d  D %2d  rows %2d: %6.1f us  dedup %6.1f us  (diffs %zu)  floor at 600 GB/s: rows %6.1f, distinct %6.1f\n",
                  M, D, M * topk, tu::median(t), tu::median(td), diff, M * topk * mb_per_expert / 0.6,
                  D * mb_per_expert / 0.6);
      if (getenv("CROCINFER_PARTS"))
        std::printf("      parts: decode %.1f / %.1f / %.1f   dedup plan %.1f gate_up %.1f down %.1f sum %.1f\n",
                    tu::median(to[0]), tu::median(to[1]), tu::median(to[2]), tu::median(tp[0]), tu::median(tp[1]),
                    tu::median(tp[2]), tu::median(tp[3]));
    }
  }
  std::printf(ok ? "DEDUP MATCHES\n" : "DEDUP MISMATCH\n");
  return ok ? 0 : 1;
}

// Config sweep for the glue / lm_head GEMV shapes (30 weight copies so they stream from VRAM).
int sweep(sycl::queue& q, int iters) {
  std::mt19937 g(9);
  struct Shape { int N, K; } shapes[] = {{769, 2048}, {2048, 256}, {124160, 2048}};
  const crocinfer::GemvBf16Config cfgs[] = {{1, 8}, {1, 4}, {2, 2}, {1, 1}, {2, 1}, {4, 1}};
  auto xs = rand_bf16(g, 8 * 2048, 1.f);
  auto* dx = tu::upload(q, xs);
  auto* dy = sycl::malloc_device<float>(8 * 124160, q);
  tu::warm_up(q);
  for (auto sh : shapes) {
    const size_t n = static_cast<size_t>(sh.N) * sh.K;
    const int L = n > (64u << 20) ? 1 : 30;
    auto* dw = sycl::malloc_device<uint16_t>(n * L, q);
    q.memset(dw, 0, n * L * 2).wait();
    for (int M : {1, 4, 8}) {
      std::printf("N %6d K %4d M %d:", sh.N, sh.K, M);
      for (auto c : cfgs) {
        crocinfer::GemvBf16 d{};
        d.M = M, d.K = sh.K, d.N = sh.N, d.x = dx, d.ldx = 2048, d.y = dy, d.ldy = sh.N;
        if (!crocinfer::gemv_bf16_supported(d, c)) {
          std::printf("  rs%d/ksw%d    -  ", c.rs, c.ksw);
          continue;
        }
        std::vector<double> t;
        for (int it = 0; it < iters; ++it)
          for (int l = 0; l < L; ++l) {
            d.w = dw + n * l;
            t.push_back(tu::event_us(crocinfer::gemv_bf16(q, d, c)));
          }
        std::printf("  rs%d/ksw%d %6.1f", c.rs, c.ksw, tu::median(t));
      }
      std::printf("   (choose: rs%d/ksw%d)\n", crocinfer::gemv_bf16_choose({M, sh.K, sh.N}).rs, crocinfer::gemv_bf16_choose({M, sh.K, sh.N}).ksw);
    }
    sycl::free(dw, q);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (mode == "oracle") return oracle(q, argc > 2 ? argv[2] : "build/oracle");
  if (mode == "pool") return pool(q, argc > 2 ? std::atoi(argv[2]) : 20);
  if (mode == "sweep") return sweep(q, argc > 2 ? std::atoi(argv[2]) : 3);
  if (mode == "time") return timing(q, argc > 2 ? std::atoi(argv[2]) : 5);
  return check(q);
}

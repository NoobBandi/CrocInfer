// SPDX-License-Identifier: Apache-2.0
// lm_candidates + lm_sample (two vocab-split ranks on one device) against a CPU reference over the
// full 248320-entry vocab, and the lm_head GEMV + greedy pick against the HF oracle.
//
//   test_lm_sample check          random tie-heavy logits: records, greedy, sampling, flags, a
//                                 frequency test of the draws
//   test_lm_sample oracle [dir]   decode step 1 of the oracle (tests/oracle/export_cases.py output)
//   test_lm_sample time [iters]   lm_head GEMV, candidates (greedy / sampling) and sample kernels

#include "crocinfer/gemv_nk.h"
#include "crocinfer/lm_sample.h"
#include "test_util.h"

#include <cmath>
#include <cstdlib>
#include <numeric>
#include <random>

using tu::bf;
using tu::rbf;
using tu::tobf;

namespace {

constexpr int NR = 124160;  // rows per rank
constexpr int V = 2 * NR;

uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// HF order over the whole vocab: temperature, top-k (ties kept), softmax, top-p, renormalise; the
// same counter-based draw as the kernel. Returns the token; *exact_set gets the kept-set size.
std::vector<int> sorted_ids(const float* lg) {
  std::vector<int> ord(V);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return lg[a] > lg[b]; });
  return ord;
}

int ref_sample(const float* lg, const std::vector<int>& ord, const crocinfer::LmSampleParams& p, int m, int* kept_n) {
  if (p.greedy()) return ord[0];
  const float T = p.temperature;
  const float s0 = lg[ord[0]] / T;
  int K = V;
  double denom = 0;
  if (p.min_p > 0.0f) {  // vLLM order: min_p before top-k / top-p
    const float thr = s0 + std::log(p.min_p);
    K = 1;
    while (K < V && lg[ord[K]] / T >= thr) ++K;
  }
  if (p.top_k > 0) {
    const float kth = lg[ord[std::min(p.top_k, V) - 1]];
    int Kk = 0;
    while (Kk < V && lg[ord[Kk]] >= kth) ++Kk;
    K = std::min(K, Kk);
  }
  for (int i = 0; i < K; ++i) denom += std::exp(static_cast<double>(lg[ord[i]] / T - s0));
  int K2 = K;
  double kept = 0;
  if (p.top_p < 1.0f) {
    double before = 0;
    K2 = 0;
    while (K2 < K && (K2 == 0 || before < p.top_p)) before += std::exp(static_cast<double>(lg[ord[K2]] / T - s0)) / denom, ++K2;
    kept = before;
  } else {
    for (int i = 0; i < K; ++i) kept += std::exp(static_cast<double>(lg[ord[i]] / T - s0)) / denom;
  }
  const uint64_t z = mix64(p.seed + 0x9E3779B97F4A7C15ull * (p.step * 64u + static_cast<uint64_t>(m) + 1u));
  const double u = static_cast<double>(z >> 40) / 16777216.0;
  double cum = 0;
  int pick = K2 - 1;
  for (int i = 0; i < K2; ++i) {
    cum += std::exp(static_cast<double>(lg[ord[i]] / T - s0)) / denom;
    if (cum > u * kept) {
      pick = i;
      break;
    }
  }
  *kept_n = K2;
  return ord[pick];
}

struct Dev {
  sycl::queue& q;
  int M;
  float* logits;  // [2][M][NR]
  uint32_t* rec;  // [2][M][words]
  void* ws;
  int32_t* tok;
  uint32_t* fl;
  Dev(sycl::queue& qq, int m) : q(qq), M(m) {
    logits = sycl::malloc_device<float>(static_cast<size_t>(2) * M * NR, q);
    rec = sycl::malloc_device<uint32_t>(static_cast<size_t>(2) * M * crocinfer::kLmRecordWords, q);
    ws = sycl::malloc_device(2 * crocinfer::lm_candidates_workspace_bytes(M, NR), q);
    tok = sycl::malloc_device<int32_t>(M, q);
    fl = sycl::malloc_device<uint32_t>(M, q);
  }
  ~Dev() {
    sycl::free(logits, q), sycl::free(rec, q), sycl::free(ws, q), sycl::free(tok, q), sycl::free(fl, q);
  }
  uint32_t* recr(int r) { return rec + static_cast<size_t>(r) * M * crocinfer::kLmRecordWords; }
  // Both ranks' candidates, then the sample on the pair of records.
  void run(const crocinfer::LmSampleParams& p, sycl::event* ev = nullptr) {
    for (int r = 0; r < 2; ++r) {
      crocinfer::LmCandArgs a{};
      a.M = M, a.N = NR, a.logits = logits + static_cast<size_t>(r) * M * NR, a.ld = NR, a.id_base = r * NR;
      a.record = recr(r);
      a.workspace = static_cast<char*>(ws) + r * crocinfer::lm_candidates_workspace_bytes(M, NR);
      crocinfer::lm_candidates(q, a, p, ev ? ev + 2 * r : nullptr);
    }
    sycl::event e = crocinfer::lm_sample(q, M, recr(0), recr(1), p, tok, fl);
    if (ev) ev[4] = e;
    e.wait();
  }
};

// Host logits [M][V] -> device layout [rank][M][NR].
void upload_logits(Dev& d, const std::vector<float>& lg) {
  std::vector<float> h(lg.size());
  for (int r = 0; r < 2; ++r)
    for (int m = 0; m < d.M; ++m)
      std::copy(lg.begin() + static_cast<size_t>(m) * V + r * NR, lg.begin() + static_cast<size_t>(m) * V + (r + 1) * NR,
                h.begin() + (static_cast<size_t>(r) * d.M + m) * NR);
  d.q.memcpy(d.logits, h.data(), h.size() * 4).wait();
}

int check(sycl::queue& q) {
  bool ok = true;
  const int M = 4;
  Dev d(q, M);
  std::mt19937 g(42);
  // Tie-heavy bf16 logits: coarse values, a few planted ties at the top across the rank split.
  std::normal_distribution<float> nd(0.f, 2.5f);
  std::vector<float> lg(static_cast<size_t>(M) * V);
  for (auto& v : lg) v = rbf(nd(g));
  for (int m = 0; m < M; ++m) {
    float* row = &lg[static_cast<size_t>(m) * V];
    const float top = 16.0f + m;
    row[NR + 5] = top, row[77] = top, row[NR - 1] = top - 0.5f;  // tie for the max across ranks
    for (int i = 0; i < 30; ++i) row[(i * 7919 + m * 104729) % V] = top - 0.25f * (i % 6);
  }
  upload_logits(d, lg);

  // 1. records: each rank's top 64 (value desc, id asc), max, sum exp at T = 0.7
  crocinfer::LmSampleParams sp{};
  sp.temperature = 0.7f;
  sp.top_k = 0;  // the record carries the full-vocab sum only when top-k is disabled
  d.run(sp);
  auto rec = tu::download(q, d.rec, static_cast<size_t>(2) * M * crocinfer::kLmRecordWords);
  int rec_bad = 0;
  tu::Cmp csum;
  for (int r = 0; r < 2; ++r)
    for (int m = 0; m < M; ++m) {
      const float* row = &lg[static_cast<size_t>(m) * V + r * NR];
      std::vector<int> ord(NR);
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return row[a] > row[b]; });
      const uint32_t* rc = &rec[(static_cast<size_t>(r) * M + m) * crocinfer::kLmRecordWords];
      for (int j = 0; j < crocinfer::kLmCand; ++j) {
        float v;
        std::memcpy(&v, &rc[4 + j], 4);
        rec_bad += v != row[ord[j]] || static_cast<int>(rc[4 + crocinfer::kLmCand + j]) != r * NR + ord[j];
      }
      double s = 0;
      for (int i = 0; i < NR; ++i) s += std::exp((static_cast<double>(row[i]) - row[ord[0]]) / sp.temperature);
      float gs;
      std::memcpy(&gs, &rc[1], 4);
      csum.add(gs, s, 0, 1e-4);
    }
  std::printf("records: %d mismatches in rank top-%d lists\n", rec_bad, crocinfer::kLmCand);
  csum.print("rank sum exp");
  ok &= rec_bad == 0 && csum.ok();

  // 2. token choice over parameter sets and steps
  struct Case {
    float T;
    int k;
    float p;
    float min_p = 0.0f;
  } cases[] = {{0.f, 20, 0.95f}, {1.0f, 20, 0.95f}, {0.7f, 20, 0.8f}, {1.5f, 50, 1.0f}, {1.0f, 1, 0.95f},
               {1.0f, 0, 0.5f}, {1.0f, 64, 0.99f}, {2.0f, 30, 0.3f}, {5.0f, 0, 0.95f}, {1.0f, 100, 0.99f},
               // min_p (NemoChonk's recommended T 1, top_p 1, min_p 0.005), alone and with top-k / top-p
               {1.0f, 0, 1.0f, 0.005f}, {1.0f, 0, 1.0f, 0.05f}, {0.7f, 20, 0.9f, 0.01f}, {2.0f, 0, 0.95f, 0.1f}};
  std::vector<std::vector<int>> ords;
  for (int m = 0; m < M; ++m) ords.push_back(sorted_ids(&lg[static_cast<size_t>(m) * V]));
  for (auto c : cases) {
    int bad = 0, n = 0, approx = 0, approx_needed = 0;
    for (uint64_t step = 0; step < 40; ++step) {
      crocinfer::LmSampleParams p{};
      p.temperature = c.T, p.top_k = c.k, p.top_p = c.p, p.min_p = c.min_p, p.seed = 1234, p.step = step;
      d.run(p);
      auto tok = tu::download(q, d.tok, M);
      auto fl = tu::download(q, d.fl, M);
      for (int m = 0; m < M; ++m) {
        int kept = 0;
        const int ref = ref_sample(&lg[static_cast<size_t>(m) * V], ords[m], p, m, &kept);
        approx += fl[m] & 1u;
        approx_needed += kept > 2 * crocinfer::kLmCand - 8;  // kept set close to / past the candidates
        if (!(fl[m] & 1u)) bad += tok[m] != ref;
        ++n;
      }
    }
    std::printf("T %.1f top_k %2d top_p %.2f min_p %.3f: %d / %d tokens differ from the full-vocab reference "
                "(exact-flagged), %d flagged approximate\n", c.T, c.k, c.p, c.min_p, bad, n, approx);
    ok &= bad == 0;
  }

  // 3. draw frequencies at T = 1, top_k 20, top_p 0.95 vs the reference probabilities of row 0
  {
    std::vector<int> cnt(V, 0);
    const int draws = 1500;
    for (int s = 0; s < draws / M; ++s) {
      crocinfer::LmSampleParams p{};
      p.seed = 99, p.step = static_cast<uint64_t>(s), p.temperature = 3.0f, p.top_k = 20, p.top_p = 0.95f;
      d.run(p);
      auto tok = tu::download(q, d.tok, M);
      for (int m = 0; m < M; ++m) cnt[tok[m]] += m == 0 ? 1 : 0;
    }
    // reference probabilities for row 0 (top-k 20 incl. ties, then top-p)
    const float* row = &lg[0];
    const std::vector<int>& ord = ords[0];
    const float kth = row[ord[19]];
    int K = 0;
    while (row[ord[K]] >= kth) ++K;
    std::vector<double> pr(K);
    double den = 0;
    for (int i = 0; i < K; ++i) den += pr[i] = std::exp((row[ord[i]] - row[ord[0]]) / 3.0);
    double before = 0;
    int K2 = 0;
    while (K2 < K && (K2 == 0 || before < 0.95)) before += pr[K2] / den, ++K2;
    const int nd0 = draws / M;
    double worst = 0;
    for (int i = 0; i < K2; ++i) {
      const double e = nd0 * (pr[i] / den) / before;
      const double z = (cnt[ord[i]] - e) / std::sqrt(std::max(e, 1.0));
      worst = std::max(worst, std::abs(z));
    }
    int outside = 0;
    for (int i = K2; i < V; ++i) outside += cnt[ord[i]];
    std::printf("frequency test (%d draws, %d kept tokens): worst |z| %.2f, draws outside the kept set %d\n", nd0, K2,
                worst, outside);
    ok &= worst < 4.5 && outside == 0;
  }

  // 4. speculative rows: with a draft d the row keeps d with probability p(d) and otherwise draws p
  //    without d, so the token frequencies must still follow p (drafts: the top token, the third one,
  //    and a token outside the kept set), on the tie-heavy rows and on rows with a clear leader
  for (const bool peaked : {false, true}) {
    const float temp = peaked ? 1.0f : 3.0f;
    std::vector<float> lgp = lg;
    if (peaked) {
      for (int m = 0; m < M; ++m) {
        float* r = &lgp[static_cast<size_t>(m) * V];
        const std::vector<int>& o = ords[m];
        r[o[0]] = r[o[0]] + 2.5f, r[o[2]] = r[o[2]] + 1.0f;
      }
    }
    upload_logits(d, lgp);
    const float* row = &lgp[0];
    const std::vector<int> ord = sorted_ids(row);
    const float kth = row[ord[19]];
    int K = 0;
    while (row[ord[K]] >= kth) ++K;
    std::vector<double> pr(K);
    double den = 0;
    for (int i = 0; i < K; ++i) den += pr[i] = std::exp((row[ord[i]] - row[ord[0]]) / static_cast<double>(temp));
    double before = 0;
    int K2 = 0;
    while (K2 < K && (K2 == 0 || before < 0.95)) before += pr[K2] / den, ++K2;
    int32_t* draft = sycl::malloc_device<int32_t>(M, q);
    for (int which : {0, 2, -1}) {
      const int32_t dtok = which >= 0 ? ord[which] : ord[K2 + 5];
      std::vector<int32_t> dh(M, dtok);
      q.memcpy(draft, dh.data(), M * 4).wait();
      std::vector<int> cnt(V, 0);
      const int n = 2000;
      int acc = 0;
      for (int s = 0; s < n; ++s) {
        crocinfer::LmSampleParams p{};
        p.seed = 7, p.step = static_cast<uint64_t>(s), p.temperature = temp, p.top_k = 20, p.top_p = 0.95f;
        p.draft = draft, p.n_draft = M - 1;
        d.run(p);
        const int t = tu::download(q, d.tok, M)[0];
        ++cnt[t];
        acc += t == dtok;
      }
      double worst = 0;
      for (int i = 0; i < K2; ++i) {
        const double e = n * (pr[i] / den) / before;
        worst = std::max(worst, std::abs((cnt[ord[i]] - e) / std::sqrt(std::max(e, 1.0))));
      }
      int outside = 0;
      for (int i = K2; i < V; ++i) outside += cnt[ord[i]];
      const double pd = which >= 0 ? (pr[which] / den) / before : 0.0;
      const double zacc = (acc - n * pd) / std::sqrt(std::max(n * pd * (1 - pd), 1.0));
      std::printf("speculative row, T %.1f, draft = %s: kept %d / %d (p(d) %.3f, z %.2f), worst |z| %.2f, outside %d\n",
                  temp, which == 0 ? "top token " : which == 2 ? "third token" : "outside   ", acc, n, pd, zacc, worst, outside);
      ok &= worst < 4.5 && outside == 0 && std::abs(zacc) < 4.5;
    }
    sycl::free(draft, q);
  }
  upload_logits(d, lg);

  // 5. per-row settings (batched decode): row m samples with rows[m] and draws as row 0 would, so
  //    it must match the reference of its own settings at m = 0, greedy rows included
  {
    const int nc = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    crocinfer::LmRowParams* rows = sycl::malloc_device<crocinfer::LmRowParams>(M, q);
    int bad = 0, n = 0, approx = 0;
    for (uint32_t step = 0; step < 40; ++step) {
      std::vector<crocinfer::LmRowParams> hr(M);
      std::vector<crocinfer::LmSampleParams> rp(M);
      for (int m = 0; m < M; ++m) {
        const Case& c = cases[(m * 5 + step) % nc];
        const uint64_t seed = 0x1234567890ull * (m + 1);
        hr[m] = {c.T, c.p, c.min_p, c.k, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32), step + 7 * m, 0};
        rp[m].temperature = c.T, rp[m].top_k = c.k, rp[m].top_p = c.p, rp[m].min_p = c.min_p;
        rp[m].seed = seed, rp[m].step = step + 7 * m;
      }
      q.memcpy(rows, hr.data(), M * sizeof(hr[0])).wait();
      crocinfer::LmSampleParams p{};
      p.temperature = 1.0f, p.top_k = 0, p.rows = rows;  // cover every row: candidates and sums
      d.run(p);
      auto tok = tu::download(q, d.tok, M);
      auto fl = tu::download(q, d.fl, M);
      for (int m = 0; m < M; ++m) {
        int kept = 0;
        const int ref = ref_sample(&lg[static_cast<size_t>(m) * V], ords[m], rp[m], 0, &kept);
        approx += fl[m] & 1u;
        if (!(fl[m] & 1u)) bad += tok[m] != ref;
        ++n;
      }
    }
    sycl::free(rows, q);
    std::printf("per-row settings: %d / %d tokens differ from the reference (exact-flagged), %d flagged approximate\n",
                bad, n, approx);
    ok &= bad == 0;
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}

int oracle(sycl::queue& q, const std::string& dir) {
  const std::string d0 = dir + "/lm_decode1/";
  auto x = tu::read_file<uint16_t>(d0 + "r0/x.bin", 2048);
  auto top20 = tu::read_file<int32_t>(d0 + "exp_top20.bin", 20);
  Dev d(q, 1);
  auto* dx = tu::upload(q, x);
  std::vector<float> exp_all(V);
  for (int r = 0; r < 2; ++r) {
    const std::string dr = d0 + "r" + std::to_string(r) + "/";
    auto w = tu::read_file<uint16_t>(dr + "w.bin", static_cast<size_t>(NR) * 2048);
    auto e = tu::read_file<float>(dr + "exp_logits.bin", NR);
    std::copy(e.begin(), e.end(), exp_all.begin() + r * NR);
    auto* dw = tu::upload(q, w);
    crocinfer::GemvBf16 gd{};
    gd.M = 1, gd.K = 2048, gd.N = NR, gd.x = dx, gd.ldx = 2048, gd.w = dw, gd.y = d.logits + static_cast<size_t>(r) * NR;
    gd.ldy = NR, gd.round_bf16 = true;
    crocinfer::gemv_bf16(q, gd).wait();
    sycl::free(dw, q);
  }
  auto lg = tu::download(q, d.logits, V);
  tu::Cmp c;
  size_t exact = 0;
  for (int i = 0; i < V; ++i) {
    c.add(lg[i], exp_all[i], 1e-2, 8e-3);  // one bf16 ulp flips from the summation order
    exact += lg[i] == exp_all[i];
  }
  std::printf("oracle lm_head decode1: logits bit-exact %zu / %d\n", exact, V);
  c.print("logits (bf16)");
  crocinfer::LmSampleParams g{};
  g.temperature = 0.0f;
  d.run(g);
  const int tok = tu::download(q, d.tok, 1)[0];
  crocinfer::LmSampleParams s{};
  s.temperature = 1.0f;
  d.run(s);
  auto rec = tu::download(q, d.rec, static_cast<size_t>(2) * crocinfer::kLmRecordWords);
  // merged top 20 of the two records (same order rule as the oracle: value desc, lower id first)
  std::vector<std::pair<float, int>> all;
  for (int r = 0; r < 2; ++r)
    for (int j = 0; j < crocinfer::kLmCand; ++j) {
      float v;
      std::memcpy(&v, &rec[r * crocinfer::kLmRecordWords + 4 + j], 4);
      all.push_back({v, static_cast<int>(rec[r * crocinfer::kLmRecordWords + 4 + crocinfer::kLmCand + j])});
    }
  std::stable_sort(all.begin(), all.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  int top_bad = 0;
  for (int i = 0; i < 20; ++i) top_bad += all[i].second != top20[i];
  std::printf("  greedy token %d (oracle %d), top-20 id mismatches %d\n", tok, top20[0], top_bad);
  const bool ok = c.ok() && tok == top20[0] && top_bad == 0;
  sycl::free(dx, q);
  std::printf(ok ? "ORACLE OK\n" : "ORACLE FAILED\n");
  return ok ? 0 : 1;
}

int timing(sycl::queue& q, int iters) {
  std::mt19937 g(5);
  std::normal_distribution<float> nd(0.f, 2.5f);
  tu::warm_up(q);
  std::printf("device us (median of %d)\n  M   cand greedy (block+rank, per rank)   cand sample   sample\n", iters);
  for (int M : {1, 2, 4, 8}) {
    Dev d(q, M);
    std::vector<float> lg(static_cast<size_t>(M) * V);
    for (auto& v : lg) v = rbf(nd(g));
    upload_logits(d, lg);
    std::vector<double> tg, ts, tsm, tb;
    for (int it = 0; it < iters; ++it) {
      sycl::event ev[5];
      crocinfer::LmSampleParams p{};
      p.temperature = 0.f;
      d.run(p, ev);
      tg.push_back(tu::event_us(ev[0]) + tu::event_us(ev[1]));
      p.temperature = 1.f, p.step = it;
      d.run(p, ev);
      ts.push_back(tu::event_us(ev[0]) + tu::event_us(ev[1]));
      tb.push_back(tu::event_us(ev[0]));
      tsm.push_back(tu::event_us(ev[4]));
    }
    std::printf("  %d   %6.1f                              %6.1f (block %5.1f)  %5.1f\n", M, tu::median(tg), tu::median(ts),
                tu::median(tb), tu::median(tsm));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (mode == "oracle") return oracle(q, argc > 2 ? argv[2] : "build/oracle");
  if (mode == "time") return timing(q, argc > 2 ? std::atoi(argv[2]) : 10);
  return check(q);
}

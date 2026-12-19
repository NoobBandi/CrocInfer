// SPDX-License-Identifier: Apache-2.0
// QSA indexer (crocinfer::qsa_select) against a CPU reference of Qwen4ExpTextQSAIndexer: q norm + RoPE, raw
// key cache, pooled block keys (fp32 mean of 4 raw keys -> bf16 -> k_layernorm -> RoPE at the block
// start), relu-sum scores, top-512 blocks (ties to the lowest id) + the tail. Checks
//   1. incremental pooling from an empty cache, decoding 8 tokens per step across the 2048 edge;
//   2. single steps at long contexts (up to 256K) with M = 1..8, plus decode timings;
//   3. exact ties at the threshold go to the lowest block ids.
//
//   test_qsa [iters]
#include "crocinfer/attention.h"
#include "crocinfer/qsa.h"

#include "ref_util.h"

#include <cstdlib>
#include <iterator>
#include <numeric>
#include <string>

namespace {

using ref::r;
constexpr int Q = crocinfer::kQsaDim, NH = crocinfer::kQsaHeads, RD = crocinfer::kRopeDim, TOPB = crocinfer::kQsaTopBlocks;
constexpr int LDQK = (NH + 1) * Q;

void rope_row(float* y, const uint16_t* cs) {  // HF rotate_half RoPE on the first 64 dims, bf16 math
  float t[RD];
  for (int i = 0; i < RD; ++i) {
    const int f = i % (RD / 2);
    const float c = ref::bf(cs[f]), s = ref::bf(cs[RD / 2 + f]);
    const float partner = i < RD / 2 ? -y[i + RD / 2] : y[i - RD / 2];
    t[i] = r(r(y[i] * c) + r(partner * s));
  }
  for (int i = 0; i < RD; ++i) y[i] = t[i];
}

struct World {
  int cap;
  std::vector<uint16_t> rope;
  std::vector<uint16_t> keys;  // raw keys of every position [cap][128]
  std::vector<float> pooled;   // reference pooled keys [cap / 4][128]
  std::vector<float> qnw, knw;
  std::vector<uint16_t> qnw16, knw16;

  void pool_ref(int b) {
    float mean[Q], y[Q];
    for (int i = 0; i < Q; ++i) {
      float s = 0.f;
      for (int t = 0; t < 4; ++t) s += ref::bf(keys[(static_cast<size_t>(b) * 4 + t) * Q + i]);
      mean[i] = r(s * 0.25f);
    }
    ref::rmsnorm_group(mean, knw.data(), y, Q);
    rope_row(y, &rope[static_cast<size_t>(b) * 4 * RD]);
    std::copy(y, y + Q, &pooled[static_cast<size_t>(b) * Q]);
  }
};

struct Dev {
  sycl::queue& q;
  uint16_t *keys, *pooled, *rope, *qnw, *knw, *qk, *sq;
  float* scores;
  uint32_t *hist, *ctr;
  int32_t *state, *pos, *sel, *cnt;
  crocinfer::QsaDesc desc(int M, int cap) const {
    crocinfer::QsaDesc d;
    d.M = M;
    d.pos = pos;
    d.qk = qk;
    d.ldqk = LDQK;
    d.q_norm_w = qnw;
    d.k_norm_w = knw;
    d.rope = rope;
    d.keys = keys;
    d.pooled = pooled;
    d.capacity = cap;
    d.s = {sq, scores, hist, state, ctr};
    d.sel_blocks = sel;
    d.sel_ld = TOPB;
    d.sel_count = cnt;
    return d;
  }
};

struct StepCheck {
  long sel_mismatch = 0, sel_near_tie = 0, count_bad = 0;
  ref::Err pooled, scores;
};

// One decode step at positions p0 .. p0+M-1 with fresh random q; checks selection and pooling.
void step(sycl::queue& q, std::mt19937& g, World& w, Dev& dv, int p0, int M, StepCheck& ck, bool check_scores,
          std::vector<std::vector<int>>* sel_out = nullptr, std::vector<uint16_t>* qk_out = nullptr) {
  std::vector<uint16_t> qk(static_cast<size_t>(M) * LDQK);
  std::normal_distribution<float> nd(0.f, 1.5f);
  for (int m = 0; m < M; ++m) {
    for (int i = 0; i < NH * Q; ++i) qk[static_cast<size_t>(m) * LDQK + i] = ref::tobf(nd(g));
    for (int i = 0; i < Q; ++i) qk[static_cast<size_t>(m) * LDQK + NH * Q + i] = w.keys[static_cast<size_t>(p0 + m) * Q + i];
  }
  std::vector<int32_t> pos(M);
  std::iota(pos.begin(), pos.end(), p0);
  q.memcpy(dv.qk, qk.data(), qk.size() * 2);
  q.memcpy(dv.pos, pos.data(), pos.size() * 4).wait();
  crocinfer::qsa_select(q, dv.desc(M, w.cap)).wait();
  if (qk_out) *qk_out = qk;
  // reference: pooled keys of blocks completed in this step
  const int b_lo = p0 / 4, b_hi = (p0 + M) / 4;
  for (int b = b_lo; b < b_hi; ++b) w.pool_ref(b);
  if (b_hi > b_lo) {
    auto gp = ref::from_dev(q, dv.pooled + static_cast<size_t>(b_lo) * Q, static_cast<size_t>(b_hi - b_lo) * Q);
    for (size_t i = 0; i < gp.size(); ++i) ck.pooled.add(ref::bf(gp[i]), w.pooled[static_cast<size_t>(b_lo) * Q + i]);
  }
  auto gsel = ref::from_dev(q, dv.sel, static_cast<size_t>(M) * TOPB);
  auto gcnt = ref::from_dev(q, dv.cnt, M);
  const size_t ld = w.cap / 4;
  std::vector<float> gsc;
  if (check_scores) gsc = ref::from_dev(q, dv.scores, static_cast<size_t>(M) * ld);
  for (int m = 0; m < M; ++m) {
    const int p = p0 + m, nb = (p + 1) / 4;
    std::vector<int> want;
    if (nb <= TOPB) {
      want.resize(nb);
      std::iota(want.begin(), want.end(), 0);
    } else {
      float qq[NH][Q];
      for (int h = 0; h < NH; ++h) {
        std::vector<float> x(Q);
        for (int i = 0; i < Q; ++i) x[i] = ref::bf(qk[static_cast<size_t>(m) * LDQK + h * Q + i]);
        ref::rmsnorm_group(x.data(), w.qnw.data(), qq[h], Q);
        rope_row(qq[h], &w.rope[static_cast<size_t>(p) * RD]);
      }
      std::vector<double> sc(nb);
      for (int b = 0; b < nb; ++b) {
        double tot = 0;
        for (int h = 0; h < NH; ++h) {
          double d = 0;
          for (int i = 0; i < Q; ++i) d += static_cast<double>(qq[h][i]) * w.pooled[static_cast<size_t>(b) * Q + i];
          tot += d > 0 ? d : 0;
        }
        sc[b] = tot / std::sqrt(128.0);
        if (check_scores) ck.scores.add(gsc[static_cast<size_t>(m) * ld + b], static_cast<float>(sc[b]));
      }
      std::vector<int> idx(nb);
      std::iota(idx.begin(), idx.end(), 0);
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
      const double thr = sc[idx[TOPB - 1]];
      want.assign(idx.begin(), idx.begin() + TOPB);
      std::sort(want.begin(), want.end());
      // compare as sets; a mismatch within fp32 noise of the threshold is a near tie
      std::vector<int> got(gsel.begin() + static_cast<size_t>(m) * TOPB,
                           gsel.begin() + static_cast<size_t>(m) * TOPB + std::min(gcnt[m], TOPB));
      std::vector<int> diff;
      std::set_symmetric_difference(want.begin(), want.end(), got.begin(), got.end(), std::back_inserter(diff));
      for (int b : diff) {
        if (b >= 0 && b < nb && std::fabs(sc[b] - thr) <= 2e-6 * std::max(thr, 1e-3))
          ++ck.sel_near_tie;
        else
          ++ck.sel_mismatch;
      }
      if (gcnt[m] != TOPB) ++ck.count_bad;
      if (!std::is_sorted(got.begin(), got.end())) ++ck.count_bad;
      if (sel_out) sel_out->push_back(got);
      continue;
    }
    if (gcnt[m] != nb) ++ck.count_bad;
    for (int i = 0; i < nb; ++i) ck.sel_mismatch += gsel[static_cast<size_t>(m) * TOPB + i] != i;
    if (sel_out) sel_out->push_back(want);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
  sycl::queue q = ref::make_queue();
  bool ok = true;
  World w;
  w.cap = crocinfer::kQsaMaxCapacity;
  w.rope = crocinfer::rope_table_bf16(w.cap);
  std::mt19937 g(7);
  w.keys = ref::randn_bf16(g, static_cast<size_t>(w.cap) * Q, 1.0f);
  // give blocks distinct "topics" so scores spread: add a block-dependent offset direction
  w.qnw16 = ref::randn_bf16(g, Q, 0.2f);
  w.knw16 = ref::randn_bf16(g, Q, 0.2f);
  w.qnw = ref::to_f(w.qnw16);
  w.knw = ref::to_f(w.knw16);
  w.pooled.assign(static_cast<size_t>(w.cap / 4) * Q, 0.f);

  Dev dv{q};
  dv.keys = ref::to_dev(q, w.keys);
  dv.pooled = sycl::malloc_device<uint16_t>(static_cast<size_t>(w.cap / 4) * Q, q);
  q.memset(dv.pooled, 0, static_cast<size_t>(w.cap / 4) * Q * 2);
  dv.rope = ref::to_dev(q, w.rope);
  dv.qnw = ref::to_dev(q, w.qnw16);
  dv.knw = ref::to_dev(q, w.knw16);
  dv.qk = sycl::malloc_device<uint16_t>(8 * LDQK, q);
  dv.sq = sycl::malloc_device<uint16_t>(8 * NH * Q, q);
  dv.scores = sycl::malloc_device<float>(static_cast<size_t>(8) * (w.cap / 4), q);
  dv.hist = sycl::malloc_device<uint32_t>(crocinfer::qsa_hist_words(), q);
  dv.ctr = sycl::malloc_device<uint32_t>(crocinfer::qsa_counter_words(), q);
  dv.state = sycl::malloc_device<int32_t>(32, q);
  dv.pos = sycl::malloc_device<int32_t>(8, q);
  dv.sel = sycl::malloc_device<int32_t>(8 * TOPB, q);
  dv.cnt = sycl::malloc_device<int32_t>(8, q);
  q.memset(dv.hist, 0, crocinfer::qsa_hist_words() * 4);
  q.memset(dv.ctr, 0, crocinfer::qsa_counter_words() * 4).wait();
  if (std::string(crocinfer::qsa_check(dv.desc(8, w.cap))) != "") {
    std::printf("unsupported: %s\n", crocinfer::qsa_check(dv.desc(8, w.cap)));
    return 1;
  }

  // pooled-key flips of one bf16 ulp come from the fp32 (device) vs double (reference) norm sums
  // 1. incremental from an empty cache: 8 tokens per step from 0 to 2104 (nb crosses 512 at pos 2051)
  {
    StepCheck ck;
    for (int p0 = 0; p0 < 2104; p0 += 8) step(q, g, w, dv, p0, 8, ck, p0 >= 2040);
    // a few odd step sizes so blocks complete in the middle of a step
    for (int p0 = 2104, M = 1; p0 < 2140; p0 += M, M = M % 8 + 1) step(q, g, w, dv, p0, M, ck, true);
    std::printf("incremental 0..2140 (M=8 steps, then M=1..8)\n");
    ck.pooled.print("pooled keys (all blocks)");
    ck.scores.print("scores");
    std::printf("  selection: %ld mismatches, %ld near-tie swaps, %ld bad counts/orders\n", ck.sel_mismatch,
                ck.sel_near_tie, ck.count_bad);
    const bool good = ck.pooled.ulp_gt1 == 0 && ck.sel_mismatch == 0 && ck.count_bad == 0;
    std::printf("  %s\n", good ? "OK" : "FAIL");
    ok &= good;
  }
  // 2. long contexts: fill the pooled cache from the reference for every block, then single steps
  for (int b = 0; b < w.cap / 4; ++b) w.pool_ref(b);
  {
    std::vector<uint16_t> p16(w.pooled.size());
    for (size_t i = 0; i < p16.size(); ++i) p16[i] = ref::tobf(w.pooled[i]);
    q.memcpy(dv.pooled, p16.data(), p16.size() * 2).wait();
  }
  for (int L : {1024, 2048, 4096, 32768, 131072, 262144}) {
    for (int M : {1, 2, 4, 8}) {
      const int p0 = L - M;
      StepCheck ck;
      step(q, g, w, dv, p0, M, ck, true);
      auto t = ref::time_it(q, iters, [&](std::vector<sycl::event>& e) { crocinfer::qsa_select(q, dv.desc(M, w.cap), &e); });
      const bool good = ck.pooled.ulp_gt1 == 0 && ck.sel_mismatch == 0 && ck.count_bad == 0 && ck.scores.max_rel < 1e-3;
      std::printf("ctx %6d M=%d: scores max_rel %.2g, selection %ld mismatch / %ld near-tie, pooled max_abs %g | "
                  "time prep %.1f score %.1f hist %.1f+%.1f+%.1f select %.1f = %.1f us %s\n",
                  L, M, ck.scores.max_rel, ck.sel_mismatch, ck.sel_near_tie, ck.pooled.max_abs, t.per_kernel[0],
                  t.per_kernel[1], t.per_kernel[2], t.per_kernel[3], t.per_kernel[4], t.per_kernel[5], t.kernels_us,
                  good ? "OK" : "FAIL");
      ok &= good;
    }
  }
  // 3. ties: identical pooled keys everywhere -> equal scores; the lowest block ids must win
  {
    const int L = 6000, M = 2;
    std::vector<uint16_t> same(static_cast<size_t>(L / 4) * Q);
    for (int b = 0; b < L / 4; ++b)
      for (int i = 0; i < Q; ++i) same[static_cast<size_t>(b) * Q + i] = ref::tobf(w.pooled[i]);
    q.memcpy(dv.pooled, same.data(), same.size() * 2).wait();
    std::vector<uint16_t> qk(static_cast<size_t>(M) * LDQK, ref::tobf(0.5f));
    std::vector<int32_t> pos = {L - 4, L - 3};  // no block completes in this step
    q.memcpy(dv.qk, qk.data(), qk.size() * 2);
    q.memcpy(dv.pos, pos.data(), 8).wait();
    crocinfer::qsa_select(q, dv.desc(M, w.cap)).wait();
    auto gsel = ref::from_dev(q, dv.sel, static_cast<size_t>(M) * TOPB);
    bool good = true;
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < TOPB; ++i) good &= gsel[static_cast<size_t>(m) * TOPB + i] == i;
    std::printf("all-equal scores: lowest ids selected: %s\n", good ? "OK" : "FAIL");
    ok &= good;
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

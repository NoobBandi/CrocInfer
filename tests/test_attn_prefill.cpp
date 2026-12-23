// SPDX-License-Identifier: Apache-2.0
// Prefill attention (qsa_prefill + attn_prep + attention_prefill over a whole chunk) against the
// decode path (qsa_select + attn_prep + attention over 8-row slices) on the same caches: the gated
// outputs, and the QSA selections of the rows past 2051 positions. The positions before the chunk
// are filled with the cache-only prefill path (qsa_prefill without selection + attn_prep).
//
//   test_attn_prefill          checks (dense, crossing 2051, sparse, odd sizes) and timings
#include "crocinfer/attention.h"
#include "crocinfer/qsa.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iterator>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace {

constexpr int LD = 8 * 512 + 256 + 256 + 640;  // attention in_proj row: q|gate x 8, k, v, QSA qk
constexpr int OFF_K = 4096, OFF_V = 4352, OFF_QK = 4608;
constexpr int CAP = 8192;
constexpr int HD = crocinfer::kHeadDim;

uint16_t fbf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float bf16f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct World {
  sycl::queue& q;
  int P;  // positions with inputs
  uint16_t *proj, *kc, *vc, *qkeys, *pooled, *rope, *qn, *kn, *iqn, *ikn;
  int32_t* pos;
  // decode path scratch
  uint16_t* qrope;
  crocinfer::QsaScratch qs;
  int32_t *sel, *cnt;
  float* ascr;
  uint32_t* actr;
  // prefill scratch
  uint16_t* pq;
  uint16_t* pqr;
  float* pscores;
  uint32_t* bitmap;
  uint16_t *out_ref, *out_pf;

  template <typename T>
  T* dev(size_t n) {
    T* p = sycl::malloc_device<T>(n, q);
    q.memset(p, 0, n * sizeof(T));
    return p;
  }

  World(sycl::queue& qq, int P_) : q(qq), P(P_) {
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> h(static_cast<size_t>(P) * LD);
    for (auto& v : h) v = fbf16(nd(g));
    proj = dev<uint16_t>(h.size());
    q.memcpy(proj, h.data(), h.size() * 2);
    auto upw = [&](int n, float s) {
      std::vector<uint16_t> w(n);
      for (auto& v : w) v = fbf16(nd(g) * s);
      uint16_t* d = dev<uint16_t>(n);
      q.memcpy(d, w.data(), n * 2).wait();
      return d;
    };
    qn = upw(HD, 0.2f), kn = upw(HD, 0.2f), iqn = upw(128, 0.2f), ikn = upw(128, 0.2f);
    const auto rt = crocinfer::rope_table_bf16(CAP);
    rope = dev<uint16_t>(rt.size());
    q.memcpy(rope, rt.data(), rt.size() * 2);
    std::vector<int32_t> ps(P);
    for (int i = 0; i < P; ++i) ps[i] = i;
    pos = dev<int32_t>(P);
    q.memcpy(pos, ps.data(), P * 4);
    kc = dev<uint16_t>(static_cast<size_t>(CAP) * HD), vc = dev<uint16_t>(static_cast<size_t>(CAP) * HD);
    qkeys = dev<uint16_t>(static_cast<size_t>(CAP) * 128), pooled = dev<uint16_t>(static_cast<size_t>(CAP / 4) * 128);
    qrope = dev<uint16_t>(static_cast<size_t>(P) * 8 * HD);
    qs.q = dev<uint16_t>(8 * 4 * 128);
    qs.scores = dev<float>(static_cast<size_t>(8) * (CAP / 4));
    qs.hist = dev<uint32_t>(crocinfer::qsa_hist_words());
    qs.state = dev<int32_t>(32);
    qs.counters = dev<uint32_t>(crocinfer::qsa_counter_words());
    sel = dev<int32_t>(static_cast<size_t>(P) * crocinfer::kQsaTopBlocks), cnt = dev<int32_t>(P);
    ascr = dev<float>(crocinfer::attn_scratch_floats(8, 32));
    actr = dev<uint32_t>(crocinfer::attn_counter_words(8));
    pq = dev<uint16_t>(static_cast<size_t>(P) * 4 * 128);
    pqr = dev<uint16_t>(static_cast<size_t>(P) * 8 * HD);
    pscores = dev<float>(crocinfer::qsa_prefill_score_floats(CAP));
    bitmap = dev<uint32_t>(crocinfer::qsa_bitmap_words(P, CAP));
    out_ref = dev<uint16_t>(static_cast<size_t>(P) * 8 * HD), out_pf = dev<uint16_t>(static_cast<size_t>(P) * 8 * HD);
    q.wait();
  }

  crocinfer::AttnPrepDesc prep(int m0, int M, uint16_t* qout) const {
    crocinfer::AttnPrepDesc d;
    d.M = M, d.pos = pos + m0;
    const uint16_t* r = proj + static_cast<size_t>(m0) * LD;
    d.qg = r, d.ldqg = LD, d.k = r + OFF_K, d.ldk = LD, d.v = r + OFF_V, d.ldv = LD;
    d.q_norm_w = qn, d.k_norm_w = kn, d.rope = rope, d.q_out = qout, d.k_cache = kc, d.v_cache = vc;
    return d;
  }
  crocinfer::QsaPrefillDesc qsa_pf(int m0, int M, bool select) const {
    crocinfer::QsaPrefillDesc d;
    d.M = M, d.pos0 = m0, d.pos = pos + m0, d.qk = proj + static_cast<size_t>(m0) * LD + OFF_QK, d.ldqk = LD;
    d.q_norm_w = iqn, d.k_norm_w = ikn, d.rope = rope, d.keys = qkeys, d.pooled = pooled, d.capacity = CAP;
    d.q = pq, d.scores = pscores, d.bitmap = bitmap + static_cast<size_t>(m0) * crocinfer::qsa_bitmap_ld(CAP), d.select = select;
    return d;
  }
  // positions [0, n): caches only, prefill path
  void fill(int n) {
    for (int m0 = 0; m0 < n; m0 += 1024) {
      const int M = std::min(1024, n - m0);
      crocinfer::qsa_prefill(q, qsa_pf(m0, M, false));
      crocinfer::attn_prep(q, prep(m0, M, pqr));
    }
    q.wait();
  }
  // decode path over rows [p0, p0 + M) in 8-row slices
  void run_ref(int p0, int M) {
    for (int m0 = p0; m0 < p0 + M; m0 += 8) {
      const int n = std::min(8, p0 + M - m0);
      crocinfer::QsaDesc qd;
      qd.M = n, qd.pos = pos + m0, qd.qk = proj + static_cast<size_t>(m0) * LD + OFF_QK, qd.ldqk = LD;
      qd.q_norm_w = iqn, qd.k_norm_w = ikn, qd.rope = rope, qd.keys = qkeys, qd.pooled = pooled, qd.capacity = CAP;
      qd.s = qs, qd.sel_blocks = sel + static_cast<size_t>(m0) * crocinfer::kQsaTopBlocks, qd.sel_ld = crocinfer::kQsaTopBlocks;
      qd.sel_count = cnt + m0;
      crocinfer::qsa_select(q, qd);
      crocinfer::attn_prep(q, prep(m0, n, qrope + static_cast<size_t>(m0) * 8 * HD));
      crocinfer::AttnSelection s{qd.sel_blocks, qd.sel_count, crocinfer::kQsaTopBlocks};
      crocinfer::AttnDesc ad;
      ad.M = n, ad.pos = pos + m0, ad.q = qrope + static_cast<size_t>(m0) * 8 * HD;
      ad.gate = proj + static_cast<size_t>(m0) * LD + 256, ad.ldg = LD, ad.k_cache = kc, ad.v_cache = vc;
      ad.sel = &s, ad.out = out_ref + static_cast<size_t>(m0) * 8 * HD, ad.parts = 32, ad.scratch = ascr;
      ad.counters = actr;
      crocinfer::attention(q, ad);
    }
  }
  // out / ldo: another output (rows ldo apart); default out_pf, dense rows
  void run_pf(int p0, int M, uint16_t* out = nullptr, int ldo = 0) {
    const auto qd = qsa_pf(p0, M, true);
    if (const char* e = crocinfer::qsa_prefill_check(qd); *e) std::printf("qsa_prefill_check: %s\n", e);
    crocinfer::qsa_prefill(q, qd);
    crocinfer::attn_prep(q, prep(p0, M, pqr));
    crocinfer::AttnPrefillDesc d;
    d.M = M, d.pos0 = p0, d.q = pqr, d.gate = proj + static_cast<size_t>(p0) * LD + 256, d.ldg = LD;
    d.k_cache = kc, d.v_cache = vc, d.bitmap = bitmap + static_cast<size_t>(p0) * crocinfer::qsa_bitmap_ld(CAP);
    d.bitmap_ld = crocinfer::qsa_bitmap_ld(CAP);
    d.out = out ? out : out_pf + static_cast<size_t>(p0) * 8 * HD;
    d.ldo = ldo;
    if (const char* e = crocinfer::attention_prefill_check(d); *e) std::printf("attention_prefill_check: %s\n", e);
    crocinfer::attention_prefill(q, d);
  }
};

bool check(World& w, int p0, int M, bool strided = false) {
  w.fill(p0);
  w.run_ref(p0, M);
  w.q.wait();
  w.run_pf(p0, M);
  w.q.wait();
  const size_t n = static_cast<size_t>(M) * 8 * HD, o = static_cast<size_t>(p0) * 8 * HD;
  std::vector<uint16_t> a(n), b(n);
  w.q.memcpy(a.data(), w.out_ref + o, n * 2);
  w.q.memcpy(b.data(), w.out_pf + o, n * 2).wait();
  double num = 0, den = 0, maxd = 0;
  size_t bad = 0, nan = 0;
  for (size_t i = 0; i < n; ++i) {
    const float x = bf16f(a[i]), y = bf16f(b[i]);
    if (!std::isfinite(y)) ++nan;
    const double d = std::fabs(static_cast<double>(x) - y);
    num += d * d, den += static_cast<double>(x) * x;
    maxd = std::max(maxd, d);
    if (d > 4.0 / 256 * std::fabs(x) + 2e-3) ++bad;  // 2 bf16 steps + a small absolute floor
  }
  // selections of the sparse rows
  int rows = 0, diff_rows = 0;
  long diff_blocks = 0;
  for (int m = 0; m < M; ++m) {
    const int ps = p0 + m, nb = (ps + 1) / 4;
    if (nb <= crocinfer::kQsaTopBlocks) continue;
    ++rows;
    std::vector<int32_t> s(crocinfer::kQsaTopBlocks);
    int32_t c = 0;
    w.q.memcpy(s.data(), w.sel + static_cast<size_t>(ps) * crocinfer::kQsaTopBlocks, s.size() * 4);
    w.q.memcpy(&c, w.cnt + ps, 4);
    std::vector<uint32_t> bm(crocinfer::qsa_bitmap_ld(CAP));
    w.q.memcpy(bm.data(), w.bitmap + static_cast<size_t>(ps) * bm.size(), bm.size() * 4).wait();
    std::set<int> A(s.begin(), s.begin() + c), B;
    for (int bk = 0; bk < nb; ++bk)
      if ((bm[bk / 32] >> (bk % 32)) & 1u) B.insert(bk);
    if (A != B) {
      ++diff_rows;
      std::vector<int> x;
      std::set_symmetric_difference(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(x));
      diff_blocks += static_cast<long>(x.size());
    }
  }
  // strided output (ldo): the second KV head's columns of two-head rows (one card holds both heads)
  bool strided_ok = true;
  if (strided) {
    const int ldo = 2 * 8 * HD;
    const size_t nw = static_cast<size_t>(M) * ldo;
    uint16_t* wide = sycl::malloc_device<uint16_t>(nw, w.q);
    w.q.memset(wide, 0xff, nw * 2).wait();
    w.run_pf(p0, M, wide + 8 * HD, ldo);
    std::vector<uint16_t> g(nw);
    w.q.memcpy(g.data(), wide, nw * 2).wait();
    sycl::free(wide, w.q);
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < ldo; ++i)
        strided_ok &= g[static_cast<size_t>(m) * ldo + i] ==
                      (i < 8 * HD ? uint16_t(0xffff) : b[static_cast<size_t>(m) * 8 * HD + i - 8 * HD]);
    std::printf("  strided out (ldo %d): %s\n", ldo, strided_ok ? "same" : "DIFFERENT");
  }
  const bool ok = bad == 0 && nan == 0 && strided_ok;
  std::printf("pos0 %5d M %4d: out rel_rms %.2e max abs %.3g, beyond 2 bf16 steps %zu, non-finite %zu | "
              "sparse rows %d, selections differing %d (%ld blocks)  %s\n",
              p0, M, std::sqrt(num / std::max(den, 1e-30)), maxd, bad, nan, rows, diff_rows, diff_blocks,
              ok ? "OK" : "FAIL");
  return ok;
}

double ms_of(sycl::queue& q, const std::function<void()>& f, int iters = 5) {
  f();
  q.wait();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) f();
  q.wait();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

}  // namespace

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  World w(q, 8000);
  bool ok = true;
  ok &= check(w, 0, 1024);     // dense
  ok &= check(w, 1024, 1024);  // dense up to 2047
  ok &= check(w, 2048, 1024, true);  // crosses 2051; also with a row stride
  ok &= check(w, 3072, 1024);  // sparse
  ok &= check(w, 5003, 301);   // odd sizes
  ok &= check(w, 7900, 77);
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  for (int p0 : {0, 3072, 6976}) {
    w.fill(p0);
    const double r = ms_of(q, [&] { w.run_ref(p0, 1024); });
    const double f = ms_of(q, [&] { w.run_pf(p0, 1024); });
    const double fq = ms_of(q, [&] { crocinfer::qsa_prefill(q, w.qsa_pf(p0, 1024, true)); });
    std::printf("timing pos0 %4d M 1024: 8-row slices %.2f ms, prefill %.2f ms (qsa_prefill %.2f ms)\n", p0, r, f, fq);
  }
  return ok ? 0 : 1;
}

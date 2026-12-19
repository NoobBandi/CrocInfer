// SPDX-License-Identifier: Apache-2.0
// Nano sparse MQA + DSA indexer (crocinfer::nano_mqa_decode / _prefill) against the independent CPU
// reference in nano_mqa_ref.h (same served FP8 numerics, double accumulation):
//   1. decode / verify T = 1..8 at cached lengths across the 2048 edge and up to 256K: cache rows
//      written by the append (bytes), indexer scores, the top-2048 of the kernel's own scores (must be
//      identical: ties to the lower position), the top-2048 of the reference scores (as sets; flips
//      reported as exact ties / near ties), attention over the kernel's selection (rel_rms);
//   2. exact-tie rows (zero keys, negative head weights: -0 and +0 scores);
//   3. chunked prefill continuing after cached positions, fp8 and bf16 (MTP) KV;
//   4. timings: decode per layer per rank at 4K / 32K / 128K / 256K (T = 1 and 8), prefill tokens/s
//      per layer at 4K and 32K prompts.
//
//   test_nano_mqa [--quick] [--no-timing] [--timing-only]
//   test_nano_mqa --dumps DIR --knorm DIR    (reference dumps of real prompts, see test_nano_mqa_dumps)
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>

#include "nano_mqa_ref.h"
#include "oracle_io.h"

namespace {

using namespace nref;

constexpr int CAP = crocinfer::kNanoMaxCapacity;
int g_fail = 0;

template <class F>
void par_for(int n, F f) {
  const int nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  for (int i = 0; i < nt; ++i)
    th.emplace_back([&] {
      for (int s; (s = next.fetch_add(256)) < n;)
        for (int j = s; j < std::min(n, s + 256); ++j) f(j);
    });
  for (auto& t : th) t.join();
}

struct Rows {  // inputs of T rows (bf16)
  int T = 0;
  std::vector<uint16_t> q, k, v, qi, ki, wi;
};

float nrm(std::mt19937& g) { return std::normal_distribution<float>(0.f, 1.f)(g); }

// wmode: 0 random weights, 1 all negative, 2 mixed signs
Rows make_rows(int T, uint32_t seed, int wmode = 0) {
  Rows r;
  r.T = T;
  std::mt19937 g(seed);
  auto fill = [&](std::vector<uint16_t>& v, size_t n, float sd, float mean = 0.f) {
    v.resize(n);
    for (auto& x : v) x = tu::tobf(mean + sd * nrm(g));
  };
  fill(r.q, static_cast<size_t>(T) * QH * HD, 1.0f);
  fill(r.k, static_cast<size_t>(T) * HD, 1.0f);
  fill(r.v, static_cast<size_t>(T) * HD, 1.0f);
  fill(r.qi, static_cast<size_t>(T) * IH * ID, 1.0f);
  fill(r.ki, static_cast<size_t>(T) * ID, 2.0f, 0.3f);
  fill(r.wi, static_cast<size_t>(T) * IH, 4.0f);
  if (wmode == 1)
    for (auto& x : r.wi) x |= 0x8000;
  if (wmode == 2)
    for (size_t i = 0; i < r.wi.size(); ++i) r.wi[i] = (r.wi[i] & 0x7FFF) | ((i % IH) < 2 ? 0x8000 : 0);
  return r;
}

struct Weights {
  std::vector<uint16_t> w, b;
  Weights() {
    std::mt19937 g(7);
    w.resize(ID);
    b.resize(ID);
    for (int i = 0; i < ID; ++i) {
      w[i] = tu::tobf(1.0f + 0.2f * nrm(g));
      b[i] = tu::tobf(0.1f * nrm(g));
    }
  }
};

struct Gpu {
  sycl::queue& q;
  uint8_t *kv, *ik;
  float* iks;
  void* dsc;  // decode scratch
  void* psc;  // prefill scratch
  int pmax, ppass;
  uint16_t *q_, *k_, *v_, *qi_, *ki_, *wi_, *out, *knw, *knb;
  int32_t* pos;
  bool kv8 = true;
  int cap = CAP;
  size_t rowb() const { return kv8 ? crocinfer::kNanoKvRowFp8 : crocinfer::kNanoKvRowBf16; }
  crocinfer::NanoMqaCache cache() const {
    crocinfer::NanoMqaCache c;
    c.kv = kv;
    c.ik = ik;
    c.iks = iks;
    c.capacity = cap;
    c.kv_format = kv8 ? crocinfer::NanoKvFormat::Fp8 : crocinfer::NanoKvFormat::Bf16;
    return c;
  }
  crocinfer::NanoMqaInputs inputs() const {
    crocinfer::NanoMqaInputs in;
    in.q = q_, in.ldq = QH * HD;
    in.k = k_, in.ldk = HD;
    in.v = v_, in.ldv = HD;
    in.qi = qi_, in.ldqi = IH * ID;
    in.ki = ki_, in.ldki = ID;
    in.wi = wi_, in.ldwi = IH;
    in.k_norm_w = knw, in.k_norm_b = knb;
    return in;
  }
  void upload(const Rows& r) {
    q.memcpy(q_, r.q.data(), r.q.size() * 2);
    q.memcpy(k_, r.k.data(), r.k.size() * 2);
    q.memcpy(v_, r.v.data(), r.v.size() * 2);
    q.memcpy(qi_, r.qi.data(), r.qi.size() * 2);
    q.memcpy(ki_, r.ki.data(), r.ki.size() * 2);
    q.memcpy(wi_, r.wi.data(), r.wi.size() * 2);
    q.wait();
  }
  void put_cache(const Cache& c, int s0, int s1) {
    q.memcpy(kv + s0 * rowb(), c.kv.data() + s0 * rowb(), static_cast<size_t>(s1 - s0) * rowb());
    q.memcpy(ik + static_cast<size_t>(s0) * ID, c.ik.data() + static_cast<size_t>(s0) * ID, static_cast<size_t>(s1 - s0) * ID);
    q.memcpy(iks + s0, c.iks.data() + s0, static_cast<size_t>(s1 - s0) * 4);
    q.wait();
  }
  void get_cache(Cache& c, int s0, int s1) {
    q.memcpy(c.kv.data() + s0 * rowb(), kv + s0 * rowb(), static_cast<size_t>(s1 - s0) * rowb());
    q.memcpy(c.ik.data() + static_cast<size_t>(s0) * ID, ik + static_cast<size_t>(s0) * ID, static_cast<size_t>(s1 - s0) * ID);
    q.memcpy(c.iks.data() + s0, iks + s0, static_cast<size_t>(s1 - s0) * 4);
    q.wait();
  }
};

// random cache rows [s0, s1): k / v bf16 N(0, 1) quantized, indexer keys bf16 N(0.3, 1); zero_mod > 0:
// positions s with s % zero_mod != 0 get all-zero indexer keys
void fill_cache(Cache& c, int s0, int s1, uint32_t seed, int zero_mod = 0) {
  par_for(s1 - s0, [&](int j) {
    const int s = s0 + j;
    std::mt19937 g(seed * 2654435761u + s);
    uint16_t k[HD], v[HD];
    for (int i = 0; i < HD; ++i) k[i] = tu::tobf(nrm(g)), v[i] = tu::tobf(nrm(g));
    c.put_kv(s, k, v);
    float y[ID];
    const bool zero = zero_mod > 0 && s % zero_mod != 0;
    for (int i = 0; i < ID; ++i) y[i] = zero ? 0.f : tu::rbf(0.3f + nrm(g));
    c.put_ik(s, y);
  });
}

// CPU quantization of new rows into `c`; returns the byte mismatches against the GPU-written rows
// (gpu image `g`), then adopts the GPU rows
struct AppendCmp {
  long kv = 0, ik = 0, iks = 0;
};
AppendCmp check_append(Cache& c, const Cache& g, const Rows& r, int pos0, const Weights& w) {
  AppendCmp m;
  for (int t = 0; t < r.T; ++t) {
    const int s = pos0 + t;
    c.put_kv(s, &r.k[static_cast<size_t>(t) * HD], &r.v[static_cast<size_t>(t) * HD]);
    float y[ID];
    layernorm_bf16(&r.ki[static_cast<size_t>(t) * ID], w.w.data(), w.b.data(), 1e-6f, y);
    c.put_ik(s, y);
    const size_t rb = c.row_bytes();
    for (size_t i = 0; i < rb; ++i) m.kv += c.kv[s * rb + i] != g.kv[s * rb + i];
    for (int i = 0; i < ID; ++i) m.ik += c.ik[static_cast<size_t>(s) * ID + i] != g.ik[static_cast<size_t>(s) * ID + i];
    m.iks += c.iks[s] != g.iks[s];
    std::memcpy(&c.kv[s * rb], &g.kv[s * rb], rb);
    std::memcpy(&c.ik[static_cast<size_t>(s) * ID], &g.ik[static_cast<size_t>(s) * ID], ID);
    c.iks[s] = g.iks[s];
  }
  return m;
}

struct RowResult {
  double score_err = 0;  // max |gpu - ref| / max |ref|
  bool topk_exact = true;
  SelCmp sel;
  double attn_rel = 0, attn_rel_ref = 0;
  bool boundary_tie = false;  // the 2048th score is shared with an unselected position
};

// Checks one row t at position p against the reference. gsc: the kernel's scores (nullptr: not kept)
RowResult check_row(const Cache& c, const Rows& r, int t, int p, const float* gsc, const int32_t* glist, int gcount,
                    const uint16_t* gout) {
  RowResult rr;
  const int n = p + 1;
  std::vector<int> gsel(glist, glist + gcount);
  if (n > TOPK) {
    const IdxQuery qq = make_query(&r.qi[static_cast<size_t>(t) * IH * ID], &r.wi[static_cast<size_t>(t) * IH]);
    std::vector<double> sc(n);
    par_for(n, [&](int s) { sc[s] = score(qq, c, s); });
    double mx = 0;
    for (double x : sc) mx = std::max(mx, std::fabs(x));
    std::vector<int> rsel = topk(sc.data(), n);
    std::vector<double> sorted(sc);
    std::nth_element(sorted.begin(), sorted.begin() + (TOPK - 1), sorted.end(), std::greater<double>());
    const double kth = sorted[TOPK - 1];
    rr.sel = compare_sel(gsel, rsel, sc, kth, 1e-5 * mx);
    int eq_all = 0, eq_sel = 0;
    for (int s = 0; s < n; ++s) eq_all += sc[s] == kth;
    for (int s : rsel) eq_sel += sc[s] == kth;
    rr.boundary_tie = eq_all > eq_sel;
    if (gsc) {
      double e = 0;
      for (int s = 0; s < n; ++s) e = std::max(e, std::fabs(gsc[s] - sc[s]));
      rr.score_err = e / std::max(mx, 1e-30);
      if (std::getenv("NANO_DEBUG") && rr.score_err > 1e-5) {
        int shown = 0;
        for (int s2 = 0; s2 < n && shown < 12; ++s2)
          if (std::fabs(gsc[s2] - sc[s2]) > 1e-5 * mx) {
            std::printf("    row %d pos %d: gpu %.6g ref %.6g\n", t, s2, gsc[s2], sc[s2]);
            ++shown;
          }
        int bad = 0;
        for (int s2 = 0; s2 < n; ++s2) bad += std::fabs(gsc[s2] - sc[s2]) > 1e-5 * mx;
        std::printf("    row %d: %d of %d positions off\n", t, bad, n);
      }
      rr.topk_exact = topk(gsc, n) == gsel;
    }
    std::vector<double> ref(QH * HD);
    attend(&r.q[static_cast<size_t>(t) * QH * HD], c, rsel, ref.data());
    std::vector<float> got(QH * HD);
    for (int i = 0; i < QH * HD; ++i) got[i] = tu::bf(gout[i]);
    rr.attn_rel_ref = rel_rms(ref, got);
  } else {
    std::vector<int> all(n);
    std::iota(all.begin(), all.end(), 0);
    rr.topk_exact = gsel == all;
  }
  std::vector<double> ref(QH * HD);
  attend(&r.q[static_cast<size_t>(t) * QH * HD], c, gsel, ref.data());
  std::vector<float> got(QH * HD);
  for (int i = 0; i < QH * HD; ++i) got[i] = tu::bf(gout[i]);
  rr.attn_rel = rel_rms(ref, got);
  return rr;
}

struct Summary {
  int rows = 0, btie = 0, topk_bad = 0, sel_rows_diff = 0, flips = 0, flips_tie = 0, flips_near = 0, flips_far = 0;
  double score_err = 0, attn_rel = 0, attn_rel_ref = 0;
  void add(const RowResult& r) {
    ++rows;
    btie += r.boundary_tie;
    topk_bad += !r.topk_exact;
    const int d = r.sel.only_a + r.sel.only_b;
    sel_rows_diff += d > 0;
    flips += d;
    flips_tie += r.sel.exact_tie;
    flips_near += r.sel.near;
    flips_far += d - r.sel.exact_tie - r.sel.near;
    score_err = std::max(score_err, r.score_err);
    attn_rel = std::max(attn_rel, r.attn_rel);
    attn_rel_ref = std::max(attn_rel_ref, r.attn_rel_ref);
  }
  bool ok(double attn_tol) const { return topk_bad == 0 && flips_far == 0 && attn_rel < attn_tol && score_err < 1e-5; }
  void print(const char* what, double attn_tol) const {
    std::printf("  %-34s rows %4d (boundary ties %d)  score err %.1e  topk(own scores) bad %d  vs ref: %d rows differ, %d flips "
                "(%d exact ties, %d near ties, %d far)  attn rel_rms %.2e (ref sel %.2e)  %s\n",
                what, rows, btie, score_err, topk_bad, sel_rows_diff, flips, flips_tie, flips_near, flips_far, attn_rel,
                attn_rel_ref, ok(attn_tol) ? "OK" : "FAIL");
    if (!ok(attn_tol)) ++g_fail;
  }
};

constexpr double kAttnTol = 4e-3;  // bf16 output rounding is ~1.5e-3 rms

void decode_case(Gpu& G, Cache& host, Cache& img, const Weights& w, int P0, int T, uint32_t seed, int wmode,
                 const char* label) {
  Rows r = make_rows(T, seed, wmode);
  G.upload(r);
  std::vector<int32_t> pos(T);
  for (int t = 0; t < T; ++t) pos[t] = P0 + t;
  G.q.memcpy(G.pos, pos.data(), T * 4).wait();
  crocinfer::NanoMqaDecode d;
  d.T = T;
  d.pos = G.pos;
  d.in = G.inputs();
  d.cache = G.cache();
  d.scratch = G.dsc;
  d.out = G.out;
  if (const char* e = crocinfer::nano_mqa_decode_check(d); *e) {
    std::printf("decode check: %s\n", e);
    std::exit(1);
  }
  crocinfer::nano_mqa_decode(G.q, d).wait();
  G.get_cache(img, P0, P0 + T);
  const AppendCmp ac = check_append(host, img, r, P0, w);
  int ld = 0;
  const float* sc_dev = crocinfer::nano_mqa_decode_scores(G.dsc, CAP, &ld);
  const crocinfer::NanoMqaSelection sel = crocinfer::nano_mqa_decode_selection(G.dsc, CAP);
  std::vector<int32_t> list = tu::download(G.q, sel.list, static_cast<size_t>(T) * TOPK);
  std::vector<int32_t> cnt = tu::download(G.q, sel.count, T);
  std::vector<uint16_t> out = tu::download(G.q, G.out, static_cast<size_t>(T) * QH * HD);
  Summary sm;
  for (int t = 0; t < T; ++t) {
    const int p = P0 + t;
    std::vector<float> gsc;
    if (p + 1 > TOPK) gsc = tu::download(G.q, sc_dev + static_cast<size_t>(t) * ld, p + 1);
    sm.add(check_row(host, r, t, p, gsc.empty() ? nullptr : gsc.data(), &list[static_cast<size_t>(t) * TOPK], cnt[t],
                     &out[static_cast<size_t>(t) * QH * HD]));
  }
  char buf[96];
  std::snprintf(buf, sizeof buf, "%s P0=%d T=%d", label, P0, T);
  const bool bytes_ok = ac.kv == 0 && ac.iks == 0 && ac.ik <= T;  // LayerNorm: 1-ulp bf16 differences allowed
  if (ac.kv || ac.ik || ac.iks || !bytes_ok)
    std::printf("  %-34s append byte mismatches: kv %ld, indexer keys %ld, scales %ld  %s\n", buf, ac.kv, ac.ik, ac.iks,
                bytes_ok ? "(LayerNorm rounding)" : "FAIL");
  if (!bytes_ok) ++g_fail;
  sm.print(buf, kAttnTol);
}

// chunked prefill of rows [P0, P0 + sum(chunks)), checking every `stride`-th row and the last 8 of each chunk
void prefill_case(Gpu& G, Cache& host, Cache& img, const Weights& w, int P0, const std::vector<int>& chunks, int stride,
                  uint32_t seed, const char* label) {
  int pos0 = P0;
  Summary sm;
  AppendCmp tot;
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    const int T = chunks[ci];
    Rows r = make_rows(T, seed + static_cast<uint32_t>(ci) * 101, static_cast<int>(ci % 3));
    G.upload(r);
    crocinfer::NanoMqaPrefill d;
    d.T = T;
    d.pos0 = pos0;
    d.in = G.inputs();
    d.cache = G.cache();
    d.scratch = G.psc;
    d.max_rows = G.pmax;
    d.rows_per_pass = G.ppass;
    d.out = G.out;
    if (const char* e = crocinfer::nano_mqa_prefill_check(d); *e) {
      std::printf("prefill check: %s\n", e);
      std::exit(1);
    }
    crocinfer::nano_mqa_prefill(G.q, d).wait();
    G.get_cache(img, pos0, pos0 + T);
    const AppendCmp ac = check_append(host, img, r, pos0, w);
    tot.kv += ac.kv, tot.ik += ac.ik, tot.iks += ac.iks;
    const crocinfer::NanoMqaSelection sel = crocinfer::nano_mqa_prefill_selection(G.psc, CAP, G.pmax, G.ppass);
    std::vector<int32_t> list = tu::download(G.q, sel.list, static_cast<size_t>(T) * TOPK);
    std::vector<int32_t> cnt = tu::download(G.q, sel.count, T);
    std::vector<uint16_t> out = tu::download(G.q, G.out, static_cast<size_t>(T) * QH * HD);
    for (int t = 0; t < T; ++t) {
      if (t % stride != 0 && t < T - 8) continue;
      sm.add(check_row(host, r, t, pos0 + t, nullptr, &list[static_cast<size_t>(t) * TOPK], cnt[t],
                       &out[static_cast<size_t>(t) * QH * HD]));
    }
    pos0 += T;
  }
  char buf[96];
  std::snprintf(buf, sizeof buf, "%s P0=%d -> %d", label, P0, pos0);
  long rows = pos0 - P0;
  const bool bytes_ok = tot.kv == 0 && tot.iks == 0 && tot.ik <= rows / 16 + 1;
  if (tot.kv || tot.ik || tot.iks)
    std::printf("  %-34s append byte mismatches: kv %ld, indexer keys %ld, scales %ld  %s\n", buf, tot.kv, tot.ik,
                tot.iks, bytes_ok ? "(LayerNorm rounding)" : "FAIL");
  if (!bytes_ok) ++g_fail;
  sm.print(buf, kAttnTol);
}

// ---- timings --------------------------------------------------------------------------------------

// Evicts L2 by reading a large buffer (reads only: a write sweep would leave dirty lines whose
// write-back the timed kernels would pay).
struct Flush {
  sycl::queue& q;
  uint32_t* buf;
  size_t n;  // uint32 words, multiple of 4 * 1024
  uint32_t* sink;
  void init() {
    uint32_t* b = buf;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = static_cast<uint32_t>(i[0]) * 2654435761u; }).wait();
  }
  void operator()() {
    const uint32_t* b = buf;
    uint32_t* o = sink;
    const size_t n4 = n / 4;
    q.parallel_for(sycl::nd_range<1>(64 * 1024, 256), [=](sycl::nd_item<1> it) {
      sycl::uint4 a(0);
      for (size_t i = it.get_global_id(0); i < n4; i += 64 * 1024) a ^= reinterpret_cast<const sycl::uint4*>(b)[i];
      if ((a[0] ^ a[1] ^ a[2] ^ a[3]) == 0x12345678u) o[0] = 1;
    });
  }
};

double span_us(const std::vector<sycl::event>& ev) {
  const uint64_t a = ev.front().get_profiling_info<sycl::info::event_profiling::command_start>();
  const uint64_t b = ev.back().get_profiling_info<sycl::info::event_profiling::command_end>();
  return (b - a) * 1e-3;
}

void time_decode(Gpu& G, int P0, int T, Flush& flush) {
  Rows r = make_rows(T, 99);
  G.upload(r);
  std::vector<int32_t> pos(T);
  for (int t = 0; t < T; ++t) pos[t] = P0 + t;
  G.q.memcpy(G.pos, pos.data(), T * 4).wait();
  crocinfer::NanoMqaDecode d;
  d.T = T;
  d.pos = G.pos;
  d.in = G.inputs();
  d.cache = G.cache();
  d.scratch = G.dsc;
  d.out = G.out;
  if (const char* e = std::getenv("NANO_PARTS")) d.parts = std::atoi(e);
  std::vector<double> span, k[9];
  for (int it = 0; it < 12; ++it) {
    flush();
    std::vector<sycl::event> ev;
    crocinfer::nano_mqa_decode(G.q, d, &ev);
    G.q.wait();
    if (it < 2) continue;
    span.push_back(span_us(ev));
    for (size_t i = 0; i < ev.size() && i < 9; ++i) k[i].push_back(tu::event_us(ev[i]));
  }
  // the way the model runs it: a graph replay (n steps, each after an L2-evicting read), minus the
  // same graph without the decode
  namespace syclex = sycl::ext::oneapi::experimental;
  auto replay = [&](bool with) {
    const int n = 20;
    syclex::command_graph<syclex::graph_state::modifiable> gr(G.q.get_context(), G.q.get_device());
    gr.begin_recording(G.q);
    for (int i = 0; i < n; ++i) {
      flush();
      if (with) crocinfer::nano_mqa_decode(G.q, d);
    }
    gr.end_recording(G.q);
    auto ex = gr.finalize();
    G.q.ext_oneapi_graph(ex).wait();
    double best = 1e30;
    for (int t = 0; t < 5; ++t) {
      auto t0 = std::chrono::steady_clock::now();
      G.q.ext_oneapi_graph(ex).wait();
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return best / n;
  };
  const double graph_us = replay(true) - replay(false);
  std::printf("  decode %3dK T=%d: graph %6.1f us | eager span %6.1f us  (append %.1f, scores %.1f, hist %.1f/%.1f/%.1f, bits %.1f, list %.1f, attn %.1f + merge %.1f)\n",
              (P0 + T) / 1024, T, graph_us, tu::median(span), tu::median(k[0]), tu::median(k[1]), tu::median(k[2]), tu::median(k[3]),
              tu::median(k[4]), tu::median(k[5]), tu::median(k[6]), tu::median(k[7]), tu::median(k[8]));
}

void time_prefill(Gpu& G, int prompt, int chunk) {
  double tot = 0;
  double parts[4] = {0, 0, 0, 0};  // append+score, top-k, attention, other
  for (int p0 = 0; p0 < prompt; p0 += chunk) {
    const int T = std::min(chunk, prompt - p0);
    Rows r = make_rows(T, 1234 + p0);
    G.upload(r);
    crocinfer::NanoMqaPrefill d;
    d.T = T;
    d.pos0 = p0;
    d.in = G.inputs();
    d.cache = G.cache();
    d.scratch = G.psc;
    d.max_rows = G.pmax;
    d.rows_per_pass = G.ppass;
    d.out = G.out;
    std::vector<sycl::event> ev;
    crocinfer::nano_mqa_prefill(G.q, d, &ev);
    G.q.wait();
    tot += span_us(ev);
    parts[2] += tu::event_us(ev.back());
    double sum = 0;
    for (auto& e : ev) sum += tu::event_us(e);
    parts[0] += sum - tu::event_us(ev.back());
  }
  std::printf("  prefill %2dK prompt (chunks of %d): %.2f ms per layer = %.0f tokens/s per layer (attention %.2f ms, "
              "indexer + top-k %.2f ms)\n",
              prompt / 1024, chunk, tot * 1e-3, prompt / (tot * 1e-6), parts[2] * 1e-3, parts[0] * 1e-3);
}

}  // namespace

int run_dumps(sycl::queue& q, const std::string& dir, const std::string& knorm, bool oracle_keys);

int main(int argc, char** argv) {
  bool quick = false, timing = true, tests = true;
  std::string dumps, knorm;
  bool oracle_keys = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a == "--no-timing") timing = false;
    else if (a == "--timing-only") tests = false;
    else if (a == "--dumps" && i + 1 < argc) dumps = argv[++i];
    else if (a == "--knorm" && i + 1 < argc) knorm = argv[++i];
    else if (a == "--oracle-keys") oracle_keys = true;
  }
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (!dumps.empty()) return run_dumps(q, dumps, knorm, oracle_keys);

  const int PMAX = 8192, PPASS = 128;
  Gpu G{q};
  G.kv = sycl::malloc_device<uint8_t>(static_cast<size_t>(CAP) * crocinfer::kNanoKvRowBf16, q);
  G.ik = sycl::malloc_device<uint8_t>(static_cast<size_t>(CAP) * ID, q);
  G.iks = sycl::malloc_device<float>(CAP, q);
  const size_t dbytes = crocinfer::nano_mqa_decode_scratch_bytes(CAP, 128), pbytes = crocinfer::nano_mqa_prefill_scratch_bytes(CAP, PMAX, PPASS);
  std::printf("scratch: decode %.1f MB, prefill %.1f MB (max %d rows, %d per pass)\n", dbytes / 1e6, pbytes / 1e6, PMAX, PPASS);
  G.dsc = sycl::malloc_device<uint8_t>(dbytes, q);
  G.psc = sycl::malloc_device<uint8_t>(pbytes, q);
  q.memset(G.dsc, 0, dbytes);
  q.memset(G.psc, 0, pbytes);
  G.pmax = PMAX, G.ppass = PPASS;
  G.q_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * QH * HD, q);
  G.k_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * HD, q);
  G.v_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * HD, q);
  G.qi_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * IH * ID, q);
  G.ki_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * ID, q);
  G.wi_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * IH, q);
  G.out = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * QH * HD, q);
  G.pos = sycl::malloc_device<int32_t>(16, q);
  Weights w;
  G.knw = tu::upload(q, w.w);
  G.knb = tu::upload(q, w.b);
  q.wait();

  Cache host, img;
  if (tests) {
    std::printf("decode / verify (fp8 KV):\n");
    host.init(CAP, true);
    img.init(CAP, true);
    const int filled = quick ? 32768 : 262144;
    fill_cache(host, 0, filled, 1);
    G.kv8 = true;
    G.put_cache(host, 0, filled);
    struct C {
      int P0, T;
    };
    std::vector<C> cases = {{0, 1}, {5, 8}, {100, 1}, {2040, 8}, {2047, 1}, {2048, 1}, {2044, 5}, {3000, 1}, {3000, 8},
                            {20000, 3}, {20000, 8}};
    if (!quick) cases.insert(cases.end(), {{131072, 1}, {131072, 8}, {262136, 8}, {262143, 1}});
    uint32_t seed = 10;
    for (const C& c : cases) {
      if (c.P0 + c.T > filled + 8) continue;
      decode_case(G, host, img, w, c.P0, c.T, seed++, 0, "random");
      G.put_cache(host, c.P0, c.P0 + c.T);  // restore the random rows the case overwrote
      fill_cache(host, c.P0, c.P0 + c.T, 1);
      G.put_cache(host, c.P0, c.P0 + c.T);
    }
    std::printf("exact ties (zero indexer keys, negative / mixed head weights):\n");
    fill_cache(host, 0, 20000, 3, 7);
    G.put_cache(host, 0, 20000);
    decode_case(G, host, img, w, 20000, 2, 50, 1, "ties, w < 0");
    decode_case(G, host, img, w, 20002, 3, 51, 2, "ties, mixed w");
    std::printf("chunked prefill (fp8 KV):\n");
    prefill_case(G, host, img, w, 0, {1500, 3000, 600}, 7, 70, "fresh");
    fill_cache(host, 0, 20000, 4);
    G.put_cache(host, 0, 20000);
    prefill_case(G, host, img, w, 20000, {2048, 77}, 13, 80, "after cached");
    std::printf("bf16 KV (MTP layer):\n");
    host.init(CAP, false);
    img.init(CAP, false);
    G.kv8 = false;
    fill_cache(host, 0, 4000, 5);
    G.put_cache(host, 0, 4000);
    decode_case(G, host, img, w, 4000, 4, 90, 0, "bf16 kv");
    decode_case(G, host, img, w, 1000, 1, 91, 0, "bf16 kv");
    prefill_case(G, host, img, w, 0, {2600, 300}, 11, 92, "bf16 kv");
    G.kv8 = true;
  }
  if (timing) {
    std::printf("timings (card idle, L2 evicted by a 256 MB read before each step, median of 10):\n");
    host.init(CAP, true);
    fill_cache(host, 0, 262144, 1);
    G.put_cache(host, 0, 262144);
    Flush flush{q, sycl::malloc_device<uint32_t>(64 << 20, q), static_cast<size_t>(64) << 20, sycl::malloc_device<uint32_t>(16, q)};
    flush.init();
    tu::warm_up(q);
    for (int ctx : {4096, 32768, 131072, 262144})
      for (int T : {1, 2, 4, 8}) time_decode(G, ctx - T, T, flush);
    time_prefill(G, 4096, 4096);
    time_prefill(G, 32768, 8192);
  }
  std::printf("%s\n", g_fail ? "SOME CHECKS FAILED" : "ALL OK");
  return g_fail ? 1 : 0;
}

// ---- reference dumps ---------------------------------------------------------------------------------
// DIR is one prompt of a ref/nano dump made with every row kept for the attention blocks (prefill,
// decode1, decode2: B*.attn.{q,k,v,out}, B*.indexer.{q,k,k_pre,w_raw,scores,topk}); KNORM holds the
// k_norm weight / bias of each block (float32 npy). Both ranks (heads 0-7, 8-15) are run.
int run_dumps(sycl::queue& q, const std::string& dir, const std::string& knorm, bool oracle_keys) {
  using oracle::load_npy;
  using oracle::to_float;
  const int cap = 8192;
  Gpu G{q};
  G.cap = cap;
  G.kv = sycl::malloc_device<uint8_t>(static_cast<size_t>(cap) * crocinfer::kNanoKvRowFp8, q);
  G.ik = sycl::malloc_device<uint8_t>(static_cast<size_t>(cap) * ID, q);
  G.iks = sycl::malloc_device<float>(cap, q);
  const int PMAX = 4096, PPASS = 128;
  const size_t dbytes = crocinfer::nano_mqa_decode_scratch_bytes(cap), pbytes = crocinfer::nano_mqa_prefill_scratch_bytes(cap, PMAX, PPASS);
  G.dsc = sycl::malloc_device<uint8_t>(dbytes, q);
  G.psc = sycl::malloc_device<uint8_t>(pbytes, q);
  q.memset(G.dsc, 0, dbytes);
  q.memset(G.psc, 0, pbytes);
  G.pmax = PMAX, G.ppass = PPASS;
  G.q_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * QH * HD, q);
  G.k_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * HD, q);
  G.v_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * HD, q);
  G.qi_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * IH * ID, q);
  G.ki_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * ID, q);
  G.wi_ = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * IH, q);
  G.out = sycl::malloc_device<uint16_t>(static_cast<size_t>(PMAX) * QH * HD, q);
  G.pos = sycl::malloc_device<int32_t>(16, q);
  auto tobf = [](const std::vector<float>& f) {
    std::vector<uint16_t> o(f.size());
    for (size_t i = 0; i < f.size(); ++i) o[i] = tu::tobf(f[i]);
    return o;
  };
  const char* steps[3] = {"prefill", "decode1", "decode2"};
  const int blocks[8] = {3, 7, 12, 17, 22, 27, 32, 36};
  Cache okeys;
  okeys.init(cap, true);
  std::printf("dumps %s%s\n", dir.c_str(), oracle_keys ? " (indexer keys taken from the dump)" : "");
  for (int b : blocks) {
    char bn[8];
    std::snprintf(bn, sizeof bn, "B%02d", b);
    const std::string B = bn;
    G.knw = tu::upload(q, tobf(to_float(load_npy(knorm + "/" + B + ".k_norm.weight.npy"))));
    G.knb = tu::upload(q, tobf(to_float(load_npy(knorm + "/" + B + ".k_norm.bias.npy"))));
    // per block: selections (rank 0) and outputs (both ranks)
    int sel_rows = 0, sel_rows_diff = 0, flips = 0, flips_tie = 0;
    int cpu_flips = 0, cpu_near = 0, cpu_tie = 0;  // vs the CPU reference on the same inputs
    int gap_bins[4] = {0, 0, 0, 0};  // relative gap to the 2048th score: <1e-6, <1e-5, <1e-4, larger
    double gap_max = 0;
    double e_dense = 0, r_dense = 0, e_sparse = 0, r_sparse = 0;
    long ik_diff = 0, ik_n = 0;
    double dscore_err = 0;
    int pos0 = 0;
    for (int rank = 0; rank < 2; ++rank) {
      pos0 = 0;
      for (const char* st : steps) {
        const std::string P = dir + "/" + st + "/" + B + ".";
        if (!oracle::exists(P + "attn.q.npy")) continue;
        const oracle::Array qa = load_npy(P + "attn.q.npy");
        const int L = static_cast<int>(qa.shape[0]);
        const std::vector<float> qf = to_float(qa);
        Rows r;
        r.T = L;
        r.q.resize(static_cast<size_t>(L) * QH * HD);
        for (int t = 0; t < L; ++t)
          for (int i = 0; i < QH * HD; ++i) r.q[static_cast<size_t>(t) * QH * HD + i] = tu::tobf(qf[static_cast<size_t>(t) * 16 * HD + rank * QH * HD + i]);
        r.k = tobf(to_float(load_npy(P + "attn.k.npy")));
        r.v = tobf(to_float(load_npy(P + "attn.v.npy")));
        r.qi = tobf(to_float(load_npy(P + "indexer.q.npy")));
        r.ki = tobf(to_float(load_npy(P + "indexer.k_pre.npy")));
        r.wi = tobf(to_float(load_npy(P + "indexer.w_raw.npy")));
        G.upload(r);
        crocinfer::NanoMqaInputs in = G.inputs();
        if (oracle_keys) {  // the dump's own fp8 indexer keys (requantizing them is exact)
          const std::vector<float> rk = to_float(load_npy(P + "indexer.k.npy"));
          for (int t = 0; t < L; ++t) okeys.put_ik(pos0 + t, &rk[static_cast<size_t>(t) * ID]);
          q.memcpy(G.ik + static_cast<size_t>(pos0) * ID, okeys.ik.data() + static_cast<size_t>(pos0) * ID, static_cast<size_t>(L) * ID);
          q.memcpy(G.iks + pos0, okeys.iks.data() + pos0, static_cast<size_t>(L) * 4).wait();
          in.ki = nullptr;
        }
        const bool pre = std::string(st) == "prefill";
        std::vector<int32_t> list, cnt;
        if (pre) {
          crocinfer::NanoMqaPrefill d;
          d.T = L;
          d.pos0 = pos0;
          d.in = in;
          d.cache = G.cache();
          d.scratch = G.psc;
          d.max_rows = PMAX;
          d.rows_per_pass = PPASS;
          d.out = G.out;
          if (const char* e = crocinfer::nano_mqa_prefill_check(d); *e) {
            std::printf("prefill check: %s\n", e);
            return 1;
          }
          crocinfer::nano_mqa_prefill(q, d).wait();
          const crocinfer::NanoMqaSelection sel = crocinfer::nano_mqa_prefill_selection(G.psc, cap, PMAX, PPASS);
          list = tu::download(q, sel.list, static_cast<size_t>(L) * TOPK);
          cnt = tu::download(q, sel.count, L);
        } else {
          std::vector<int32_t> pos(L);
          for (int t = 0; t < L; ++t) pos[t] = pos0 + t;
          q.memcpy(G.pos, pos.data(), L * 4).wait();
          crocinfer::NanoMqaDecode d;
          d.T = L;
          d.pos = G.pos;
          d.in = in;
          d.cache = G.cache();
          d.scratch = G.dsc;
          d.out = G.out;
          crocinfer::nano_mqa_decode(q, d).wait();
          const crocinfer::NanoMqaSelection sel = crocinfer::nano_mqa_decode_selection(G.dsc, cap);
          list = tu::download(q, sel.list, static_cast<size_t>(L) * TOPK);
          cnt = tu::download(q, sel.count, L);
        }
        q.memcpy(okeys.ik.data() + static_cast<size_t>(pos0) * ID, G.ik + static_cast<size_t>(pos0) * ID, static_cast<size_t>(L) * ID);
        q.memcpy(okeys.iks.data() + pos0, G.iks + pos0, static_cast<size_t>(L) * 4).wait();
        const std::vector<uint16_t> out = tu::download(q, G.out, static_cast<size_t>(L) * QH * HD);
        const std::vector<float> ref_out = to_float(load_npy(P + "attn.out.npy"));
        const std::vector<float> rsc = rank == 0 ? to_float(load_npy(P + "indexer.scores.npy")) : std::vector<float>();
        const oracle::Array topa = load_npy(P + "indexer.topk.npy");
        const std::vector<int64_t> rtop = oracle::to_i64(topa);
        const int kw = static_cast<int>(topa.shape[1]);
        const int Pn = pos0 + L;
        if (rank == 0) {  // indexer keys of the new rows vs the dump (dequantized)
          std::vector<uint8_t> ik = tu::download(q, G.ik + static_cast<size_t>(pos0) * ID, static_cast<size_t>(L) * ID);
          std::vector<float> iks = tu::download(q, G.iks + pos0, L);
          const std::vector<float> rk = to_float(load_npy(P + "indexer.k.npy"));
          for (int t = 0; t < L; ++t)
            for (int i = 0; i < ID; ++i) {
              ik_diff += e4m3_val(ik[static_cast<size_t>(t) * ID + i]) * iks[t] != rk[static_cast<size_t>(t) * ID + i];
              ++ik_n;
            }
          if (!pre) {
            int ld = 0;
            const float* sd = crocinfer::nano_mqa_decode_scores(G.dsc, cap, &ld);
            for (int t = 0; t < L; ++t) {
              if (pos0 + t + 1 <= TOPK) continue;
              std::vector<float> gs = tu::download(q, sd + static_cast<size_t>(t) * ld, pos0 + t + 1);
              double e = 0, mx = 0;
              for (int s = 0; s <= pos0 + t; ++s) {
                e = std::max(e, static_cast<double>(std::fabs(gs[s] - rsc[static_cast<size_t>(t) * Pn + s])));
                mx = std::max(mx, static_cast<double>(std::fabs(rsc[static_cast<size_t>(t) * Pn + s])));
              }
              dscore_err = std::max(dscore_err, e / mx);
            }
          }
        }
        for (int t = 0; t < L; ++t) {
          const int p = pos0 + t;
          double e = 0, rr = 0;
          for (int i = 0; i < QH * HD; ++i) {
            const double ref = ref_out[static_cast<size_t>(t) * 16 * HD + rank * QH * HD + i];
            const double d = tu::bf(out[static_cast<size_t>(t) * QH * HD + i]) - ref;
            e += d * d;
            rr += ref * ref;
          }
          if (p + 1 <= TOPK) {
            e_dense += e, r_dense += rr;
            continue;
          }
          e_sparse += e, r_sparse += rr;
          if (rank != 0) continue;
          std::vector<int> mine(&list[static_cast<size_t>(t) * TOPK], &list[static_cast<size_t>(t) * TOPK] + cnt[t]);
          std::vector<int> ref;
          for (int i = 0; i < kw; ++i)
            if (rtop[static_cast<size_t>(t) * kw + i] >= 0) ref.push_back(static_cast<int>(rtop[static_cast<size_t>(t) * kw + i]));
          std::sort(ref.begin(), ref.end());
          const float* sr = &rsc[static_cast<size_t>(t) * Pn];
          std::vector<double> scd(sr, sr + p + 1);
          std::vector<double> sorted(scd);
          std::nth_element(sorted.begin(), sorted.begin() + (TOPK - 1), sorted.end(), std::greater<double>());
          const double kth = sorted[TOPK - 1];
          double mx = 0;
          for (double x : scd) mx = std::max(mx, std::fabs(x));
          const SelCmp c = compare_sel(mine, ref, scd, kth, 0);
          ++sel_rows;
          const int dn = c.only_a + c.only_b;
          sel_rows_diff += dn > 0;
          flips += dn;
          flips_tie += c.exact_tie;
          {  // the CPU reference (double) on the same bf16 inputs and the same fp8 cache
            const IdxQuery qq = make_query(&r.qi[static_cast<size_t>(t) * IH * ID], &r.wi[static_cast<size_t>(t) * IH]);
            std::vector<double> cs(p + 1);
            par_for(p + 1, [&](int s2) { cs[s2] = score(qq, okeys, s2); });
            const std::vector<int> csel = nref::topk(cs.data(), p + 1);
            std::vector<double> srt(cs);
            std::nth_element(srt.begin(), srt.begin() + (TOPK - 1), srt.end(), std::greater<double>());
            double cmx = 0;
            for (double x : cs) cmx = std::max(cmx, std::fabs(x));
            const SelCmp cc = compare_sel(mine, csel, cs, srt[TOPK - 1], 1e-6 * cmx);
            cpu_flips += cc.only_a + cc.only_b;
            cpu_near += cc.near;
            cpu_tie += cc.exact_tie;
          }
          std::vector<int> d;
          std::set_symmetric_difference(mine.begin(), mine.end(), ref.begin(), ref.end(), std::back_inserter(d));
          for (int s : d) {
            const double g = std::fabs(scd[s] - kth) / mx;
            gap_max = std::max(gap_max, g);
            gap_bins[g < 1e-6 ? 0 : g < 1e-5 ? 1 : g < 1e-4 ? 2 : 3]++;
          }
        }
        pos0 += L;
      }
    }
    std::printf("  %s: indexer keys %ld / %ld values differ; sparse rows %d, %d with a different set, %d flips (%d exact ties; "
                "gap to the 2048th / max|score|: %d <1e-6, %d <1e-5, %d <1e-4, %d larger, max %.1e); decode score err %.1e; "
                "attn rel_rms dense rows %.2e, sparse rows %.2e; vs CPU ref on the same bf16 inputs: %d flips (%d exact ties, "
                "%d within 1e-6)\n",
                B.c_str(), ik_diff, ik_n, sel_rows, sel_rows_diff, flips, flips_tie, gap_bins[0], gap_bins[1], gap_bins[2],
                gap_bins[3], gap_max, dscore_err, std::sqrt(e_dense / std::max(r_dense, 1e-300)),
                std::sqrt(e_sparse / std::max(r_sparse, 1e-300)), cpu_flips, cpu_tie, cpu_near);
    if (cpu_flips != cpu_tie + cpu_near) g_fail = true;
    sycl::free(G.knw, q);
    sycl::free(G.knb, q);
  }
  std::printf("%s\n", g_fail ? "SOME CHECKS FAILED" : "ALL OK");
  return g_fail ? 1 : 0;
}

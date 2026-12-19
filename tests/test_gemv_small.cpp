// SPDX-License-Identifier: Apache-2.0
// Small-shape GEMV (b70/gemv_small.h): correctness against a CPU reference, run-to-run bit
// exactness, and the latency decomposition / tuning benchmarks.
//
//   test_gemv_small check [M]            every chain shape (default config, fusions, reductions)
//                                        vs CPU; bit-exact across repeated runs and between the
//                                        LastArriver and TwoKernel reductions
//   test_gemv_small decomp [M] [reps]    per shape: (a) empty kernel, (b) load-only floor (best
//                                        grid), (c) current persistent-runtime tile kernel (best
//                                        tile), new kernel; eager (device time) and SYCL graph
//   test_gemv_small sweep [M] [reps]     time every valid config of every shape, print the best
//   test_gemv_small scalemode [M] [reps] block scales vs per-column scales, chosen configs
//   test_gemv_small reduce [M] [reps]    cross-WG reduction variants for the chosen configs, and
//                                        producer + consumer pairs (last arriver, two-kernel,
//                                        deferred to the consumer)
//
//   Default config: gs::choose() (XMX for the tuned shapes). CROCINFER_XMX=0 forces the SIMT path,
//   CROCINFER_XCFG="nc,kt,tpw" sets the XMX tile, CROCINFER_CFG="wgs,rpl,cw,bn" the SIMT config;
//   CROCINFER_SWEEP=simt|xmx picks the sweep's path. CROCINFER_SHAPES="KxN,..." sets the shapes (any shape).
//   Timing: weights rotate through ~192 MB of copies, so every kernel reads them from DRAM; x is
//   L2-resident as in a real step. Production shares the GPU: numbers are noisy, take min/median.

#include "crocinfer/gemv_small.h"
#include "crocinfer/persistent.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace gs = crocinfer::gemv_small;
namespace bp = crocinfer::persistent;
namespace syclex = sycl::ext::oneapi::experimental;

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
struct Rng {  // xorshift64*
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  float uni(float a, float b) { return a + (b - a) * static_cast<float>(next() >> 40) / 16777216.0f; }
};

double ns_of(const sycl::event& e) {
  return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                             e.get_profiling_info<sycl::info::event_profiling::command_start>());
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}
double vmin(const std::vector<double>& v) { return v.empty() ? 0 : *std::min_element(v.begin(), v.end()); }

struct Gpu {
  sycl::queue q;
  std::vector<void*> allocs;
  size_t bytes = 0;
  Gpu() : q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}) {}
  ~Gpu() {
    q.wait();
    for (void* p : allocs) sycl::free(p, q);
  }
  void* alloc(size_t n) {
    bytes += n;
    if (bytes > (size_t(900) << 20)) {
      std::printf("refusing to allocate more than 900 MiB on the device\n");
      std::exit(3);
    }
    void* p = sycl::malloc_device(n, q);
    if (!p) {
      std::printf("device allocation of %zu bytes failed\n", n);
      std::exit(3);
    }
    allocs.push_back(p);
    return p;
  }
};

void warmup(sycl::queue& q) {  // the B70 idles at 400 MHz: ~150 ms of ALU work first
  float* sink = sycl::malloc_device<float>(1, q);
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.15) {
    q.parallel_for(sycl::nd_range<1>(256 * 128, 128), [=](sycl::nd_item<1> it) {
       float a = static_cast<float>(it.get_global_id(0)) * 1e-9f, b = 0.999f;
       for (int i = 0; i < (1 << 19); ++i) a = a * b + 1e-7f;
       if (a == 12345.f) *sink = a;
     }).wait();
  }
  sycl::free(sink, q);
}

struct Shape {
  int K, N;
};
std::vector<Shape> shapes_env() {
  std::vector<Shape> all = {{8192, 256}, {256, 8192}, {2048, 6144}, {2048, 2048},
                            {2048, 1024}, {512, 2048}, {2048, 256},  {2048, 128}};
  const char* only = std::getenv("CROCINFER_SHAPES");  // "KxN,..." (any shape, not only the list above)
  if (!only) return all;
  std::vector<Shape> r;
  const std::string list(only);
  for (size_t pos = 0; pos < list.size();) {
    size_t end = list.find(',', pos);
    if (end == std::string::npos) end = list.size();
    Shape s{};
    if (std::sscanf(list.substr(pos, end - pos).c_str(), "%dx%d", &s.K, &s.N) == 2) r.push_back(s);
    pos = end + 1;
  }
  return r;
}

// Device arenas: rotating weight copies (random fp8, no NaN), scales, activations.
constexpr size_t kArena = size_t(192) << 20;
struct Rig {
  Gpu& g;
  int M;
  uint8_t* w = nullptr;  // kArena bytes
  float* sc = nullptr;   // kScales floats
  static constexpr size_t kScales = size_t(1) << 20;
  uint16_t *x = nullptr, *gamma = nullptr, *res = nullptr;
  void* out = nullptr;
  float* scratch = nullptr;
  uint32_t* ctr = nullptr;
  uint32_t* sink = nullptr;
  static constexpr size_t kScratch = size_t(4) << 20;  // floats
  std::vector<uint8_t> w_h;  // first 16 MB of the arena (enough for copy 0 of every shape)
  std::vector<float> sc_h;
  std::vector<uint16_t> x_h, gamma_h, res_h;
  // persistent runtime buffers
  bp::DeviceBuffers pb;

  Rig(Gpu& gpu, int m) : g(gpu), M(m) {
    w = static_cast<uint8_t*>(g.alloc(kArena));
    sc = static_cast<float*>(g.alloc(kScales * 4));
    x = static_cast<uint16_t*>(g.alloc(8 * 8192 * 2));
    gamma = static_cast<uint16_t*>(g.alloc(8192 * 2));
    res = static_cast<uint16_t*>(g.alloc(8 * 8192 * 4));
    out = g.alloc(8 * 8192 * 4);
    scratch = static_cast<float*>(g.alloc(kScratch * 4));
    ctr = static_cast<uint32_t*>(g.alloc(1 << 20));
    sink = static_cast<uint32_t*>(g.alloc(256));
    pb.plan = g.alloc(size_t(16) << 20);
    pb.state = g.alloc(size_t(8) << 20);
    pb.scratch = static_cast<float*>(g.alloc(size_t(64) << 20));
    Rng rng(42);
    std::vector<uint8_t> chunk(size_t(16) << 20);
    for (size_t off = 0; off < kArena; off += chunk.size()) {
      for (size_t i = 0; i < chunk.size(); i += 8) {
        uint64_t v = rng.next();
        for (int j = 0; j < 8; ++j) {
          uint8_t b = static_cast<uint8_t>(v >> (8 * j));
          if ((b & 0x7F) == 0x7F) b ^= 1;
          chunk[i + j] = b;
        }
      }
      if (off == 0) w_h = chunk;
      g.q.memcpy(w + off, chunk.data(), chunk.size()).wait();
    }
    sc_h.resize(kScales);
    for (auto& s : sc_h) s = rng.uni(0.75f, 1.25f) * 0.01f;
    g.q.memcpy(sc, sc_h.data(), kScales * 4).wait();
    x_h.resize(8 * 8192);
    for (auto& v : x_h) v = fbf16(rng.uni(-1.7f, 1.7f));
    gamma_h.resize(8192);
    for (auto& v : gamma_h) v = fbf16(rng.uni(0.8f, 1.2f));
    res_h.resize(8 * 8192);
    for (auto& v : res_h) v = fbf16(rng.uni(-2.f, 2.f));
    g.q.memcpy(x, x_h.data(), x_h.size() * 2).wait();
    g.q.memcpy(gamma, gamma_h.data(), gamma_h.size() * 2).wait();
    g.q.memset(ctr, 0, 1 << 20).wait();
    g.q.memset(sink, 0, 256).wait();
  }
  int copies(Shape s) const { return static_cast<int>(kArena / (static_cast<size_t>(s.K) * s.N)); }
  const uint8_t* wcopy(Shape s, int i) const { return w + static_cast<size_t>(i % copies(s)) * s.K * s.N; }
  // copy i of the scales: block scales [K/128][N/128] or per-column [N], 256 B aligned
  const float* scopy(Shape s, int i) const {
    const size_t n = std::max(static_cast<size_t>(s.K / 128) * (s.N / 128), static_cast<size_t>(s.N));
    return sc + ((static_cast<size_t>(i % copies(s)) * n) % (kScales - n - 64)) / 64 * 64;
  }
  // rotation length: enough distinct copies that nothing is still in L2 when it comes round again
  int rot(Shape s) const {
    const size_t b = static_cast<size_t>(s.K) * s.N;
    int r = static_cast<int>((size_t(128) << 20) / b);
    r = std::max(r, 32);
    return std::min({r, 512, copies(s)});
  }
  gs::Desc desc(Shape s, int i) const {
    gs::Desc d;
    d.M = M;
    d.K = s.K;
    d.N = s.N;
    d.x = x;
    d.ldx = s.K;
    d.w = wcopy(s, i);
    d.scale = scopy(s, i);
    d.out = out;
    d.ldo = s.N;
    return d;
  }
};

// ---- timing --------------------------------------------------------------------------------

struct Timing {
  double ev_med = 0, ev_min = 0;  // eager: device time per kernel instance (event)
  double g_med = 0, g_min = 0;    // graph: wall per instance (graph of R instances)
};
// enqueue(evs) enqueues R instances and appends, per instance, its first and last event.
using Enq = std::function<void(std::vector<std::pair<sycl::event, sycl::event>>*)>;

double inst_ns(const std::pair<sycl::event, sycl::event>& p) {
  return static_cast<double>(p.second.get_profiling_info<sycl::info::event_profiling::command_end>() -
                             p.first.get_profiling_info<sycl::info::event_profiling::command_start>());
}

Timing time_eager(Gpu& g, int reps, const Enq& enq) {
  std::vector<double> per;
  for (int r = 0; r < reps; ++r) {
    std::vector<std::pair<sycl::event, sycl::event>> evs;
    enq(&evs);
    g.q.wait();
    std::vector<double> t;
    for (auto& e : evs) t.push_back(inst_ns(e));
    per.push_back(median(t));
  }
  Timing T;
  T.ev_med = median(per);
  T.ev_min = vmin(per);
  return T;
}
void time_graph(Gpu& g, int reps, int R, const Enq& enq, Timing& T) {
  syclex::command_graph<syclex::graph_state::modifiable> graph(g.q.get_context(), g.q.get_device());
  graph.begin_recording(g.q);
  enq(nullptr);
  graph.end_recording(g.q);
  auto ge = graph.finalize();
  g.q.ext_oneapi_graph(ge).wait();
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    const auto w0 = std::chrono::steady_clock::now();
    g.q.ext_oneapi_graph(ge).wait();
    t.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count() / R);
  }
  T.g_med = median(t);
  T.g_min = vmin(t);
}

Enq enq_small(Rig& rig, Shape s, const gs::Config& c, int R, bool scol = false) {
  return [&rig, s, c, R, scol](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
    for (int i = 0; i < R; ++i) {
      gs::Desc d = rig.desc(s, i);
      d.scale_per_col = scol;
      if (c.reduce == gs::Reduce::Atomic) {
        gs::Desc da = d;
        da.out_f32 = true;
        auto e = gs::run(rig.g.q, da, c, rig.scratch, rig.ctr);
        if (evs) evs->push_back({e, e});
        continue;
      }
      if (evs) {
        std::vector<sycl::event> ev;
        gs::run(rig.g.q, d, c, rig.scratch, rig.ctr, &ev);
        evs->push_back({ev.front(), ev.back()});
      } else {
        gs::run(rig.g.q, d, c, rig.scratch, rig.ctr);
      }
    }
  };
}

// ---- CPU reference ---------------------------------------------------------------------------

std::vector<double> ref_gemv(const Rig& rig, const gs::Desc& d, Shape s) {
  const uint8_t* w = rig.w_h.data();  // copy 0
  const float* sc = rig.sc_h.data();
  float lut[256];
  for (int b = 0; b < 256; ++b) lut[b] = e4m3(static_cast<uint8_t>(b));
  std::vector<double> y(static_cast<size_t>(d.M) * s.N, 0.0);
  for (int m = 0; m < d.M; ++m) {
    std::vector<double> xv(s.K);
    for (int k = 0; k < s.K; ++k) xv[k] = bf16f(rig.x_h[static_cast<size_t>(m) * d.ldx + k]);
    if (d.norm_gamma) {
      for (int q0 = 0; q0 < s.K; q0 += d.norm_d) {
        double ss = 0;
        for (int k = q0; k < q0 + d.norm_d; ++k) ss += xv[k] * xv[k];
        const double inv = 1.0 / std::sqrt(ss / d.norm_d + d.norm_eps);
        for (int k = q0; k < q0 + d.norm_d; ++k)
          xv[k] = bf16f(fbf16(static_cast<float>(xv[k] * inv * bf16f(rig.gamma_h[k]))));
      }
    }
    for (int k = 0; k < s.K; ++k) {
      const uint8_t* row = w + static_cast<size_t>(k) * s.N;
      const float* srow = sc + static_cast<size_t>(k / 128) * (s.N / 128);
      double* yr = y.data() + static_cast<size_t>(m) * s.N;
      if (d.scale_per_col)
        for (int n = 0; n < s.N; ++n) yr[n] += xv[k] * (static_cast<double>(lut[row[n]]) * sc[n]);
      else
        for (int n = 0; n < s.N; ++n) yr[n] += xv[k] * (static_cast<double>(lut[row[n]]) * srow[n >> 7]);
    }
  }
  return y;
}

// Config under test: choose(), which picks the XMX path for the tuned shapes. CROCINFER_XMX=0 forces the
// SIMT path; CROCINFER_XCFG="nc,kt,tpw" overrides the XMX tile.
gs::Config base_cfg(int M, Shape s) {
  gs::Config c = gs::choose(M, s.K, s.N);
  if (const char* v = std::getenv("CROCINFER_XMX"); v && !std::atoi(v)) {
    c = gs::Config();
    c.bn = s.N >= 256 ? 256 : s.N;
  }
  if (const char* x = std::getenv("CROCINFER_XCFG")) {
    c.xmx = true;
    std::sscanf(x, "%d,%d,%d", &c.nc, &c.kt, &c.tpw);
  }
  return c;
}

// ---- check -----------------------------------------------------------------------------------

int cmd_check(Gpu& g, int M) {
  Rig rig(g, M);
  bool all = true;
  std::printf("check M=%d%s (tolerance: rel_l2 < 3e-3 vs a double CPU reference; bf16 output)\n", M,
              base_cfg(M, {2048, 2048}).xmx ? " XMX" : "");
  for (Shape s : shapes_env()) {
    struct Case {
      const char* name;
      bool norm, resid, f32;
      gs::Reduce red;
      bool scol = false;
    };
    std::vector<Case> cases = {{"plain", false, false, false, gs::Reduce::LastArriver},
                               {"two-kernel", false, false, false, gs::Reduce::TwoKernel},
                               {"f32 out", false, false, true, gs::Reduce::LastArriver},
                               {"atomic (exp.)", false, false, true, gs::Reduce::Atomic},
                               {"per-col", false, false, false, gs::Reduce::LastArriver, true},
                               {"per-col 2k", false, false, false, gs::Reduce::TwoKernel, true},
                               {"per-col f32", false, false, true, gs::Reduce::LastArriver, true}};
    if (s.K % 2048 == 0) cases.push_back({"norm", true, false, false, gs::Reduce::LastArriver});
    if (s.N == 2048) cases.push_back({"residual", false, true, false, gs::Reduce::LastArriver});
    std::vector<uint16_t> plain_bits[2];  // block scales, per-column scales
    for (const Case& cs : cases) {
      gs::Desc d = rig.desc(s, 0);
      d.out_f32 = cs.f32;
      d.scale_per_col = cs.scol;
      if (cs.norm) {
        d.norm_gamma = rig.gamma;
        d.norm_d = 2048;
      }
      std::vector<uint16_t> res0;
      if (cs.resid) {
        d.residual = rig.res;
        d.ldr = s.N;
        d.out = rig.res;  // in place, as in the chain
        res0.assign(rig.res_h.begin(), rig.res_h.begin() + static_cast<size_t>(M) * s.N);
      }
      gs::Config c = base_cfg(M, s);
      c.reduce = cs.red;
      const std::string why = gs::check(d, c);
      if (!why.empty()) {
        std::printf("  %5dx%-5d %-14s skipped: %s\n", s.K, s.N, cs.name, why.c_str());
        continue;
      }
      const size_t n = static_cast<size_t>(M) * s.N;
      std::vector<uint8_t> first, cur(n * 4);
      bool exact = true;
      for (int rep = 0; rep < 3; ++rep) {
        if (cs.resid) g.q.memcpy(rig.res, res0.data(), n * 2).wait();
        gs::run(g.q, d, c, rig.scratch, rig.ctr).wait();
        g.q.memcpy(cur.data(), d.out, n * (cs.f32 ? 4 : 2)).wait();
        if (rep == 0)
          first = cur;
        else
          exact &= std::memcmp(first.data(), cur.data(), n * (cs.f32 ? 4 : 2)) == 0;
      }
      std::vector<double> ref = ref_gemv(rig, d, s);
      double num = 0, den = 0;
      for (size_t i = 0; i < n; ++i) {
        double r = ref[i];
        if (cs.resid) r = bf16f(fbf16(bf16f(fbf16(static_cast<float>(r))) + bf16f(res0[i])));
        float got;
        if (cs.f32)
          std::memcpy(&got, first.data() + 4 * i, 4);
        else {
          uint16_t b;
          std::memcpy(&b, first.data() + 2 * i, 2);
          got = bf16f(b);
        }
        num += (got - r) * (got - r);
        den += r * r;
      }
      const double rel = std::sqrt(num / std::max(den, 1e-30));
      bool same_as_plain = true;
      if (!cs.f32 && !cs.norm && !cs.resid) {
        std::vector<uint16_t> bits(n);
        std::memcpy(bits.data(), first.data(), n * 2);
        std::vector<uint16_t>& pb = plain_bits[cs.scol ? 1 : 0];
        if (pb.empty())
          pb = bits;
        else
          same_as_plain = bits == pb;
      }
      const bool det_required = cs.red != gs::Reduce::Atomic;
      const bool ok = rel < 3e-3 && (exact || !det_required) && same_as_plain;
      all &= ok;
      std::printf("  %5dx%-5d %-14s %-18s ks %3d wgs %4d  rel_l2 %.2e  run-to-run %s%s  -> %s\n", s.K, s.N, cs.name,
                  gs::describe(c).c_str(), gs::k_slices(d, c), gs::num_wgs(d, c), rel,
                  exact ? "bit-exact" : "DIFFERS", same_as_plain ? "" : "  (differs from last-arriver)",
                  ok ? "PASS" : "FAIL");
    }
  }
  // Deferred reduction (XMX): producer 2048x256 leaves slices, consumer 256x2048 sums them while
  // loading x. Checked against the CPU chain (producer output rounded to bf16) and bit-exact vs
  // the same pair with the producer's slices reduced in-kernel (last arriver).
  if (base_cfg(M, {2048, 2048}).xmx && (M == 1 || M == 2 || M == 4)) {
    Shape s1{2048, 256}, s2{256, 2048};
    gs::Config c1 = base_cfg(M, s1), c2 = base_cfg(M, s2);
    c1.kt = 64;
    c1.tpw = 4;  // ks = 8
    c2.kt = 256;
    c2.tpw = 1;
    gs::Desc d1 = rig.desc(s1, 0), d2 = rig.desc(s2, 1);
    uint16_t* mid = rig.res;  // bf16 [M][256]
    d1.out = mid;
    d1.ldo = 256;
    d2.x = mid;
    d2.ldx = 256;
    const size_t n2 = static_cast<size_t>(M) * 2048;
    std::vector<uint16_t> a(n2), b(n2);
    c1.reduce = gs::Reduce::LastArriver;
    gs::run(g.q, d1, c1, rig.scratch, rig.ctr);
    gs::run(g.q, d2, c2, rig.scratch + (1 << 20), rig.ctr + 4096).wait();
    g.q.memcpy(a.data(), rig.out, n2 * 2).wait();
    std::vector<uint16_t> midh(static_cast<size_t>(M) * 256);
    g.q.memcpy(midh.data(), mid, midh.size() * 2).wait();
    c1.reduce = gs::Reduce::Defer;
    gs::Desc d2p = d2;
    d2p.x = nullptr;
    d2p.xp = rig.scratch;
    d2p.xp_parts = gs::k_slices(d1, c1);
    d2p.xp_stride = static_cast<size_t>(M) * 256;
    d2p.xp_round = true;
    bool exact = true;
    for (int rep = 0; rep < 3; ++rep) {
      g.q.memset(rig.out, 0, n2 * 2).wait();
      gs::run(g.q, d1, c1, rig.scratch, rig.ctr);
      gs::run(g.q, d2p, c2, rig.scratch + (1 << 20), rig.ctr + 4096).wait();
      g.q.memcpy(b.data(), rig.out, n2 * 2).wait();
      exact &= a == b;
    }
    // CPU: consumer on the device's bf16 mid values
    const std::vector<uint16_t> xsave = rig.x_h;
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < 256; ++k) rig.x_h[static_cast<size_t>(m) * 256 + k] = midh[static_cast<size_t>(m) * 256 + k];
    gs::Desc dr = d2;
    dr.ldx = 256;
    // reference weights: copy 1 of 256x2048 is at offset K*N in the host mirror
    std::vector<uint8_t> wsave = rig.w_h;
    std::vector<float> ssave = rig.sc_h;
    std::memmove(rig.w_h.data(), rig.w_h.data() + static_cast<size_t>(256) * 2048, static_cast<size_t>(256) * 2048);
    const size_t ns = 2 * 16, soff = static_cast<size_t>(rig.scopy(s2, 1) - rig.sc);
    std::memmove(rig.sc_h.data(), rig.sc_h.data() + soff, ns * 4);
    std::vector<double> ref = ref_gemv(rig, dr, s2);
    rig.x_h = xsave;
    rig.w_h = wsave;
    rig.sc_h = ssave;
    double num = 0, den = 0;
    for (size_t i = 0; i < n2; ++i) {
      num += (bf16f(b[i]) - ref[i]) * (bf16f(b[i]) - ref[i]);
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / den);
    const bool ok = rel < 3e-3 && exact;
    all &= ok;
    std::printf("  defer pair 2048x256 (%s, %d slices) -> 256x2048 (%s): rel_l2 %.2e, %s last-arriver pair -> %s\n",
                gs::describe(c1).c_str(), gs::k_slices(d1, c1), gs::describe(c2).c_str(), rel,
                exact ? "bit-identical to the" : "DIFFERS from the", ok ? "PASS" : "FAIL");
  }
  std::printf("%s\n", all ? "ALL PASS" : "SOME FAILED");
  return all ? 0 : 1;
}

// ---- sweep -----------------------------------------------------------------------------------

// CROCINFER_SWEEP=simt|xmx limits the sweep to one path (default both).
std::vector<gs::Config> all_configs(const gs::Desc& d) {
  std::vector<gs::Config> r;
  const char* which = std::getenv("CROCINFER_SWEEP");
  const bool simt = !which || std::string(which) != "xmx", xmx = !which || std::string(which) != "simt";
  if (xmx)
    for (int nc : {16, 32, 64})
      for (int kt : {32, 64, 128, 256})
        for (int tpw : {1, 2, 4, 8, 16}) {
          gs::Config c;
          c.xmx = true;
          c.nc = nc;
          c.kt = kt;
          c.tpw = tpw;
          if (!gs::check(d, c).empty()) continue;
          const int nwg = gs::num_wgs(d, c);
          if (nwg < 8 || nwg > 8192 || gs::k_slices(d, c) > 64) continue;
          r.push_back(c);
        }
  if (!simt) return r;
  for (int wgs : {64, 128, 256, 512})
    for (int rpl : {4, 8, 16, 32})
      for (int cw : {16, 32})
        for (int bn = cw; bn <= std::min(d.N, 4096); bn *= 2) {
          gs::Config c;
          c.wgs = wgs;
          c.rpl = rpl;
          c.cw = cw;
          c.bn = bn;
          if (!gs::check(d, c).empty()) continue;
          const int n = gs::num_wgs(d, c);
          if (n < 16 || n > 4096 || gs::k_slices(d, c) > 128) continue;
          r.push_back(c);
        }
  return r;
}

struct Ranked {
  gs::Config c;
  Timing t;
};

std::vector<Ranked> sweep_shape(Gpu& g, Rig& rig, Shape s, int reps, int keep) {
  const int R = rig.rot(s);
  std::vector<Ranked> res;
  for (const gs::Config& c : all_configs(rig.desc(s, 0))) {
    if (gs::scratch_floats(rig.desc(s, 0), c) > Rig::kScratch) continue;
    res.push_back({c, time_eager(g, reps, enq_small(rig, s, c, R))});
  }
  std::sort(res.begin(), res.end(), [](const Ranked& a, const Ranked& b) { return a.t.ev_med < b.t.ev_med; });
  if (static_cast<int>(res.size()) > keep) res.resize(keep);
  for (Ranked& x : res) time_graph(g, reps, R, enq_small(rig, s, x.c, R), x.t);
  std::sort(res.begin(), res.end(), [](const Ranked& a, const Ranked& b) { return a.t.g_med < b.t.g_med; });
  return res;
}

int cmd_sweep(Gpu& g, int M, int reps) {
  Rig rig(g, M);
  for (Shape s : shapes_env()) {
    auto res = sweep_shape(g, rig, s, reps, 8);
    const double mb = static_cast<double>(s.K) * s.N;
    std::printf("M=%d %5dx%-5d (%.2f MB):", M, s.K, s.N, mb / 1e6);
    for (size_t i = 0; i < res.size() && i < 5; ++i)
      std::printf("  %s ks%d/%dwg ev %.2f graph %.2f (%.0f GB/s)", gs::describe(res[i].c).c_str(),
                  gs::k_slices(rig.desc(s, 0), res[i].c), gs::num_wgs(rig.desc(s, 0), res[i].c), res[i].t.ev_med / 1e3,
                  res[i].t.g_med / 1e3, mb / res[i].t.g_med);
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}

// ---- decomposition ---------------------------------------------------------------------------

gs::Config cfg_env(int M, Shape s) {
  gs::Config c = base_cfg(M, s);
  if (c.xmx) return c;
  if (const char* v = std::getenv("CROCINFER_CFG")) std::sscanf(v, "%d,%d,%d,%d", &c.wgs, &c.rpl, &c.cw, &c.bn);
  return c;
}

// Current runtime: R chained GEMV tasks with tile (bn, bk), one kernel per task.
struct OldTile {
  int bn, bk;
  Timing t;
};
bool old_program(Rig& rig, Shape s, int bn, int bk, int R, bp::Program& p) {
  int prev = -1;
  for (int i = 0; i < R; ++i) {
    bp::GemvDesc d;
    d.x = rig.x;
    d.ldx = s.K;
    d.w = rig.wcopy(s, i);
    d.scale = rig.scopy(s, i);
    d.out = rig.out;
    d.ldo = s.N;
    d.K = s.K;
    d.N = s.N;
    d.bn = bn;
    d.bk = bk;
    prev = prev < 0 ? p.gemv(d) : p.gemv(d, {prev});
  }
  try {
    p.finalize(128, size_t(16) << 20, 128);
  } catch (const std::exception&) {
    return false;
  }
  if (p.plan_bytes() > (size_t(16) << 20) || p.state_bytes() > (size_t(8) << 20)) return false;
  return true;
}
Enq enq_old(Rig& rig, const bp::Program& p) {
  return [&rig, &p](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
    if (!evs) {
      bp::run_per_op(rig.g.q, p, rig.pb);
      return;
    }
    std::vector<sycl::event> ev;
    bp::run_per_op(rig.g.q, p, rig.pb, &ev);
    for (auto& e : ev) evs->push_back({e, e});
  };
}
OldTile best_old(Gpu& g, Rig& rig, Shape s, int reps) {
  const int R = std::min(rig.rot(s), 256);
  std::vector<OldTile> res;
  for (int bn : {128, 256, 512, 1024})
    for (int bk = 64; bk <= s.K; bk *= 2) {
      if (!bp::gemv_tile_valid(s.K, s.N, bn, bk, 128)) continue;
      if ((s.N / bn) * (s.K / bk) > 4096) continue;
      bp::Program p(rig.M);
      if (!old_program(rig, s, bn, bk, R, p)) continue;
      p.upload(g.q, rig.pb.plan, rig.pb.scratch);
      g.q.memset(rig.pb.state, 0, p.state_bytes()).wait();
      res.push_back({bn, bk, time_eager(g, reps, enq_old(rig, p))});
    }
  std::sort(res.begin(), res.end(), [](const OldTile& a, const OldTile& b) { return a.t.ev_med < b.t.ev_med; });
  if (res.size() > 3) res.resize(3);
  for (OldTile& o : res) {
    bp::Program p(rig.M);
    old_program(rig, s, o.bn, o.bk, R, p);
    p.upload(g.q, rig.pb.plan, rig.pb.scratch);
    g.q.memset(rig.pb.state, 0, p.state_bytes()).wait();
    time_graph(g, reps, R, enq_old(rig, p), o.t);
  }
  std::sort(res.begin(), res.end(), [](const OldTile& a, const OldTile& b) { return a.t.g_med < b.t.g_med; });
  return res.empty() ? OldTile{0, 0, {}} : res.front();
}

struct LoadBest {
  gs::LoadCfg c;
  Timing t;
};
LoadBest best_load(Gpu& g, Rig& rig, Shape s, int reps) {
  const int R = rig.rot(s);
  const size_t bytes = static_cast<size_t>(s.K) * s.N, sbytes = static_cast<size_t>(s.K / 128) * (s.N / 128) * 4;
  auto enq = [&](const gs::LoadCfg& c) -> Enq {
    return [&rig, s, c, R, bytes, sbytes](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
      for (int i = 0; i < R; ++i) {
        auto e = gs::load_only(rig.g.q, rig.wcopy(s, i), bytes, rig.scopy(s, i), sbytes, c, rig.sink);
        if (evs) evs->push_back({e, e});
      }
    };
  };
  std::vector<LoadBest> res;
  for (int nwg : {16, 32, 64, 96, 128, 192, 256, 384, 512, 1024, 2048})
    for (int wgs : {64, 128, 256, 512, 1024})
      for (int bpl : {16, 32, 64}) {
        gs::LoadCfg c{nwg, wgs, bpl};
        if (!gs::load_cfg_ok(bytes, c)) continue;
        res.push_back({c, time_eager(g, reps, enq(c))});
      }
  std::sort(res.begin(), res.end(), [](const LoadBest& a, const LoadBest& b) { return a.t.ev_med < b.t.ev_med; });
  if (res.size() > 4) res.resize(4);
  for (LoadBest& l : res) time_graph(g, reps, R, enq(l.c), l.t);
  std::sort(res.begin(), res.end(), [](const LoadBest& a, const LoadBest& b) { return a.t.g_med < b.t.g_med; });
  return res.front();
}

int cmd_decomp(Gpu& g, int M, int reps) {
  Rig rig(g, M);
  // (a) empty kernels
  auto enq_empty = [&](int nwg, int wgs, int R) -> Enq {
    return [&g, nwg, wgs, R](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
      for (int i = 0; i < R; ++i) {
        auto e = gs::empty_kernel(g.q, nwg, wgs);
        if (evs) evs->push_back({e, e});
      }
    };
  };
  std::printf("M=%d, %d reps; us per kernel: eager = device time (event), graph = wall / instances in a graph\n", M,
              reps);
  for (auto [nwg, wgs] : std::vector<std::pair<int, int>>{{1, 64}, {32, 256}, {128, 256}, {512, 256}, {1024, 512}}) {
    Timing t = time_eager(g, reps, enq_empty(nwg, wgs, 256));
    time_graph(g, reps, 256, enq_empty(nwg, wgs, 256), t);
    std::printf("(a) empty kernel %4d x %3d: eager %.2f us, graph %.2f us (min %.2f)\n", nwg, wgs, t.ev_med / 1e3,
                t.g_med / 1e3, t.g_min / 1e3);
  }
  std::printf("\n| shape | MB | (b) floor eager / graph | (b) grid | (c) current eager / graph | tile | new eager / graph "
              "| new config | new GB/s (graph) | new %% of floor (graph) | current %% of floor |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (Shape s : shapes_env()) {
    const double mb = static_cast<double>(s.K) * s.N;
    LoadBest lb = best_load(g, rig, s, reps);
    OldTile ot = best_old(g, rig, s, reps);
    const int R = rig.rot(s);
    const gs::Config c = cfg_env(M, s);
    Timing nt = time_eager(g, reps, enq_small(rig, s, c, R));
    time_graph(g, reps, R, enq_small(rig, s, c, R), nt);
    std::printf("| %dx%d | %.2f | %.2f / %.2f | %dx%d, %d B | %.2f / %.2f | %dx%d | %.2f / %.2f | %s ks%d %dwg | %.0f | "
                "%.0f%% | %.0f%% |\n",
                s.K, s.N, mb / 1e6, lb.t.ev_med / 1e3, lb.t.g_med / 1e3, lb.c.nwg, lb.c.wgs, lb.c.bpl, ot.t.ev_med / 1e3,
                ot.t.g_med / 1e3, ot.bn, ot.bk, nt.ev_med / 1e3, nt.g_med / 1e3, gs::describe(c).c_str(),
                gs::k_slices(rig.desc(s, 0), c), gs::num_wgs(rig.desc(s, 0), c), mb / nt.g_med,
                100.0 * lb.t.g_med / nt.g_med, 100.0 * lb.t.g_med / ot.t.g_med);
    std::fflush(stdout);
  }
  return 0;
}

// ---- fixed-cost probes ----------------------------------------------------------------------

int cmd_probe(Gpu& g, int reps) {
  Rig rig(g, 1);
  float* buf = static_cast<float*>(g.alloc(1 << 22));
  auto run = [&](const char* name, std::function<sycl::event()> f) {
    Enq e = [f](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
      for (int i = 0; i < 256; ++i) {
        auto ev = f();
        if (evs) evs->push_back({ev, ev});
      }
    };
    Timing t = time_eager(g, reps, e);
    time_graph(g, reps, 256, e, t);
    std::printf("| %-58s | %.2f | %.2f |\n", name, t.ev_med / 1e3, t.g_med / 1e3);
  };
  std::printf("| probe | eager us | graph us |\n|---|---|---|\n");
  for (int nwg : {1, 32, 256}) {
    char n1[96], n2[96], n3[96], n4[96];
    std::snprintf(n1, sizeof n1, "empty, %d WGs x 128", nwg);
    std::snprintf(n2, sizeof n2, "one 4 B store per lane, %d WGs x 128", nwg);
    std::snprintf(n3, sizeof n3, "one store by lane 0 of WG 0 only, %d WGs x 128", nwg);
    std::snprintf(n4, sizeof n4, "L2 load (4 B/lane) then store, %d WGs x 128", nwg);
    run(n1, [&, nwg] { return gs::empty_kernel(g.q, nwg, 128); });
    run(n2, [&, nwg] {
      return g.q.parallel_for(sycl::nd_range<1>(nwg * 128, 128), [=](sycl::nd_item<1> it) {
        buf[it.get_global_id(0)] = 1.0f;
      });
    });
    run(n3, [&, nwg] {
      return g.q.parallel_for(sycl::nd_range<1>(nwg * 128, 128), [=](sycl::nd_item<1> it) {
        if (it.get_global_id(0) == 0) buf[0] = 1.0f;
      });
    });
    run(n4, [&, nwg] {
      return g.q.parallel_for(sycl::nd_range<1>(nwg * 128, 128), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        buf[(1 << 19) + i] = buf[i] + 1.0f;
      });
    });
  }
  // a chain of dependent L2 round trips inside one kernel: lane 0 of one WG
  for (int hops : {1, 4, 16}) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "1 WG, %d dependent L2 load hops then store", hops);
    run(nm, [&, hops] {
      return g.q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
        uint32_t j = static_cast<uint32_t>(it.get_global_id(0));
        const uint32_t* u = reinterpret_cast<const uint32_t*>(buf);
        for (int h = 0; h < hops; ++h) j = (u[j & 1023] & 1023u) ^ j;
        buf[(1 << 20) + it.get_global_id(0)] = static_cast<float>(j);
      });
    });
  }
  // store -> release fence chains: one sub-group, 16 dependent (store, fence) pairs
  for (int fence : {0, 1}) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "1 WG, 16 x (store 64 B%s)", fence ? " + device release fence" : "");
    run(nm, [&, fence] {
      return g.q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t l = it.get_local_id(0);
        for (int h = 0; h < 16; ++h) {
          buf[(1 << 20) + h * 64 + l] = static_cast<float>(h);
          if (fence) sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        }
      });
    });
  }
  // atomics: every WG bumps one counter (relaxed), and every WG waits for its own atomic's result
  for (int nwg : {16, 64}) {
    char nm[96];
    std::snprintf(nm, sizeof nm, "%d WGs: one fetch_add each on one counter, result used", nwg);
    uint32_t* ctr = rig.ctr;
    run(nm, [&, nwg, ctr] {
      return g.q.parallel_for(sycl::nd_range<1>(nwg * 128, 128), [=](sycl::nd_item<1> it) {
        if (it.get_local_id(0) == 0) {
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                           sycl::access::address_space::global_space>
              a(ctr[0]);
          const uint32_t o = a.fetch_add(1u);
          if (o == 0xFFFFFFF0u) ctr[64] = o;
        }
      });
    });
  }
  return 0;
}

// ---- XMX layout debug (CROCINFER_GS_DBG=32): registers of thread 0's first 2D load ----------------

int cmd_layout(Gpu& g) {
  Rig rig(g, 1);
  Shape s{2048, 128};
  gs::Config c;
  c.xmx = true;
  c.nc = 16;
  c.kt = 32;
  c.tpw = 1;
  gs::Desc d = rig.desc(s, 0);
  g.q.memset(rig.scratch, 0, 4096).wait();
  gs::run(g.q, d, c, rig.scratch, rig.ctr).wait();
  std::vector<uint32_t> r(128);
  g.q.memcpy(r.data(), rig.scratch, 512).wait();
  // print dwords 0..31 and what rows/cols their bytes are
  auto find = [&](uint8_t b, int& kk, int& nn) {
    for (kk = 0; kk < 32; ++kk)  // first match: random bytes repeat, so a few cells are ambiguous
      for (nn = 0; nn < 16; ++nn)
        if (rig.w_h[static_cast<size_t>(kk) * s.N + nn] == b) return true;
    return false;
  };
  for (int i = 0; i < 128; i += (i % 16 == 1 ? 15 : 1)) {
    std::printf("dw %3d:", i);
    for (int j = 0; j < 4; ++j) {
      const uint8_t b = static_cast<uint8_t>(r[i] >> (8 * j));
      int kk, nn;
      if (find(b, kk, nn))
        std::printf("  (%2d,%2d)", kk, nn);
      else
        std::printf("  (?? %02x)", b);
    }
    std::printf("\n");
  }
  return 0;
}

// One-hot x at row k: y must be row k of W times its block scale. Prints which W entries came out.
int cmd_onehot(Gpu& g, int k) {
  Rig rig(g, 1);
  Shape s{2048, 128};
  gs::Config c;
  c.xmx = true;
  c.nc = 16;
  c.kt = 32;
  c.tpw = 1;
  std::vector<uint16_t> xh(2048, 0);
  xh[k] = fbf16(1.0f);
  g.q.memcpy(rig.x, xh.data(), 4096).wait();
  gs::Desc d = rig.desc(s, 0);
  d.out_f32 = true;
  gs::run(g.q, d, c, rig.scratch, rig.ctr).wait();
  std::vector<float> y(128);
  g.q.memcpy(y.data(), rig.out, 512).wait();
  const float sc = rig.sc_h[(k / 128) * 1];
  for (int n = 0; n < 20; ++n) {
    std::printf("y[%2d] = %10.5f  expect %10.5f  matches W at:", n, y[n], e4m3(rig.w_h[static_cast<size_t>(k) * 128 + n]) * sc);
    int shown = 0;
    for (int kk = (k / 32) * 32; kk < (k / 32) * 32 + 32 && shown < 3; ++kk)
      for (int nn = 0; nn < 128 && shown < 3; ++nn)
        if (y[n] != 0 && std::fabs(e4m3(rig.w_h[static_cast<size_t>(kk) * 128 + nn]) * sc - y[n]) < 1e-6f * std::fabs(y[n])) {
          std::printf(" (%d,%d)", kk, nn);
          ++shown;
        }
    std::printf("\n");
  }
  return 0;
}

// ---- per-phase timestamps (CROCINFER_GS_DBG=16) ----------------------------------------------------

int cmd_phases(Gpu& g, int M, int inst) {
  Rig rig(g, M);
  uint64_t* ts = static_cast<uint64_t*>(g.alloc(size_t(8) << 20));
  std::printf("M=%d, median over %d instances of the per-WG phase durations in sub-group clock ticks\n", M, inst);
  std::printf("| shape | config | kernel ns | ticks: WG start skew | load wait | compute | WG reduce + store | "
              "fence + barrier | atomic | last-arriver sum | WG span (max s3 - min s0) |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (Shape s : shapes_env()) {
    const gs::Config c = cfg_env(M, s);
    const int nwg = gs::num_wgs(rig.desc(s, 0), c);
    std::vector<double> kn, skew, d1, d2, d3, d4, d5, d6, span;
    std::vector<uint64_t> h(static_cast<size_t>(nwg) * 8);
    for (int i = 0; i < inst; ++i) {
      g.q.memset(ts, 0, h.size() * 8).wait();
      gs::Desc d = rig.desc(s, i);
      d.debug_ts = ts;
      auto e = gs::run(g.q, d, c, rig.scratch, rig.ctr);
      e.wait();
      kn.push_back(ns_of(e));
      g.q.memcpy(h.data(), ts, h.size() * 8).wait();
      uint64_t mn = ~0ull, mx = 0, mx3 = 0;
      std::vector<double> a1, a2, a3, a4, a5;
      for (int w = 0; w < nwg; ++w) {
        const uint64_t* t = h.data() + static_cast<size_t>(w) * 8;
        mn = std::min(mn, t[0]);
        mx = std::max(mx, t[0]);
        mx3 = std::max(mx3, t[3]);
        a1.push_back(static_cast<double>(t[1] - t[0]));
        a2.push_back(static_cast<double>(t[2] - t[1]));
        a3.push_back(static_cast<double>(t[3] - t[2]));
        if (t[4]) a4.push_back(static_cast<double>(t[4] - t[3]));
        if (t[5]) a5.push_back(static_cast<double>(t[5] - t[4]));
        if (t[6]) d6.push_back(static_cast<double>(t[6] - t[5]));
      }
      skew.push_back(static_cast<double>(mx - mn));
      span.push_back(static_cast<double>(mx3 - mn));
      d1.push_back(median(a1));
      d2.push_back(median(a2));
      d3.push_back(median(a3));
      if (!a4.empty()) d4.push_back(median(a4));
      if (!a5.empty()) d5.push_back(median(a5));
    }
    std::printf("| %dx%d | %s ks%d %dwg | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |\n", s.K, s.N,
                gs::describe(c).c_str(), gs::k_slices(rig.desc(s, 0), c), nwg, median(kn), median(skew), median(d1),
                median(d2), median(d3), median(d4), median(d5), median(d6), median(span));
    std::fflush(stdout);
  }
  return 0;
}

// ---- reduction variants ------------------------------------------------------------------------

int cmd_reduce(Gpu& g, int M, int reps) {
  Rig rig(g, M);
  std::printf("M=%d: us per GEMV (eager device time / graph); two-kernel eager = partial kernel + sum kernel\n", M);
  std::printf("| shape | config | ks | last-arriver | two-kernel | (partials only) | atomic f32 (exp.) |\n|---|---|---|---|---|---|---|\n");
  for (Shape s : shapes_env()) {
    const int R = rig.rot(s);
    gs::Config c = cfg_env(M, s);
    const gs::Desc d0 = rig.desc(s, 0);
    Timing t[3];
    for (int v = 0; v < 3; ++v) {
      gs::Config cv = c;
      cv.reduce = static_cast<gs::Reduce>(v);
      if (c.xmx && v == 2) continue;  // no atomic variant on the XMX path
      t[v] = time_eager(g, reps, enq_small(rig, s, cv, R));
      time_graph(g, reps, R, enq_small(rig, s, cv, R), t[v]);
    }
    // partial kernel alone: two-kernel's first event
    double part = 0;
    {
      gs::Config cv = c;
      cv.reduce = gs::Reduce::TwoKernel;
      std::vector<double> v;
      for (int r = 0; r < reps; ++r) {
        std::vector<double> one;
        for (int i = 0; i < R; ++i) {
          std::vector<sycl::event> ev;
          gs::run(g.q, rig.desc(s, i), cv, rig.scratch, rig.ctr, &ev);
          g.q.wait();
          one.push_back(ns_of(ev.front()));
        }
        v.push_back(median(one));
      }
      part = median(v);
    }
    std::printf("| %dx%d | %s | %d | %.2f / %.2f | %.2f / %.2f | %.2f | %.2f / %.2f |\n", s.K, s.N,
                gs::describe(c).c_str(), gs::k_slices(d0, c), t[0].ev_med / 1e3, t[0].g_med / 1e3, t[1].ev_med / 1e3,
                t[1].g_med / 1e3, part / 1e3, t[2].ev_med / 1e3, t[2].g_med / 1e3);
    std::fflush(stdout);
  }
  // Producer + consumer pairs as in the chain: the producer's split-K slices summed by its last
  // work-group, by a second kernel, or deferred to the consumer (which sums them while loading x).
  if (!cfg_env(M, {2048, 2048}).xmx) return 0;
  std::printf("\nM=%d: producer + consumer pair, us per pair (eager span / graph)\n", M);
  std::printf("| pair | producer config | ks | last-arriver | two-kernel | deferred to consumer |\n|---|---|---|---|---|---|\n");
  const Shape pairs[][2] = {{{8192, 256}, {256, 8192}}, {{2048, 256}, {256, 2048}}, {{2048, 128}, {128, 2048}}};
  for (const auto& pr : pairs) {
    const Shape s1 = pr[0], s2 = pr[1];
    const gs::Config c1 = cfg_env(M, s1), c2 = cfg_env(M, s2);
    if (!c1.xmx || !c2.xmx) continue;
    const int R = std::min(rig.rot(s1), rig.rot(s2));
    const int ks = gs::k_slices(rig.desc(s1, 0), c1);
    Timing t[3];
    for (int v = 0; v < 3; ++v) {
      gs::Config cv = c1;
      cv.reduce = v == 0 ? gs::Reduce::LastArriver : v == 1 ? gs::Reduce::TwoKernel : gs::Reduce::Defer;
      Enq enq = [&rig, s1, s2, cv, c2, R, M, ks](std::vector<std::pair<sycl::event, sycl::event>>* evs) {
        for (int i = 0; i < R; ++i) {
          gs::Desc d1 = rig.desc(s1, i), d2 = rig.desc(s2, i);
          d1.out = rig.res;
          d1.ldo = s1.N;
          d2.x = rig.res;
          d2.ldx = s1.N;
          if (cv.reduce == gs::Reduce::Defer) {
            d2.x = nullptr;
            d2.xp = rig.scratch;
            d2.xp_parts = ks;
            d2.xp_stride = static_cast<size_t>(M) * s1.N;
            d2.xp_round = true;
          }
          std::vector<sycl::event> ev;
          gs::run(rig.g.q, d1, cv, rig.scratch, rig.ctr, evs ? &ev : nullptr);
          gs::run(rig.g.q, d2, c2, rig.scratch + (1 << 20), rig.ctr + 4096, evs ? &ev : nullptr);
          if (evs) evs->push_back({ev.front(), ev.back()});
        }
      };
      if (!gs::check(rig.desc(s1, 0), cv).empty()) continue;
      t[v] = time_eager(g, reps, enq);
      time_graph(g, reps, R, enq, t[v]);
    }
    std::printf("| %dx%d -> %dx%d | %s | %d | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f |\n", s1.K, s1.N, s2.K, s2.N,
                gs::describe(c1).c_str(), ks, t[0].ev_med / 1e3, t[0].g_med / 1e3, t[1].ev_med / 1e3, t[1].g_med / 1e3,
                t[2].ev_med / 1e3, t[2].g_med / 1e3);
    std::fflush(stdout);
  }
  return 0;
}

// Block scales vs per-column scales with the chosen config of every shape.
int cmd_scalemode(Gpu& g, int M, int reps) {
  Rig rig(g, M);
  std::printf("M=%d: us per GEMV, eager (device, median) / graph (wall per instance, median); weights from DRAM\n", M);
  std::printf("| shape | config | block scales | per-column scales | col - block (graph) |\n|---|---|---|---|---|\n");
  for (Shape s : shapes_env()) {
    const int R = rig.rot(s);
    const gs::Config c = cfg_env(M, s);
    Timing t[2];
    for (int v = 0; v < 2; ++v) {
      gs::Desc d = rig.desc(s, 0);
      d.scale_per_col = v == 1;
      if (!gs::check(d, c).empty()) continue;
      t[v] = time_eager(g, reps, enq_small(rig, s, c, R, v == 1));
      time_graph(g, reps, R, enq_small(rig, s, c, R, v == 1), t[v]);
    }
    std::printf("| %dx%d | %s | %.2f / %.2f | %.2f / %.2f | %+.2f |\n", s.K, s.N, gs::describe(c).c_str(),
                t[0].ev_med / 1e3, t[0].g_med / 1e3, t[1].ev_med / 1e3, t[1].g_med / 1e3, (t[1].g_med - t[0].g_med) / 1e3);
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "check";
  auto arg = [&](int i, int def) { return argc > i ? std::atoi(argv[i]) : def; };
  try {
    Gpu g;
    std::printf("device: %s\n", g.q.get_device().get_info<sycl::info::device::name>().c_str());
    warmup(g.q);
    if (cmd == "check") return cmd_check(g, arg(2, 1));
    if (cmd == "decomp") return cmd_decomp(g, arg(2, 1), arg(3, 5));
    if (cmd == "sweep") return cmd_sweep(g, arg(2, 1), arg(3, 3));
    if (cmd == "phases") return cmd_phases(g, arg(2, 1), arg(3, 64));
    if (cmd == "onehot") return cmd_onehot(g, arg(2, 0));
    if (cmd == "layout") return cmd_layout(g);
    if (cmd == "probe") return cmd_probe(g, arg(2, 5));
    if (cmd == "reduce") return cmd_reduce(g, arg(2, 1), arg(3, 5));
    if (cmd == "scalemode") return cmd_scalemode(g, arg(2, 1), arg(3, 5));
    std::printf("unknown command %s\n", cmd.c_str());
    return 2;
  } catch (const sycl::exception& e) {
    std::printf("SYCL exception: %s\n", e.what());
    return 3;
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    return 3;
  }
}

// SPDX-License-Identifier: Apache-2.0
// BF16-weight decode GEMV (b70/gemv_kn.h): correctness against a CPU reference on every dense
// shape of Qwen4-35B-A3B per TP = 2 rank, run-to-run bit exactness, and timing against the
// 585 GB/s weight-read floor (also for gemv_small on the shapes a --dense-fp8 pack converts).
//
//   test_gemv_kn check [M]           every shape: default config, bf16 and fp32 out, both XMX
//                                      reductions, vs a double CPU reference; bit-exact reruns
//   test_gemv_kn bench [M] [reps]    per shape: KN BF16 GEMV, row_gemv on the same bytes as
//                                      [N, K] (b70/gemv_bf16.h), and gemv_small (FP8, per-column
//                                      scales): time and % of the 585 GB/s read floor
//   test_gemv_kn sweep [M] [reps]    time every valid config per shape, print the best three
//   test_gemv_kn pack BF16PACK FP8PACK [M]
//                                      real weights: each dense projection of layers 0 and 3 (and
//                                      lm_head) from a BF16 pack through gemv_kn and, when the
//                                      --dense-fp8 pack holds it as FP8, through gemv_small with its
//                                      kn_col_scale scales; both vs a CPU reference, plus the FP8
//                                      quantisation error of the output (FP8 vs BF16 result)
//
//   CROCINFER_SHAPES="KxN,..." restricts the shapes; CROCINFER_XCFG="nc,kt,tpw" forces an XMX tile,
//   CROCINFER_SCFG="wgs,rpl" the SIMT path. Timing: every batch streams >= 128 MB of distinct weight
//   copies from a 256 MB arena (lm_head: one 508 MB copy), so weights come from DRAM, not L2 (which
//   holds 16 .. 32 MB: a batch of 4 copies of a 4 MB matrix measured 1.4-1.9 TB/s); x stays
//   L2-resident as in a real step. eager = device time of one call (event), graph = wall time per
//   call of a graph of R calls. Card 1 is shared with other jobs: take min / median.
//   Experiments: CROCINFER_FILL=bits|full (incompressible weight bit patterns; same timings), CROCINFER_R=n
//   (calls per batch), CROCINFER_ROTN=n (distinct copies), CROCINFER_CHECK_LAST=1 (check the last copy).

#include "crocinfer/gemv_bf16.h"  // row_gemv: BF16 weights in source orientation [N, K]
#include "crocinfer/gemv_kn.h"
#include "crocinfer/gemv_small.h"
#include "io/fp8.h"
#include "io/pack_reader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace gb = crocinfer::gemv_kn;
namespace gs = crocinfer::gemv_small;
namespace syclex = sycl::ext::oneapi::experimental;

namespace {

constexpr double kFloorGBs = 585.0;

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
    if (bytes > (size_t(1400) << 20)) {  // the card is shared: stay well under 4 GB
      std::printf("refusing to allocate more than 1400 MiB on the device\n");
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

void warmup(sycl::queue& q) {  // the B70 idles at 400 MHz: ~150 ms of short ALU kernels first
  float* sink = sycl::malloc_device<float>(1, q);
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.15) {
    q.parallel_for(sycl::nd_range<1>(256 * 128, 128), [=](sycl::nd_item<1> it) {
       float a = static_cast<float>(it.get_global_id(0)) * 1e-9f, b = 0.999f;
       for (int i = 0; i < (1 << 16); ++i) a = a * b + 1e-7f;
       if (a == 12345.f) *sink = a;
     }).wait();
  }
  sycl::free(sink, q);
}

// Every dense projection of Qwen4-35B-A3B on one TP = 2 rank (docs/PACK.md), with the number of
// calls per decode token (main model, MTP excluded). "fused" rows are concatenations the runtime
// may use instead of the separate tensors.
struct Shape {
  int K, N;
  int calls;
  const char* what;
};
const std::vector<Shape> kAll = {
    {2048, 4096, 40, "in_proj_qkv (30), q_proj (10)"},
    {2048, 2048, 81, "in_proj_z, out_proj (30 each), o_proj (10), ple value (1)"},
    {2048, 16, 60, "in_proj_a, in_proj_b (30 each)"},
    {2048, 32, 0, "fused in_proj_a + b"},
    {2048, 256, 140, "k/v_proj (20), router (40), shared gate/up (80)"},
    {2048, 512, 0, "fused shared gate + up, or k + v"},
    {2048, 640, 10, "QSA index_qk_proj"},
    {8192, 256, 81, "HC input_mix down"},
    {256, 8192, 81, "HC input_mix up"},
    {8192, 4, 80, "HC block_inject"},
    {2048, 1, 40, "shared_expert_gate"},
    {256, 2048, 40, "shared_expert down"},
    {2048, 8192, 1, "ple key_proj"},
    {2048, 124160, 1, "lm_head (vocab half)"},
};

std::vector<Shape> shapes_env() {
  const char* only = std::getenv("CROCINFER_SHAPES");
  if (!only) return kAll;
  std::vector<Shape> r;
  const std::string list(only);
  for (size_t pos = 0; pos < list.size();) {
    size_t end = list.find(',', pos);
    if (end == std::string::npos) end = list.size();
    Shape s{0, 0, 0, "custom"};
    if (std::sscanf(list.substr(pos, end - pos).c_str(), "%dx%d", &s.K, &s.N) == 2) {
      for (const Shape& a : kAll)
        if (a.K == s.K && a.N == s.N) s = a;
      r.push_back(s);
    }
    pos = end + 1;
  }
  return r;
}

gb::Config cfg_env(int M, const Shape& s) {
  gb::Config c = gb::choose(M, s.K, s.N);
  if (const char* x = std::getenv("CROCINFER_XCFG")) {
    c.xmx = true;
    std::sscanf(x, "%d,%d,%d", &c.nc, &c.kt, &c.tpw);
  }
  if (const char* x = std::getenv("CROCINFER_SCFG")) {
    c.xmx = false;
    std::sscanf(x, "%d,%d", &c.wgs, &c.rpl);
  }
  return c;
}

// Device buffers shared by all shapes.
struct Rig {
  Gpu& g;
  static constexpr size_t kArena = size_t(256) << 20;  // bytes of rotating weight copies
  static constexpr size_t kBig = size_t(2048) * 124160 * 2;
  uint8_t* arena = nullptr;
  uint8_t* big = nullptr;  // lm_head-sized, allocated on demand
  uint16_t* x = nullptr;
  float* sc = nullptr;  // per-column scales for gemv_small
  void* out = nullptr;
  float* scratch = nullptr;
  uint32_t* ctr = nullptr;
  static constexpr size_t kScratch = size_t(8) << 20;  // floats
  std::vector<uint16_t> x_h;
  explicit Rig(Gpu& gpu) : g(gpu) {
    x = static_cast<uint16_t*>(g.alloc(8 * 8192 * 2));
    sc = static_cast<float*>(g.alloc(124160 * 4));
    out = g.alloc(size_t(8) * 124160 * 4);
    scratch = static_cast<float*>(g.alloc(kScratch * 4));
    ctr = static_cast<uint32_t*>(g.alloc(4 << 20));
    g.q.memset(ctr, 0, 4 << 20).wait();
    Rng rng(7);
    x_h.resize(8 * 8192);
    for (auto& v : x_h) v = fbf16(rng.uni(-1.7f, 1.7f));
    g.q.memcpy(x, x_h.data(), x_h.size() * 2).wait();
    std::vector<float> s(124160);
    for (auto& v : s) v = rng.uni(0.75f, 1.25f) * 0.01f;
    g.q.memcpy(sc, s.data(), s.size() * 4).wait();
  }
  // Fill n bytes of device memory with random bf16 weights in +-0.05 (finite; as fp8 bytes the
  // pattern is arbitrary, which only matters to the timing of gemv_small: it does not).
  void fill(uint8_t* dst, size_t n, uint64_t seed) {
    Rng rng(seed);
    const char* fe = std::getenv("CROCINFER_FILL");
    const bool raw_bits = fe && std::string(fe) == "bits";
    const bool full_bits = fe && std::string(fe) == "full";
    std::vector<uint16_t> chunk(size_t(8) << 20);
    for (size_t off = 0; off < n; off += chunk.size() * 2) {
      const size_t b = std::min(n - off, chunk.size() * 2);
      if (full_bits)  // all 16 bits random (exponent 0xFF, Inf / NaN, remapped)
        for (size_t i = 0; i < b / 2; ++i) {
          uint16_t r = static_cast<uint16_t>(rng.next() >> 32);
          if ((r & 0x7F80u) == 0x7F80u) r ^= 0x4000u;
          chunk[i] = r;
        }
      else if (raw_bits)  // random sign / mantissa, exponent field 0x70 .. 0x7F
        for (size_t i = 0; i < b / 2; ++i) {
          const uint16_t r = static_cast<uint16_t>(rng.next() >> 32);
          chunk[i] = static_cast<uint16_t>((r & 0x807Fu) | (0x3800u + (r & 0x0780u)));
        }
      else
        for (size_t i = 0; i < b / 2; ++i) chunk[i] = fbf16(rng.uni(-0.05f, 0.05f));
      g.q.memcpy(dst + off, chunk.data(), b).wait();
    }
  }
  void ensure_arena() {
    if (!arena) {
      arena = static_cast<uint8_t*>(g.alloc(kArena));
      fill(arena, kArena, 11);
    }
  }
  void ensure_big() {
    if (!big) {
      big = static_cast<uint8_t*>(g.alloc(kBig));
      fill(big, kBig, 13);
    }
  }
  // weight copy i of a shape with `bytes` bytes per copy (64 B aligned, rotating so that nothing is
  // still in L2 when a copy comes round again)
  const uint8_t* wcopy(size_t bytes, int i) {
    if (bytes > kArena / 2) {
      ensure_big();
      return big;
    }
    ensure_arena();
    const size_t stride = (bytes + 4095) / 4096 * 4096;
    size_t n = kArena / stride;
    if (const char* r = std::getenv("CROCINFER_ROTN")) n = std::min<size_t>(n, std::atoi(r));  // CROCINFER_ROTN=1: one copy (L2 bound)
    return arena + (static_cast<size_t>(i) % n) * stride;
  }
  int rot(size_t bytes) const {
    if (bytes > kArena / 2) return 1;
    const size_t stride = (bytes + 4095) / 4096 * 4096;
    return static_cast<int>(std::max<size_t>(1, std::min<size_t>(kArena / stride, 4096)));
  }
};

// ---- CPU reference ---------------------------------------------------------------------------

std::vector<double> ref_gemv(const std::vector<uint16_t>& w, const std::vector<uint16_t>& x, int M, int K, int N) {
  std::vector<double> y(static_cast<size_t>(M) * N, 0.0);
  std::vector<float> wf(N);
  for (int k = 0; k < K; ++k) {
    const uint16_t* row = w.data() + static_cast<size_t>(k) * N;
    for (int n = 0; n < N; ++n) wf[n] = bf16f(row[n]);
    for (int m = 0; m < M; ++m) {
      const double xv = bf16f(x[static_cast<size_t>(m) * K + k]);
      double* yr = y.data() + static_cast<size_t>(m) * N;
      for (int n = 0; n < N; ++n) yr[n] += xv * wf[n];
    }
  }
  return y;
}

// ---- check -----------------------------------------------------------------------------------

int cmd_check(Gpu& g, int M) {
  Rig rig(g);
  bool all = true;
  std::printf("check M=%d (rel_l2 vs a double CPU reference: fp32 out < 2e-6, bf16 out < 4e-3)\n", M);
  for (const Shape& s : shapes_env()) {
    const size_t wn = static_cast<size_t>(s.K) * s.N;
    // Real-looking weights: N(0, 1/sqrt(K))-ish uniform, a few outlier columns.
    Rng rng(1000 + s.K + s.N);
    std::vector<uint16_t> w_h(wn);
    const float a = 1.7f / std::sqrt(static_cast<float>(s.K));
    for (size_t i = 0; i < wn; ++i) w_h[i] = fbf16(rng.uni(-a, a) * ((i % s.N) % 97 == 5 ? 8.f : 1.f));
    uint8_t* wd = static_cast<uint8_t*>(wn * 2 > Rig::kArena / 2 ? (rig.ensure_big(), rig.big) : (rig.ensure_arena(), rig.arena));
    if (wd == rig.arena && std::getenv("CROCINFER_CHECK_LAST"))  // the last rotating copy instead of the first
      wd = const_cast<uint8_t*>(rig.wcopy(wn * 2, rig.rot(wn * 2) - 1));
    g.q.memcpy(wd, w_h.data(), wn * 2).wait();
    std::vector<uint16_t> x_h(rig.x_h.begin(), rig.x_h.begin() + static_cast<size_t>(M) * s.K);
    g.q.memcpy(rig.x, x_h.data(), x_h.size() * 2).wait();
    const std::vector<double> ref = ref_gemv(w_h, x_h, M, s.K, s.N);

    gb::Config base = cfg_env(M, s);
    struct Case {
      const char* name;
      bool f32;
      gb::Reduce red;
    };
    std::vector<Case> cases = {{"bf16", false, gb::Reduce::LastArriver}, {"f32", true, gb::Reduce::LastArriver}};
    gb::Desc d0;
    d0.M = M;
    d0.K = s.K;
    d0.N = s.N;
    if (base.xmx && gb::k_slices(d0, base) > 1) {
      cases.push_back({"bf16 2k", false, gb::Reduce::TwoKernel});
      cases.push_back({"f32 2k", true, gb::Reduce::TwoKernel});
    }
    std::vector<uint8_t> by_out[2];
    std::string line;
    bool ok_shape = true;
    for (const Case& cs : cases) {
      gb::Desc d = d0;
      d.x = rig.x;
      d.ldx = s.K;
      d.w = reinterpret_cast<const uint16_t*>(wd);
      d.out = rig.out;
      d.out_f32 = cs.f32;
      d.ldo = s.N;
      gb::Config c = base;
      c.reduce = cs.red;
      const std::string why = gb::check(d, c);
      if (!why.empty()) {
        std::printf("  %6dx%-6d %-8s rejected: %s\n", s.K, s.N, cs.name, why.c_str());
        all = false;
        ok_shape = false;
        continue;
      }
      if (gb::scratch_floats(d, c) > Rig::kScratch) {
        std::printf("  %6dx%-6d scratch too small\n", s.K, s.N);
        return 1;
      }
      const size_t n = static_cast<size_t>(M) * s.N, eb = cs.f32 ? 4 : 2;
      std::vector<uint8_t> first, cur(n * eb);
      bool exact = true;
      for (int rep = 0; rep < 3; ++rep) {
        g.q.memset(rig.out, 0xFF, n * eb).wait();  // NaN pattern: unwritten outputs fail the check
        gb::run(g.q, d, c, rig.scratch, rig.ctr).wait();
        g.q.memcpy(cur.data(), rig.out, n * eb).wait();
        if (rep == 0) first = cur;
        else exact &= std::memcmp(first.data(), cur.data(), n * eb) == 0;
      }
      double num = 0, den = 0, maxe = 0;
      for (size_t i = 0; i < n; ++i) {
        float got;
        if (cs.f32) std::memcpy(&got, first.data() + 4 * i, 4);
        else {
          uint16_t b;
          std::memcpy(&b, first.data() + 2 * i, 2);
          got = bf16f(b);
        }
        const double e = std::isfinite(got) ? got - ref[i] : 1e30;
        num += e * e;
        den += ref[i] * ref[i];
        maxe = std::max(maxe, std::fabs(e));
      }
      const double rel = std::sqrt(num / std::max(den, 1e-30));
      const bool ok = exact && rel < (cs.f32 ? 2e-6 : 4e-3);
      // the two reductions must agree bit for bit
      std::vector<uint8_t>& prev = by_out[cs.f32 ? 1 : 0];
      bool same = true;
      if (prev.empty()) prev = first;
      else same = prev == first;
      char buf[160];
      std::snprintf(buf, sizeof(buf), " %s %.1e%s%s%s", cs.name, rel, exact ? "" : " NOT-EXACT", same ? "" : " REDUCE-DIFF",
                    ok && same ? "" : " FAIL");
      line += buf;
      ok_shape &= ok && same;
    }
    all &= ok_shape;
    std::printf("  %6dx%-6d %-18s%s  %s\n", s.K, s.N, gb::describe(base).c_str(), line.c_str(), ok_shape ? "ok" : "FAILED");
  }
  std::printf("%s\n", all ? "ALL OK" : "SOME FAILED");
  return all ? 0 : 1;
}

// ---- timing ----------------------------------------------------------------------------------

struct Timing {
  double ev_med = 0, ev_min = 0, g_med = 0, g_min = 0;  // ns per call
};
using Enq = std::function<void(int i, std::vector<sycl::event>* evs)>;  // enqueue call i

// R calls eager (device time of each from its events) and as one graph (wall / R).
Timing time_calls(Gpu& g, int reps, int R, const Enq& enq) {
  Timing T;
  std::vector<double> per;
  for (int r = 0; r < reps; ++r) {
    std::vector<double> t;
    std::vector<std::vector<sycl::event>> evs(R);
    for (int i = 0; i < R; ++i) enq(i, &evs[i]);
    g.q.wait();
    for (auto& e : evs)
      t.push_back(static_cast<double>(e.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
                                      e.front().get_profiling_info<sycl::info::event_profiling::command_start>()));
    per.push_back(median(t));
  }
  T.ev_med = median(per);
  T.ev_min = vmin(per);
  syclex::command_graph<syclex::graph_state::modifiable> graph(g.q.get_context(), g.q.get_device());
  graph.begin_recording(g.q);
  for (int i = 0; i < R; ++i) enq(i, nullptr);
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
  return T;
}

// Calls per timed batch: enough distinct weight copies to stream >= 128 MB per batch (L2 is between
// 16 and 32 MB: fewer copies would be measured from L2), 4 .. 256 calls, at most ~20 ms of GPU work
// per batch (every spin stays far below 1 s), at most the number of distinct copies.
int calls_for(size_t bytes, int rot) {
  int R = static_cast<int>(((size_t(128) << 20) + bytes - 1) / bytes);
  R = std::max(4, std::min(R, 256));
  R = std::min(R, std::max(4, static_cast<int>(20e6 / (bytes / 500.0 + 3000.0))));
  if (const char* e = std::getenv("CROCINFER_R")) R = std::atoi(e);  // experiment: calls per batch
  return rot == 1 ? std::min(R, 4) : std::min(R, rot);
}

Enq enq_bf16(Rig& rig, int M, const Shape& s, const gb::Config& c, bool f32) {
  const size_t bytes = static_cast<size_t>(s.K) * s.N * 2;
  return [&rig, M, s, c, f32, bytes](int i, std::vector<sycl::event>* evs) {
    gb::Desc d;
    d.M = M;
    d.K = s.K;
    d.N = s.N;
    d.x = rig.x;
    d.ldx = s.K;
    d.w = reinterpret_cast<const uint16_t*>(rig.wcopy(bytes, i));
    d.out = rig.out;
    d.out_f32 = f32;
    d.ldo = s.N;
    gb::run(rig.g.q, d, c, rig.scratch, rig.ctr, evs);
  };
}

gs::Desc fp8_desc(Rig& rig, int M, const Shape& s, int i) {
  gs::Desc d;
  d.M = M;
  d.K = s.K;
  d.N = s.N;
  d.x = rig.x;
  d.ldx = s.K;
  d.w = rig.wcopy(static_cast<size_t>(s.K) * s.N, i);
  d.scale = rig.sc;
  d.scale_per_col = true;
  d.out = rig.out;
  d.ldo = s.N;
  return d;
}

int cmd_bench(Gpu& g, int M, int reps) {
  Rig rig(g);
  std::printf("bench M=%d, %d reps; us per call: eager = device time (event), graph = wall per call in a graph; "
              "%% floor = (weight bytes / 585 GB/s) / graph time. row_gemv reads the BF16 weight as [N, K] "
              "(needs K %% 512 == 0); FP8 = gemv_small with per-column scales on the --dense-fp8 weight.\n\n",
              M, reps);
  std::printf("| K x N | role (calls/token/rank) | BF16 MB | KN config | KN eager | KN graph | KN %% floor "
              "| row_gemv graph | row_gemv %% floor | FP8 config | FP8 graph | FP8 %% floor |\n"
              "|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|\n");
  double tot_kn = 0, tot_best = 0, tot_f8 = 0, tot_floor = 0, tot_f8_floor = 0;
  for (const Shape& s : shapes_env()) {
    const size_t bytes = static_cast<size_t>(s.K) * s.N * 2;
    const gb::Config c = cfg_env(M, s);
    const bool lm = s.N > 65536;
    const int R = calls_for(bytes, rig.rot(bytes));
    const Timing t = time_calls(g, reps, R, enq_bf16(rig, M, s, c, false));
    const double floor_ns = bytes / kFloorGBs;
    std::printf("| %dx%d | %s (%d) | %.3f | %s | %.2f | %.2f | %.1f |", s.K, s.N, s.what, s.calls, bytes / 1e6,
                gb::describe(c).c_str(), t.ev_med / 1e3, t.g_med / 1e3, 100.0 * floor_ns / t.g_med);
    tot_kn += s.calls * t.g_med;
    tot_floor += s.calls * floor_ns;
    // row_gemv on the same bytes read as [N, K]
    crocinfer::RowGemvDesc rd;
    rd.M = M;
    rd.K = s.K;
    rd.N = s.N;
    rd.x = rig.x;
    rd.ldx = s.K;
    rd.w = reinterpret_cast<const uint16_t*>(rig.wcopy(bytes, 0));
    rd.n_split = s.N;
    rd.out = static_cast<uint16_t*>(rig.out);
    rd.ldo = s.N;
    double best = t.g_med;
    if (*crocinfer::row_gemv_check(rd) == '\0' && crocinfer::row_gemv_part_floats(rd) <= Rig::kScratch &&
        crocinfer::row_gemv_counter_words(rd) * 4 <= (4u << 20)) {
      const Timing r = time_calls(g, reps, R, [&rig, rd, bytes](int i, std::vector<sycl::event>* evs) {
        crocinfer::RowGemvDesc d = rd;
        d.w = reinterpret_cast<const uint16_t*>(rig.wcopy(bytes, i));
        sycl::event e = crocinfer::row_gemv(rig.g.q, d, rig.scratch, rig.ctr);
        if (evs) evs->push_back(e);
      });
      std::printf(" %.2f | %.1f |", r.g_med / 1e3, 100.0 * floor_ns / r.g_med);
      best = std::min(best, r.g_med);
    } else {
      std::printf(" n/a | |");
    }
    tot_best += s.calls * best;
    // gemv_small on the FP8-converted weight (shapes it supports)
    gs::Config fc = gs::choose(M, s.K, s.N);
    gs::Desc fd = fp8_desc(rig, M, s, 0);
    fd.out_f32 = lm;
    const std::string why = gs::check(fd, fc);
    const size_t fbytes = static_cast<size_t>(s.K) * s.N + static_cast<size_t>(s.N) * 4;
    if (!why.empty() || gs::scratch_floats(fd, fc) > Rig::kScratch) {
      std::printf(" (stays BF16) | | |\n");
      tot_f8 += s.calls * best;
      tot_f8_floor += s.calls * floor_ns;
      continue;
    }
    const int R8 = calls_for(static_cast<size_t>(s.K) * s.N, rig.rot(static_cast<size_t>(s.K) * s.N));
    const Timing f = time_calls(g, reps, R8, [&rig, M, s, fc, lm](int i, std::vector<sycl::event>* evs) {
      gs::Desc d = fp8_desc(rig, M, s, i);
      d.out_f32 = lm;
      gs::run(rig.g.q, d, fc, rig.scratch, rig.ctr, evs);
    });
    std::printf(" %s | %.2f | %.1f |\n", gs::describe(fc).c_str(), f.g_med / 1e3, 100.0 * (fbytes / kFloorGBs) / f.g_med);
    tot_f8 += s.calls * f.g_med;
    tot_f8_floor += s.calls * fbytes / kFloorGBs;
  }
  std::printf("\nper decode token per rank, sum of calls x graph time over the listed shapes (fused rows have 0 calls): "
              "KN BF16 %.3f ms, best BF16 layout %.3f ms (read floor %.3f); dense FP8 %.3f ms (floor %.3f)\n",
              tot_kn / 1e6, tot_best / 1e6, tot_floor / 1e6, tot_f8 / 1e6, tot_f8_floor / 1e6);
  return 0;
}

int cmd_sweep(Gpu& g, int M, int reps) {
  Rig rig(g);
  std::printf("sweep M=%d, %d reps (graph median us per call)\n", M, reps);
  for (const Shape& s : shapes_env()) {
    const size_t bytes = static_cast<size_t>(s.K) * s.N * 2;
    const int R = calls_for(bytes, rig.rot(bytes));
    gb::Desc d;
    d.M = M;
    d.K = s.K;
    d.N = s.N;
    d.x = rig.x;
    d.ldx = s.K;
    d.w = reinterpret_cast<const uint16_t*>(rig.wcopy(bytes, 0));
    d.out = rig.out;
    d.ldo = s.N;
    std::vector<gb::Config> cfgs;
    for (int nc : {16, 32, 64})
      for (int kt : {32, 64, 128, 256})
        for (int tpw : {1, 2, 4, 8, 16})
          for (gb::Reduce r : {gb::Reduce::LastArriver, gb::Reduce::TwoKernel}) {
            gb::Config c;
            c.nc = nc;
            c.kt = kt;
            c.tpw = tpw;
            c.reduce = r;
            if (r == gb::Reduce::TwoKernel && gb::k_slices(d, c) <= 1) continue;
            if (gb::num_wgs(d, c) < 8 && s.N * s.K > (1 << 20)) continue;
            if (gb::check(d, c).empty() && gb::scratch_floats(d, c) <= Rig::kScratch) cfgs.push_back(c);
          }
    for (int wgs : {64, 128, 256, 512})
      for (int rpl : {1, 2, 4, 8}) {
        gb::Config c;
        c.xmx = false;
        c.wgs = wgs;
        c.rpl = rpl;
        if (gb::check(d, c).empty() && gb::scratch_floats(d, c) <= Rig::kScratch) cfgs.push_back(c);
      }
    struct Res {
      gb::Config c;
      Timing t;
    };
    std::vector<Res> res;
    for (const gb::Config& c : cfgs) res.push_back({c, time_calls(g, reps, R, enq_bf16(rig, M, s, c, false))});
    std::sort(res.begin(), res.end(), [](const Res& a, const Res& b) { return a.t.g_med < b.t.g_med; });
    const gb::Config def = cfg_env(M, s);
    double tdef = 0;
    for (const Res& r : res)
      if (gb::describe(r.c) == gb::describe(def)) tdef = r.t.g_med;
    std::printf("  %6dx%-6d %zu configs; default %s %.2f us;", s.K, s.N, cfgs.size(), gb::describe(def).c_str(), tdef / 1e3);
    for (size_t i = 0; i < std::min<size_t>(3, res.size()); ++i)
      std::printf(" %s %.2f (ev %.2f, %.0f%%)", gb::describe(res[i].c).c_str(), res[i].t.g_med / 1e3, res[i].t.ev_med / 1e3,
                  100.0 * bytes / kFloorGBs / res[i].t.g_med);
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}

// ---- real pack weights ---------------------------------------------------------------------

int cmd_pack(Gpu& g, const std::string& bf_path, const std::string& f8_path, int M) {
  using crocinfer::io::DType;
  using crocinfer::pack::Layout;
  crocinfer::io::PackFile bf(bf_path), f8(f8_path);
  Rig rig(g);
  std::printf("pack check M=%d: %s vs %s (fp32 out; rel_l2 vs a double CPU reference)\n", M, bf_path.c_str(),
              f8_path.c_str());
  const std::vector<std::string> names = {
      "layers.0.linear_attn.in_proj_qkv.weight", "layers.0.linear_attn.in_proj_z.weight",
      "layers.0.linear_attn.in_proj_a.weight", "layers.0.linear_attn.out_proj.weight",
      "layers.3.self_attn.q_proj.weight", "layers.3.self_attn.k_proj.weight", "layers.3.self_attn.o_proj.weight",
      "layers.3.self_attn.indexer.index_qk_proj.weight", "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
      "layers.0.attn_hyper_connection.input_mix_weight_up.weight", "layers.0.attn_hyper_connection.block_inject_weight.weight",
      "layers.0.mlp.gate.weight", "layers.0.mlp.shared_expert_gate.weight", "layers.0.mlp.shared_expert.up_proj.weight",
      "layers.0.mlp.shared_expert.down_proj.weight", "layers.1.ple.key_proj.weight", "lm_head.weight"};
  uint8_t* wd = static_cast<uint8_t*>(g.alloc(Rig::kBig));
  float* sd = static_cast<float*>(g.alloc(124160 * 4));
  Rng rng(99);
  bool all = true;
  for (const std::string& n : names) {
    const auto& tb = bf.get(n, Layout::KN, DType::BF16);
    const int K = static_cast<int>(tb.dim(0)), N = static_cast<int>(tb.dim(1));
    std::vector<uint16_t> x_h(static_cast<size_t>(M) * K);
    for (auto& v : x_h) v = fbf16(rng.uni(-2.f, 2.f));
    g.q.memcpy(rig.x, x_h.data(), x_h.size() * 2).wait();
    std::vector<uint16_t> w_h(reinterpret_cast<const uint16_t*>(tb.data),
                              reinterpret_cast<const uint16_t*>(tb.data) + tb.nbytes / 2);
    const std::vector<double> ref = ref_gemv(w_h, x_h, M, K, N);
    g.q.memcpy(wd, tb.data, tb.nbytes).wait();
    gb::Desc d;
    d.M = M;
    d.K = K;
    d.N = N;
    d.x = rig.x;
    d.ldx = K;
    d.w = reinterpret_cast<const uint16_t*>(wd);
    d.out = rig.out;
    d.out_f32 = true;
    d.ldo = N;
    const gb::Config c = gb::choose(M, K, N);
    gb::run(g.q, d, c, rig.scratch, rig.ctr).wait();
    std::vector<float> y_bf(static_cast<size_t>(M) * N);
    g.q.memcpy(y_bf.data(), rig.out, y_bf.size() * 4).wait();
    auto rel = [](const std::vector<float>& a, const std::vector<double>& r) {
      double num = 0, den = 0;
      for (size_t i = 0; i < r.size(); ++i) {
        const double e = std::isfinite(a[i]) ? a[i] - r[i] : 1e30;
        num += e * e;
        den += r[i] * r[i];
      }
      return std::sqrt(num / std::max(den, 1e-30));
    };
    const double e_bf = rel(y_bf, ref);
    bool ok = e_bf < 2e-6;
    std::printf("  %-62s %6dx%-6d gemv_kn %-14s %.1e", n.c_str(), K, N, gb::describe(c).c_str(), e_bf);
    const auto* tq = f8.find(n);
    if (tq && tq->dtype == DType::F8_E4M3) {
      const auto& tsc = f8.get(n + "_scale", Layout::KNColScale, DType::F32);
      const bool shape_ok = tq->layout == Layout::KN && tq->dim(0) == K && tq->dim(1) == N && tsc.dim(0) == N;
      g.q.memcpy(wd, tq->data, tq->nbytes).wait();
      g.q.memcpy(sd, tsc.data, tsc.nbytes).wait();
      gs::Desc fd;
      fd.M = M;
      fd.K = K;
      fd.N = N;
      fd.x = rig.x;
      fd.ldx = K;
      fd.w = wd;
      fd.scale = sd;
      fd.scale_per_col = true;
      fd.out = rig.out;
      fd.out_f32 = true;
      fd.ldo = N;
      const gs::Config fc = gs::choose(M, K, N);
      gs::run(g.q, fd, fc, rig.scratch, rig.ctr).wait();
      std::vector<float> y8(static_cast<size_t>(M) * N);
      g.q.memcpy(y8.data(), rig.out, y8.size() * 4).wait();
      // reference on the dequantised FP8 weight
      const float* sc = reinterpret_cast<const float*>(tsc.data);
      std::vector<double> r8(static_cast<size_t>(M) * N, 0.0);
      float lut[256];
      for (int b = 0; b < 256; ++b) lut[b] = crocinfer::fp8::e4m3_to_float(static_cast<uint8_t>(b));
      for (int k = 0; k < K; ++k) {
        const uint8_t* row = tq->data + static_cast<size_t>(k) * N;
        for (int m = 0; m < M; ++m) {
          const double xv = bf16f(x_h[static_cast<size_t>(m) * K + k]);
          double* yr = r8.data() + static_cast<size_t>(m) * N;
          for (int nn = 0; nn < N; ++nn) yr[nn] += xv * (static_cast<double>(lut[row[nn]]) * sc[nn]);
        }
      }
      const double e8 = rel(y8, r8), eq = rel(y8, ref);
      ok = ok && shape_ok && e8 < 2e-6 && eq < 0.1;
      std::printf(" | FP8 gemv_small %-14s %.1e | FP8 vs BF16 output %.2e", gs::describe(fc).c_str(), e8, eq);
    } else {
      std::printf(" | stays BF16 in the FP8 pack%s", tq && tq->dtype == DType::BF16 ? "" : " (MISSING)");
      ok = ok && tq && tq->dtype == DType::BF16 && f8.find(n + "_scale") == nullptr;
    }
    std::printf("  %s\n", ok ? "ok" : "FAIL");
    all &= ok;
  }
  std::printf("%s\n", all ? "ALL OK" : "SOME FAILED");
  return all ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "check";
  const int M = argc > 2 && cmd != "pack" ? std::atoi(argv[2]) : 1;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 7;
  Gpu g;
  std::printf("device: %s\n", g.q.get_device().get_info<sycl::info::device::name>().c_str());
  warmup(g.q);
  if (cmd == "check") return cmd_check(g, M);
  if (cmd == "bench") return cmd_bench(g, M, reps);
  if (cmd == "sweep") return cmd_sweep(g, M, reps);
  if (cmd == "pack" && argc > 3) return cmd_pack(g, argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 2);
  std::printf("unknown command %s\n", cmd.c_str());
  return 2;
}

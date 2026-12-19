// SPDX-License-Identifier: Apache-2.0
// Persistent megakernel runtime: correctness against a CPU reference and benchmarks.
//
//   test_persistent plan [M] [layers] [nwg] [fused] [defer] [show] [wgs]
//                                            host only: finalize the chain and print its first tasks
//   test_persistent info                     device facts, co-resident work-groups per M
//   test_persistent spin                     cost of one dependency-spin iteration (cap calibration)
//   test_persistent resident [extra]         all-WG barrier at the queried maximum (and max+extra:
//                                            expected to time out, bounded)
//   test_persistent micro                    scheduling microbenchmarks with empty tasks
//   test_persistent tune [M] [reps] [nwg] [defer] [wgs]
//                                            per-op and persistent time of every GEMV tile of every
//                                            chain shape (defer=1: split-K without the fixup)
//   test_persistent chain [M] [layers] [reps] [nwg] [fused] [defer] [wgs]
//                                            synthetic Qwen4-35B-A3B dense-op chain (TP=2 shapes):
//                                            check vs CPU, then time persistent static / dynamic,
//                                            one kernel per op (eager) and the same in a SYCL graph
//   test_persistent stats [M] [layers] [reps] [nwg] [fused] [defer] [wgs]
//                                            instrumented persistent run (waits per WG)
//   test_persistent smallchain [M] [layers] [reps] [fused]
//                                            the chain one kernel per op, eager and SYCL graph, with
//                                            the runtime's GEMV tiles (deferred split-K and plain)
//                                            and with crocinfer::gemv_small for every GEMV
//   fused=2: dataflow (Program::set_dataflow): tile-level waits derived from the data, deferred input
//            norms, CROCINFER_ADD_TILE-column residual adds (default 256), activations in ring buffers
//   fused=1: RMSNorm folded into the following GEMVs and residual adds into the GEMV epilogue
//            (12 instead of 18 tasks per layer)
//   defer=1: deferred split-K reduction on every bf16 GEMV without fused residual; checked bit for
//            bit (h, r) against the same tiles without defer
//   wgs: work-group size 128 (default), 512 or 1024 (M <= 2); with 512/1024 pass nwg 32 (or 64) for
//        one (two) work-groups per Xe-core, 0 = the co-resident maximum
//   CROCINFER_TILES="KxN=BNxBK,..." overrides the tile choice per GEMV shape (chain, stats)
//   CROCINFER_TUNE_SHAPES="KxN,..." limits tune to these shapes
//   CROCINFER_XMX=1 runs GEMVs as XMX (bf16 DPAS) tiles for M >= 4 (chain, stats, tune, plan)
//   CROCINFER_L2_AHEAD=n prefetches the next n static-schedule items of every WG to L2 (chain, stats, tune)
//
// All device spins are bounded (spin cap); a timeout is reported and GPU work stops.

#include "crocinfer/gemv_small.h"
#include "crocinfer/persistent.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace bp = crocinfer::persistent;
namespace syclex = sycl::ext::oneapi::experimental;

namespace {

// ---- host numerics ---------------------------------------------------------------------------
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

// Read the control block; print and return false on a recorded error.
bool check_ctl(sycl::queue& q, void* state, const char* what) {
  bp::Control c;
  q.memcpy(&c, state, sizeof c).wait();
  if (c.error) {
    std::printf("!! %s: device error %u (task %u, wg %u, counter %u) -- stopping GPU work\n", what, c.error,
                c.err_task, c.err_wg, c.err_value);
    if (c.pad[0]) std::printf("   trace (CROCINFER_TRACE build): WGs arrived %u, exited %u\n", c.pad[0], c.pad[1]);
    return false;
  }
  return true;
}

// The B70 idles at 450 MHz and ramps up over milliseconds; timing without this measures the ramp.
// Short ALU-only kernels (a few ms each at full clock) until ~150 ms have passed.
void warmup(sycl::queue& q) {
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

constexpr uint32_t kSpinCap = 1u << 16;

int env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}
// CROCINFER_L2_AHEAD=n: static-schedule items per WG prefetched to L2 (LaunchOptions::l2_ahead).
uint32_t l2_ahead_env() { return static_cast<uint32_t>(env_int("CROCINFER_L2_AHEAD", 0)); }
// CROCINFER_XMX=1: XMX (bf16 DPAS) GEMV tiles for M >= 4 (Program::set_xmx).
bool xmx_env() { return env_int("CROCINFER_XMX", 0) != 0; }  // see `spin`: ~0.3 us per iteration -> ~20 ms, well below 200 ms

// ---- info / spin / resident ------------------------------------------------------------------

int cmd_info(Gpu& g) {
  auto d = g.q.get_device();
  std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
  std::printf("compute units: %u, max WG: %zu, SLM: %zu KiB, device clock aspect: %d\n",
              d.get_info<sycl::info::device::max_compute_units>(), d.get_info<sycl::info::device::max_work_group_size>(),
              d.get_info<sycl::info::device::local_mem_size>() / 1024, bp::device_has_clock(d) ? 1 : 0);
  for (int M : {1, 2, 3, 4, 8})
    for (int w : {128, 512, 1024}) {
      if (w == 1024 && M > 2) continue;
      std::printf("M=%d: max co-resident WGs (%4d lanes): static %d, dynamic %d\n", M, w,
                  bp::max_resident_wgs(g.q, M, false, w), bp::max_resident_wgs(g.q, M, true, w));
    }
  return 0;
}

int cmd_spin(Gpu& g) {
  auto* ctl = static_cast<bp::Control*>(g.alloc(sizeof(bp::Control) + 4096));
  uint32_t* ctr = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(ctl) + sizeof(bp::Control));
  for (uint32_t iters : {1u << 10, 1u << 12, 1u << 14, 1u << 16}) {
    std::vector<double> t;
    for (int r = 0; r < 3; ++r) {
      g.q.memset(ctl, 0, sizeof(bp::Control) + 4096).wait();
      t.push_back(ns_of(bp::spin_probe(g.q, ctl, ctr, iters)));
      bp::Control c;
      g.q.memcpy(&c, ctl, sizeof c).wait();
      if (c.error != 1) std::printf("unexpected: probe did not time out (error=%u)\n", c.error);
    }
    std::printf("spin %6u iterations: %9.1f us  -> %.1f ns/iteration\n", iters, vmin(t) / 1e3, vmin(t) / iters);
  }
  return 0;
}

struct Bufs {
  bp::DeviceBuffers b;
  size_t plan_cap = 0, state_cap = 0;
};

Bufs alloc_bufs(Gpu& g, size_t plan, size_t state, size_t scratch) {
  Bufs x;
  x.plan_cap = plan;
  x.state_cap = state;
  x.b.plan = g.alloc(plan);
  x.b.state = g.alloc(state);
  x.b.scratch = scratch ? static_cast<float*>(g.alloc(scratch)) : nullptr;
  return x;
}

// Launch `reps` epochs of a finalized program, return kernel times (ns); empty on device error.
std::vector<double> time_persistent(Gpu& g, bp::Program& p, Bufs& bb, int reps, bool dynamic, bool ordinary = false,
                                    uint32_t cap = kSpinCap) {
  if (p.plan_bytes() > bb.plan_cap || p.state_bytes() > bb.state_cap) {
    std::printf("plan/state buffers too small\n");
    std::exit(3);
  }
  p.upload(g.q, bb.b.plan, bb.b.scratch);
  g.q.memset(bb.b.state, 0, p.state_bytes()).wait();
  std::vector<double> t;
  bp::LaunchOptions o;
  o.dynamic = dynamic;
  o.spin_cap = cap;
  o.cooperative = !ordinary;
  for (int r = 0; r < reps; ++r) {
    auto e = bp::run_persistent(g.q, p, bb.b, static_cast<uint32_t>(r + 1), o);
    e.wait();
    t.push_back(ns_of(e));
    if (!check_ctl(g.q, bb.b.state, dynamic ? "dynamic" : "static")) return {};
  }
  return t;
}

int cmd_resident(Gpu& g, int extra) {
  const int maxs = bp::max_resident_wgs(g.q, 1, false);
  Bufs bb = alloc_bufs(g, 1 << 20, 1 << 20, 0);
  auto try_n = [&](int n, bool dyn, uint32_t cap) {
    bp::Program p(1);
    int a = p.nop(n);
    p.nop(n, {a});
    p.finalize(n);
    auto t = time_persistent(g, p, bb, 3, dyn, false, cap);
    std::printf("all-WG barrier, %d WGs, %s: %s", n, dyn ? "dynamic" : "static", t.empty() ? "TIMED OUT\n" : "ok");
    if (!t.empty()) std::printf(" (%.1f us)\n", vmin(t) / 1e3);
    return !t.empty();
  };
  bool ok = try_n(maxs, false, kSpinCap) && try_n(maxs, true, kSpinCap);
  if (ok && extra > 0) {
    std::printf("now max + %d (expected to time out after ~4 ms; proves the query is tight)\n", extra);
    try_n(maxs + extra, false, 1u << 14);
  }
  return ok ? 0 : 2;
}

// ---- microbenchmarks -------------------------------------------------------------------------

int cmd_micro(Gpu& g) {
  const int nmax = bp::max_resident_wgs(g.q, 1, false);
  const int reps = 7;
  Bufs bb = alloc_bufs(g, 8 << 20, 16 << 20, 0);
  std::printf("max co-resident WGs (M=1 kernel): %d; times are min / median of %d launches\n", nmax, reps);
  auto report = [&](const char* name, bp::Program& p, bool dyn, double per, const char* unit) {
    auto t = time_persistent(g, p, bb, reps, dyn);
    if (t.empty()) return false;
    std::printf("%-46s %-7s kernel %8.1f / %8.1f us   %7.0f / %7.0f ns per %s\n", name, dyn ? "dynamic" : "static",
                vmin(t) / 1e3, median(t) / 1e3, vmin(t) / per, median(t) / per, unit);
    return true;
  };
  for (bool dyn : {false, true}) {
    {
      bp::Program p(1);
      p.nop(nmax);
      p.finalize(nmax);
      if (!report("empty launch (1 nop item per WG)", p, dyn, 1, "launch")) return 2;
    }
    {
      bp::Program p(1);
      p.nop(nmax * 64);
      p.finalize(nmax);
      if (!report("independent nop items (64 per WG)", p, dyn, 64, "item/WG")) return 2;
    }
    const int L = 2000;
    for (int nw : {2, nmax}) {
      bp::Program p(1);
      int prev = p.nop(1);
      for (int i = 1; i < L; ++i) prev = p.nop(1, {prev});
      p.finalize(nw);
      char name[96];
      std::snprintf(name, sizeof name, "chain of %d 1-tile tasks, %d WGs", L, nw);
      if (!report(name, p, dyn, L, "edge")) return 2;
    }
    {
      const int LB = 300;
      bp::Program p(1);
      int prev = p.nop(nmax);
      for (int i = 1; i < LB; ++i) prev = p.nop(nmax, {prev});
      p.finalize(nmax);
      char name[96];
      std::snprintf(name, sizeof name, "chain of %d all-WG tasks (grid barrier)", LB);
      if (!report(name, p, dyn, LB, "barrier")) return 2;
    }
  }
  // Same chain through an ordinary (non-cooperative) launch, to see what the cooperative path costs.
  {
    bp::Program p(1);
    int prev = p.nop(nmax);
    for (int i = 1; i < 300; ++i) prev = p.nop(nmax, {prev});
    p.finalize(nmax);
    auto t = time_persistent(g, p, bb, reps, false, true);
    if (t.empty()) return 2;
    std::printf("%-46s %-7s kernel %8.1f / %8.1f us\n", "grid-barrier chain, ordinary launch", "static", vmin(t) / 1e3,
                median(t) / 1e3);
  }
  return 0;
}

// ---- synthetic Qwen4-35B-A3B dense chain -----------------------------------------------------

// Per-card dense shapes at TP=2 (hidden 2048). GDN (linear attention) layers: in_proj_qkvz
// 2048->6144, in_proj_ba 2048->32 (padded to 128), out_proj 2048->2048. Full-attention layers
// (every 4th): qkv 2048->4608 (q with sigmoid gate 4096 + k 256 + v 256), indexer qk 2048->640,
// o_proj 2048->2048. Every layer: two hyper-connections (hc_count 4: down 8192->256, up 256->8192),
// router 2048->256 (fp32 out), shared expert gate_up 2048->1024 and down 512->2048.
// All weights here are fp8 + 128x128 scales (in the checkpoint the hyper-connection, router,
// shared-expert and in_proj_ba weights are bf16; this chain models their shapes, not dtype).
struct GemvP {
  size_t w, s;
  int K, N;
};
struct SetP {
  bool full_attn;
  size_t g_hs1, g_h1, g_hs2, g_h2;
  GemvP hc1d, hc1u, hc2d, hc2u, proj_in, proj_side, proj_out, router, shgu, shdown;
};
constexpr int kRing = 8;  // dataflow layout: every activation rotates through kRing buffers
struct ActLayout {
  size_t h, hs, hsn, d, x, q, ba, o, s, r, total;
  size_t hr[kRing], hsr[kRing], dr[kRing], qr[kRing], bar[kRing], orr[kRing], sr[kRing];
};

constexpr int kSets = 8;  // distinct weight sets, reused cyclically: 8 x ~28 MB >> 24 MB L2

struct Chain {
  int M, layers;
  int fused = 0;  // 1: RMSNorm folded into the next GEMVs, residual adds into the GEMV epilogue; 2: dataflow
  int add_tile = 256;  // dataflow layout: residual add columns per tile
  bool defer = false;  // deferred split-K reduction on every bf16 GEMV without fused residual
  // GEMV tiles: explicit list in GEMV creation order (to rebuild a program with the tiles another
  // finalize() chose), else per-shape overrides from CROCINFER_TILES="KxN=BNxBK,...", else automatic.
  const std::vector<std::pair<int, int>>* tile_list = nullptr;
  std::map<std::pair<int, int>, std::pair<int, int>> tile_env;
  ActLayout A;
  std::vector<SetP> sets;
  size_t par_bytes = 0;
  std::vector<uint8_t> act_h, par_h;  // host mirrors (same layout as the device arenas)
  char *act_d = nullptr, *par_d = nullptr;

  void layout() {
    size_t off = 0;
    auto take = [&](size_t bytes) {
      size_t o = off;
      off += (bytes + 255) / 256 * 256;
      return o;
    };
    A.h = take(M * 2048 * 2);
    A.hs = take(M * 8192 * 2);
    A.hsn = take(M * 8192 * 2);
    A.d = take(M * 256 * 2);
    A.x = take(M * 2048 * 2);
    A.q = take(M * 6144 * 2);
    A.ba = take(M * 640 * 2);
    A.o = take(M * 2048 * 2);
    A.s = take(M * 1024 * 2);
    A.r = take(M * 256 * 4);
    for (int i = 0; i < kRing; ++i) {
      A.hr[i] = take(M * 2048 * 2);
      A.hsr[i] = take(M * 8192 * 2);
      A.dr[i] = take(M * 256 * 2);
      A.qr[i] = take(M * 6144 * 2);
      A.bar[i] = take(M * 640 * 2);
      A.orr[i] = take(M * 2048 * 2);
      A.sr[i] = take(M * 1024 * 2);
    }
    A.total = off;
    size_t p = 0;
    auto ptake = [&](size_t bytes) {
      size_t o = p;
      p += (bytes + 255) / 256 * 256;
      return o;
    };
    auto gp = [&](int K, int N) {
      GemvP g{};
      g.K = K;
      g.N = N;
      g.w = ptake(static_cast<size_t>(K) * N);
      g.s = ptake(static_cast<size_t>(K / 128) * (N / 128) * 4);
      return g;
    };
    for (int s = 0; s < kSets; ++s) {
      SetP st{};
      st.full_attn = (s % 4) == 3;
      st.g_hs1 = ptake(8192 * 2);
      st.g_h1 = ptake(2048 * 2);
      st.g_hs2 = ptake(8192 * 2);
      st.g_h2 = ptake(2048 * 2);
      st.hc1d = gp(8192, 256);
      st.hc1u = gp(256, 8192);
      st.proj_in = st.full_attn ? gp(2048, 4608) : gp(2048, 6144);
      st.proj_side = st.full_attn ? gp(2048, 640) : gp(2048, 128);
      st.proj_out = gp(2048, 2048);
      st.hc2d = gp(8192, 256);
      st.hc2u = gp(256, 8192);
      st.router = gp(2048, 256);
      st.shgu = gp(2048, 1024);
      st.shdown = gp(512, 2048);
      sets.push_back(st);
    }
    par_bytes = p;
  }

  void fill_host(uint64_t seed) {
    Rng rng(seed);
    par_h.assign(par_bytes, 0);
    act_h.assign(A.total, 0);
    double w2 = 0;
    int nw = 0;
    for (int b = 0; b < 256; ++b)
      if ((b & 0x7F) != 0x7F) {
        w2 += static_cast<double>(e4m3(b)) * e4m3(b);
        ++nw;
      }
    const double wrms = std::sqrt(w2 / nw);
    auto fill_gemv = [&](const GemvP& gpp) {
      uint8_t* w = par_h.data() + gpp.w;
      const size_t n = static_cast<size_t>(gpp.K) * gpp.N;
      for (size_t i = 0; i < n; i += 8) {
        uint64_t v = rng.next();
        for (int j = 0; j < 8 && i + j < n; ++j) {
          uint8_t b = static_cast<uint8_t>(v >> (8 * j));
          if ((b & 0x7F) == 0x7F) b ^= 1;  // no NaN encodings
          w[i + j] = b;
        }
      }
      float* s = reinterpret_cast<float*>(par_h.data() + gpp.s);
      const float base = static_cast<float>(1.0 / (wrms * std::sqrt(static_cast<double>(gpp.K))));
      for (int i = 0; i < (gpp.K / 128) * (gpp.N / 128); ++i) s[i] = base * rng.uni(0.75f, 1.25f);
    };
    auto fill_gamma = [&](size_t off, int n) {
      uint16_t* gm = reinterpret_cast<uint16_t*>(par_h.data() + off);
      for (int i = 0; i < n; ++i) gm[i] = fbf16(rng.uni(0.8f, 1.2f));
    };
    for (const SetP& st : sets) {
      fill_gamma(st.g_hs1, 8192);
      fill_gamma(st.g_h1, 2048);
      fill_gamma(st.g_hs2, 8192);
      fill_gamma(st.g_h2, 2048);
      for (const GemvP* gpp : {&st.hc1d, &st.hc1u, &st.proj_in, &st.proj_side, &st.proj_out, &st.hc2d, &st.hc2u,
                               &st.router, &st.shgu, &st.shdown})
        fill_gemv(*gpp);
    }
    uint16_t* h = reinterpret_cast<uint16_t*>(act_h.data() + A.h);
    for (int i = 0; i < M * 2048; ++i) h[i] = fbf16(rng.uni(-1.7f, 1.7f));
    uint16_t* hs = reinterpret_cast<uint16_t*>(act_h.data() + A.hs);
    for (int i = 0; i < M * 8192; ++i) hs[i] = fbf16(rng.uni(-1.7f, 1.7f));
  }

  // Emit the task DAG (18 tasks per layer: 10 GEMV, 4 RMSNorm, 4 residual adds).
  void build(bp::Program& p) const {
    size_t tile_pos = 0;
    auto tiles = [&](bp::GemvDesc& d) {
      if (tile_list) {
        d.bn = (*tile_list)[tile_pos].first;
        d.bk = (*tile_list)[tile_pos].second;
        ++tile_pos;
      } else if (auto it = tile_env.find({d.K, d.N}); it != tile_env.end()) {
        d.bn = it->second.first;
        d.bk = it->second.second;
      }
      d.defer = defer && d.out_type == bp::DType::BF16 && d.residual == nullptr;
    };
    auto ap = [&](size_t off) { return reinterpret_cast<uint16_t*>(act_d + off); };
    auto pp = [&](size_t off) { return reinterpret_cast<const uint16_t*>(par_d + off); };
    auto gv = [&](const GemvP& g, size_t xoff, int ldx, size_t ooff, int ldo, std::initializer_list<int> deps,
                  bp::DType ot = bp::DType::BF16) {
      bp::GemvDesc d;
      d.x = act_d + xoff;
      d.ldx = ldx;
      d.w = reinterpret_cast<const uint8_t*>(par_d + g.w);
      d.scale = reinterpret_cast<const float*>(par_d + g.s);
      d.out = act_d + ooff;
      d.out_type = ot;
      d.ldo = ldo;
      d.K = g.K;
      d.N = g.N;
      tiles(d);
      return p.gemv(d, deps);
    };
    auto norm = [&](size_t xoff, int D, int groups, size_t goff, size_t ooff, std::initializer_list<int> deps) {
      bp::RmsNormDesc d;
      d.x = ap(xoff);
      d.gamma = pp(goff);
      d.out = ap(ooff);
      d.D = D;
      d.groups = groups;
      return p.rmsnorm(d, deps);
    };
    auto add = [&](size_t aoff, size_t boff, int ldb, std::initializer_list<int> deps) {
      bp::AddDesc d;
      d.a = ap(aoff);
      d.b = ap(boff);
      d.ldb = ldb;
      d.out = ap(aoff);
      d.D = 2048;
      return p.add(d, deps);
    };
    int last = -1;
    if (fused == 2) {
      // Dataflow layout (Program::set_dataflow): 14 tasks per layer, no declared edges, no norm
      // tasks (every norm is a deferred input norm of the GEMVs that read it), 4 residual adds of
      // add_tile columns per tile, and every activation in a ring of kRing buffers so that no
      // write has to wait for recent readers.
      auto gvd = [&](const GemvP& g, size_t xoff, int ldx, size_t ooff, int ldo, size_t gamma, int nd,
                     bp::DType ot = bp::DType::BF16) {
        bp::GemvDesc d;
        d.x = act_d + xoff;
        d.ldx = ldx;
        d.w = reinterpret_cast<const uint8_t*>(par_d + g.w);
        d.scale = reinterpret_cast<const float*>(par_d + g.s);
        d.out = act_d + ooff;
        d.out_type = ot;
        d.ldo = ldo;
        d.K = g.K;
        d.N = g.N;
        if (nd) {
          d.norm_gamma = pp(gamma);
          d.norm_d = nd;
          d.norm_defer = true;
        }
        tiles(d);
        return p.gemv(d);
      };
      auto addd = [&](size_t aoff, size_t boff, int ldb, size_t ooff) {
        bp::AddDesc d;
        d.a = ap(aoff);
        d.b = ap(boff);
        d.ldb = ldb;
        d.out = ap(ooff);
        d.D = 2048;
        d.tile = add_tile;
        return p.add(d);
      };
      int ring = 0;
      size_t h = A.h, hs = A.hs;
      for (int l = 0; l < layers; ++l) {
        const SetP& st = sets[l % kSets];
        const int pin = st.proj_in.N;
        const int r0 = ring, r1 = (ring + 1) % kRing, r2 = (ring + 2) % kRing, r3 = (ring + 3) % kRing;
        ring = (ring + 4) % kRing;
        gvd(st.hc1d, hs, 8192, A.dr[r0], 256, st.g_hs1, 2048);
        gvd(st.hc1u, A.dr[r0], 256, A.hsr[r0], 8192, 0, 0);
        addd(h, A.hsr[r0], 8192, A.hr[r0]);
        gvd(st.proj_in, A.hr[r0], 2048, A.qr[r0], pin, st.g_h1, 2048);
        gvd(st.proj_side, A.hr[r0], 2048, A.bar[r0], st.proj_side.N, st.g_h1, 2048);
        gvd(st.proj_out, A.qr[r0], pin, A.orr[r0], 2048, 0, 0);
        addd(A.hr[r0], A.orr[r0], 2048, A.hr[r1]);
        gvd(st.hc2d, A.hsr[r0], 8192, A.dr[r1], 256, st.g_hs2, 2048);
        gvd(st.hc2u, A.dr[r1], 256, A.hsr[r1], 8192, 0, 0);
        addd(A.hr[r1], A.hsr[r1], 8192, A.hr[r2]);
        gvd(st.router, A.hr[r2], 2048, A.r, 256, st.g_h2, 2048, bp::DType::F32);
        gvd(st.shgu, A.hr[r2], 2048, A.sr[r0], 1024, st.g_h2, 2048);
        gvd(st.shdown, A.sr[r0], 1024, A.orr[r1], 2048, 0, 0);
        h = l + 1 == layers ? A.h : A.hr[r3];  // the result lands in A.h for the checks
        addd(A.hr[r2], A.orr[r1], 2048, h);
        hs = A.hsr[r1];
      }
      return;
    }
    if (fused) {
      // 12 tasks per layer: 10 GEMV (6 with fused input norm, 2 with fused residual), 2 adds.
      auto gvf = [&](const GemvP& g, size_t xoff, int ldx, size_t ooff, int ldo, std::initializer_list<int> deps,
                     size_t gamma, int nd, bool resid, bp::DType ot = bp::DType::BF16) {
        bp::GemvDesc d;
        d.x = act_d + xoff;
        d.ldx = ldx;
        d.w = reinterpret_cast<const uint8_t*>(par_d + g.w);
        d.scale = reinterpret_cast<const float*>(par_d + g.s);
        d.out = act_d + ooff;
        d.out_type = ot;
        d.ldo = ldo;
        d.K = g.K;
        d.N = g.N;
        if (nd) {
          d.norm_gamma = pp(gamma);
          d.norm_d = nd;
        }
        if (resid) {
          d.residual = ap(ooff);
          d.ldr = ldo;
        }
        tiles(d);
        return p.gemv(d, deps);
      };
      for (int l = 0; l < layers; ++l) {
        const SetP& st = sets[l % kSets];
        const int pin = st.proj_in.N;
        const int t1 = last < 0 ? gvf(st.hc1d, A.hs, 8192, A.d, 256, {}, st.g_hs1, 2048, false)
                                : gvf(st.hc1d, A.hs, 8192, A.d, 256, {last}, st.g_hs1, 2048, false);
        const int t2 = gv(st.hc1u, A.d, 256, A.hs, 8192, {t1});
        const int t3 = add(A.h, A.hs, 8192, {t2});
        const int t4 = gvf(st.proj_in, A.h, 2048, A.q, pin, {t3}, st.g_h1, 2048, false);
        const int t5 = gvf(st.proj_side, A.h, 2048, A.ba, st.proj_side.N, {t3}, st.g_h1, 2048, false);
        const int t6 = gvf(st.proj_out, A.q, pin, A.h, 2048, {t4, t5}, 0, 0, true);
        const int t7 = gvf(st.hc2d, A.hs, 8192, A.d, 256, {t6}, st.g_hs2, 2048, false);
        const int t8 = gv(st.hc2u, A.d, 256, A.hs, 8192, {t7});
        const int t9 = add(A.h, A.hs, 8192, {t8});
        const int t10 = gvf(st.router, A.h, 2048, A.r, 256, {t9}, st.g_h2, 2048, false, bp::DType::F32);
        const int t11 = gvf(st.shgu, A.h, 2048, A.s, 1024, {t9}, st.g_h2, 2048, false);
        last = gvf(st.shdown, A.s, 1024, A.h, 2048, {t11, t10}, 0, 0, true);
      }
      return;
    }
    for (int l = 0; l < layers; ++l) {
      const SetP& st = sets[l % kSets];
      const int pin = st.proj_in.N;
      const int t1 = last < 0 ? norm(A.hs, 2048, 4, st.g_hs1, A.hsn, {}) : norm(A.hs, 2048, 4, st.g_hs1, A.hsn, {last});
      const int t2 = gv(st.hc1d, A.hsn, 8192, A.d, 256, {t1});
      const int t3 = gv(st.hc1u, A.d, 256, A.hs, 8192, {t2});
      const int t4 = add(A.h, A.hs, 8192, {t3});
      const int t5 = norm(A.h, 2048, 1, st.g_h1, A.x, {t4});
      const int t6 = gv(st.proj_in, A.x, 2048, A.q, pin, {t5});
      const int t7 = gv(st.proj_side, A.x, 2048, A.ba, st.proj_side.N, {t5});
      const int t8 = gv(st.proj_out, A.q, pin, A.o, 2048, {t6, t7});
      const int t9 = add(A.h, A.o, 2048, {t8});
      const int t10 = norm(A.hs, 2048, 4, st.g_hs2, A.hsn, {t9});
      const int t11 = gv(st.hc2d, A.hsn, 8192, A.d, 256, {t10});
      const int t12 = gv(st.hc2u, A.d, 256, A.hs, 8192, {t11});
      const int t13 = add(A.h, A.hs, 8192, {t12});
      const int t14 = norm(A.h, 2048, 1, st.g_h2, A.x, {t13});
      const int t15 = gv(st.router, A.x, 2048, A.r, 256, {t14}, bp::DType::F32);
      const int t16 = gv(st.shgu, A.x, 2048, A.s, 1024, {t14});
      const int t17 = gv(st.shdown, A.s, 1024, A.o, 2048, {t16});
      last = add(A.h, A.o, 2048, {t17, t15});
    }
  }

  // CPU reference: interpret the finalized task list on the host mirrors.
  void reference(const bp::Program& p) {
    auto tr = [&](const void* dptr) -> uint8_t* {
      const char* c = static_cast<const char*>(dptr);
      if (c >= act_d && c < act_d + A.total) return act_h.data() + (c - act_d);
      if (c >= par_d && c < par_d + par_bytes) return par_h.data() + (c - par_d);
      std::printf("reference: pointer outside the arenas\n");
      std::exit(4);
    };
    float lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = e4m3(static_cast<uint8_t>(b));
    const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (const bp::Task& t : p.tasks()) {
      switch (static_cast<bp::Op>(t.op)) {
        case bp::Op::Gemv: {
          if (t.x.parts != 1 || t.y.parts > 1) {
            std::printf("reference: needs a program without deferred inputs\n");
            std::exit(4);
          }
          const uint8_t* xin = tr(t.x.ptr);
          const uint8_t* w = tr(t.w);
          const float* sc = reinterpret_cast<const float*>(tr(t.scale));
          uint8_t* out = tr(t.out);
          const int K = t.K, N = t.N;
          std::vector<std::vector<float>> xs(M, std::vector<float>(K));
          for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) {
              const size_t i = static_cast<size_t>(m) * t.x.ld + k;
              xs[m][k] = t.x.type == 1 ? reinterpret_cast<const float*>(xin)[i]
                                        : bf16f(reinterpret_cast<const uint16_t*>(xin)[i]);
            }
          if (t.norm_d) {  // fused input RMSNorm (deferred: the normalised x is not rounded to bf16)
            const uint16_t* gm = reinterpret_cast<const uint16_t*>(tr(t.gamma));
            const int nd = static_cast<int>(t.norm_d);
            const bool ndefer = (t.flags & bp::kTaskNormDefer) != 0;
            for (int m = 0; m < M; ++m)
              for (int q0 = 0; q0 < K; q0 += nd) {
                double ss = 0;
                for (int k = q0; k < q0 + nd; ++k) ss += static_cast<double>(xs[m][k]) * xs[m][k];
                const double inv = 1.0 / std::sqrt(ss / nd + t.eps);
                for (int k = q0; k < q0 + nd; ++k)
                  xs[m][k] = ndefer ? static_cast<float>(xs[m][k] * inv * bf16f(gm[k]))
                                    : bf16f(fbf16(xs[m][k] * static_cast<float>(inv) * bf16f(gm[k])));
              }
          }
          const uint16_t* res = t.y.ptr ? reinterpret_cast<const uint16_t*>(tr(t.y.ptr)) : nullptr;
          auto work = [&](int n0, int n1) {
            std::vector<double> acc(static_cast<size_t>(M) * (n1 - n0));
            for (int k = 0; k < K; ++k) {
              const uint8_t* row = w + static_cast<size_t>(k) * N;
              const float* srow = sc + static_cast<size_t>(k / 128) * (N / 128);
              for (int m = 0; m < M; ++m) {
                const double xv = xs[m][k];
                double* a = acc.data() + static_cast<size_t>(m) * (n1 - n0);
                for (int n = n0; n < n1; ++n) a[n - n0] += xv * (lut[row[n]] * srow[n >> 7]);
              }
            }
            for (int m = 0; m < M; ++m)
              for (int n = n0; n < n1; ++n) {
                const double v = acc[static_cast<size_t>(m) * (n1 - n0) + n - n0];
                const size_t i = static_cast<size_t>(m) * t.ld_out + n;
                if (res)
                  reinterpret_cast<uint16_t*>(out)[i] =
                      fbf16(bf16f(fbf16(static_cast<float>(v))) + bf16f(res[static_cast<size_t>(m) * t.y.ld + n]));
                else if (t.out_type == 1)
                  reinterpret_cast<float*>(out)[i] = static_cast<float>(v);
                else
                  reinterpret_cast<uint16_t*>(out)[i] = fbf16(static_cast<float>(v));
              }
          };
          const int chunks = std::min<int>(nth, N / 128);
          std::vector<std::thread> th;
          for (int c = 0; c < chunks; ++c) {
            const int n0 = (N / 128) * c / chunks * 128, n1 = (N / 128) * (c + 1) / chunks * 128;
            th.emplace_back(work, n0, n1);
          }
          for (auto& x : th) x.join();
          break;
        }
        case bp::Op::RmsNorm: {
          const int D = t.N, G = t.K;
          for (int m = 0; m < M; ++m)
            for (int gi = 0; gi < G; ++gi) {
              const uint16_t* x = reinterpret_cast<const uint16_t*>(tr(t.x.ptr)) + static_cast<size_t>(m) * t.x.ld + gi * D;
              const uint16_t* gm = reinterpret_cast<const uint16_t*>(tr(t.gamma)) + gi * D;
              uint16_t* y = reinterpret_cast<uint16_t*>(tr(t.out)) + static_cast<size_t>(m) * t.ld_out + gi * D;
              double ss = 0;
              for (int i = 0; i < D; ++i) ss += static_cast<double>(bf16f(x[i])) * bf16f(x[i]);
              const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + t.eps));
              std::vector<uint16_t> tmp(D);
              for (int i = 0; i < D; ++i) tmp[i] = fbf16(bf16f(x[i]) * inv * bf16f(gm[i]));
              std::memcpy(y, tmp.data(), D * 2);
            }
          break;
        }
        case bp::Op::Add: {
          for (int m = 0; m < M; ++m) {
            const uint16_t* a = reinterpret_cast<const uint16_t*>(tr(t.x.ptr)) + static_cast<size_t>(m) * t.x.ld;
            const uint16_t* b = reinterpret_cast<const uint16_t*>(tr(t.y.ptr)) + static_cast<size_t>(m) * t.y.ld;
            uint16_t* y = reinterpret_cast<uint16_t*>(tr(t.out)) + static_cast<size_t>(m) * t.ld_out;
            for (int i = 0; i < t.N; ++i) y[i] = fbf16(bf16f(a[i]) + bf16f(b[i]));
          }
          break;
        }
        default: break;
      }
    }
  }
};

struct Cmp {
  double rel_l2, max_rel;
};
Cmp compare_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
  double num = 0, den = 0, mx = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(bf16f(got[i])) - bf16f(ref[i]);
    num += d * d;
    den += static_cast<double>(bf16f(ref[i])) * bf16f(ref[i]);
    mx = std::max(mx, std::fabs(d));
  }
  const double rms = std::sqrt(den / n);
  return {std::sqrt(num / std::max(den, 1e-30)), mx / std::max(rms, 1e-30)};
}
Cmp compare_f32(const float* got, const float* ref, size_t n) {
  double num = 0, den = 0, mx = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
    mx = std::max(mx, std::fabs(d));
  }
  const double rms = std::sqrt(den / n);
  return {std::sqrt(num / std::max(den, 1e-30)), mx / std::max(rms, 1e-30)};
}

struct ChainRig {
  Gpu& g;
  Chain c;
  std::vector<uint8_t> act0;  // initial activations
  std::vector<uint8_t> ref;   // reference result
  std::vector<uint8_t> dev0;  // first device result: every mode must match it bit for bit
  ChainRig(Gpu& gg, int M, int layers, int fused, bool defer = false) : g(gg) {
    c.M = M;
    c.layers = layers;
    c.fused = fused;
    c.defer = defer;
    c.add_tile = env_int("CROCINFER_ADD_TILE", 256);
    if (const char* e = std::getenv("CROCINFER_TILES")) {  // "KxN=BNxBK,..."
      std::string v(e);
      size_t pos = 0;
      while (pos < v.size()) {
        size_t end = v.find(',', pos);
        if (end == std::string::npos) end = v.size();
        int K, N, bn, bk;
        if (std::sscanf(v.substr(pos, end - pos).c_str(), "%dx%d=%dx%d", &K, &N, &bn, &bk) == 4) {
          c.tile_env[{K, N}] = {bn, bk};
          std::printf("tile override %dx%d: %dx%d\n", K, N, bn, bk);
        }
        pos = end + 1;
      }
    }
    c.layout();
    c.fill_host(42);
    act0 = c.act_h;
    c.act_d = static_cast<char*>(g.alloc(c.A.total));
    c.par_d = static_cast<char*>(g.alloc(c.par_bytes));
    g.q.memcpy(c.par_d, c.par_h.data(), c.par_bytes).wait();
  }
  void reset_act() { g.q.memcpy(c.act_d, act0.data(), act0.size()).wait(); }
  // Against the CPU: a random-weight chain amplifies rounding differences layer after layer
  // (bit exact after 1 layer, ~1e-3 after 4, ~1e-2 after 12), so the CPU tolerance only applies up
  // to 4 layers (which covers both layer kinds). Deeper chains rely on the bit-exact agreement of
  // all device modes (deterministic split-K order), which a synchronisation bug would break.
  // With deferred split-K the outputs of deferred GEMVs (hs, s, ...) are never stored, so only h
  // and r are compared; the reference and the first device result then come from the same program
  // without defer (same tiles), and the deferred modes must match it bit for bit.
  bool check(const char* what) {
    std::vector<uint8_t> got(c.A.total);
    g.q.memcpy(got.data(), c.act_d, got.size()).wait();
    const int M = c.M;
    const bool cpu_gate = c.layers <= 4;
    auto bf = [&](size_t off, size_t n, const char* name) {
      Cmp r = compare_bf16(reinterpret_cast<const uint16_t*>(got.data() + off),
                           reinterpret_cast<const uint16_t*>(ref.data() + off), n);
      std::printf("    %-3s rel_l2 %.2e  max|err|/rms %.2e\n", name, r.rel_l2, r.max_rel);
      return !cpu_gate || r.rel_l2 < 1e-2;
    };
    std::printf("  check %s:\n", what);
    if (env_int("CROCINFER_CMP_ALL", 0) && c.fused == 2 && !c.defer) {  // debug: every intermediate of layer 0/1
      struct R { const char* n; size_t off; int cols; } rs[] = {
          {"d0", c.A.dr[0], 256},  {"hs0", c.A.hsr[0], 8192}, {"h0", c.A.hr[0], 2048}, {"q0", c.A.qr[0], 6144},
          {"ba0", c.A.bar[0], 128}, {"o0", c.A.orr[0], 2048}, {"h1", c.A.hr[1], 2048},  {"d1", c.A.dr[1], 256},
          {"hs1", c.A.hsr[1], 8192}, {"h2", c.A.hr[2], 2048}, {"s0", c.A.sr[0], 1024},  {"o1", c.A.orr[1], 2048}};
      for (const R& r : rs) bf(r.off, static_cast<size_t>(M) * r.cols, r.n);
    }
    bool ok = bf(c.A.h, M * 2048, "h");
    if (!c.defer) {
      ok = bf(c.A.hs, M * 8192, "hs") && ok;
      ok = bf(c.A.s, M * 1024, "s") && ok;
    }
    Cmp r = compare_f32(reinterpret_cast<const float*>(got.data() + c.A.r), reinterpret_cast<const float*>(ref.data() + c.A.r),
                        M * 256);
    std::printf("    %-3s rel_l2 %.2e  max|err|/rms %.2e%s\n", "r", r.rel_l2, r.max_rel,
                cpu_gate ? "" : "   (vs CPU: informational at this depth)");
    ok = ok && (!cpu_gate || r.rel_l2 < 1e-2);
    bool same = true;
    if (dev0.empty()) {
      dev0 = got;
    } else if (c.defer) {
      same = std::memcmp(dev0.data() + c.A.h, got.data() + c.A.h, M * 2048 * 2) == 0 &&
             std::memcmp(dev0.data() + c.A.r, got.data() + c.A.r, M * 256 * 4) == 0;
      std::printf("    h and r bit-identical to the program without defer: %s\n", same ? "yes" : "NO");
    } else {
      same = std::memcmp(dev0.data(), got.data(), got.size()) == 0;
      std::printf("    bit-identical to the first device mode: %s\n", same ? "yes" : "NO");
    }
    ok = ok && same;
    std::printf("  -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
  }
};

// Per-op GEMV kernel time for every valid tile of every chain shape (weights rotate through all
// copies of the shape in the 8 weight sets, so reads come from DRAM).
int cmd_tune(Gpu& g, int M, int reps, int nwg_req, bool defer, int wgs) {
  ChainRig rig(g, M, 1, false);
  const int nmax = bp::max_resident_wgs(g.q, M, false, wgs);
  const int nwg = nwg_req > 0 ? std::min(nwg_req, nmax) : nmax;
  const bool xmx = xmx_env() && M >= 4;
  std::printf("tune M=%d, %d WGs of %d lanes, defer %d, l2_ahead %u, xmx %d\n", M, nwg, wgs, defer ? 1 : 0,
              l2_ahead_env(), xmx ? 1 : 0);
  std::vector<std::pair<int, int>> shapes = {{8192, 256}, {256, 8192}, {2048, 6144}, {2048, 4608}, {2048, 2048},
                                             {2048, 1024}, {2048, 640},  {2048, 256},  {2048, 128},  {512, 2048}};
  Bufs bb = alloc_bufs(g, 1 << 20, 1 << 20, size_t(16) << 22);
  const char* only = std::getenv("CROCINFER_TUNE_SHAPES");  // e.g. "2048x128,2048x6144"
  for (auto [K, N] : shapes) {
    if (only) {
      char key[32];
      std::snprintf(key, sizeof key, "%dx%d", K, N);
      const std::string list = std::string(",") + only + ",";
      if (list.find(std::string(",") + key + ",") == std::string::npos) continue;
    }
    std::vector<const GemvP*> copies;
    for (const SetP& st : rig.c.sets)
      for (const GemvP* gp : {&st.hc1d, &st.hc1u, &st.proj_in, &st.proj_side, &st.proj_out, &st.hc2d, &st.hc2u,
                              &st.router, &st.shgu, &st.shdown})
        if (gp->K == K && gp->N == N) copies.push_back(gp);
    while (copies.size() < 8) copies.push_back(copies[copies.size() % copies.size()]);
    struct R { int bn, bk, tiles; double us, span, pers; };
    std::vector<R> res;
    for (int bn : {128, 256, 512, 1024})
      for (int bk = 64; bk <= K; bk *= 2) {
        if (!bp::gemv_tile_valid(K, N, bn, bk, wgs, xmx)) continue;
        const int tiles = (N / bn) * (K / bk);
        if (tiles > 4096) continue;
        bp::Program p(M);
        int prev = -1;
        for (const GemvP* gp : copies) {
          bp::GemvDesc d;
          d.x = rig.c.act_d + rig.c.A.hsn;
          d.ldx = K;
          d.w = reinterpret_cast<const uint8_t*>(rig.c.par_d + gp->w);
          d.scale = reinterpret_cast<const float*>(rig.c.par_d + gp->s);
          d.out = rig.c.act_d + rig.c.A.hs;
          d.ldo = N;
          d.K = K;
          d.N = N;
          d.bn = bn;
          d.bk = bk;
          d.defer = defer;  // no consumer here: the time without any split-K fixup
          // chained (each GEMV waits for the previous one), as in a real step
          prev = prev < 0 ? p.gemv(d) : p.gemv(d, {prev});
        }
        try {
          p.set_xmx(xmx);
          p.finalize(nwg, size_t(16) << 20, wgs);
        } catch (const std::exception&) {
          continue;
        }
        p.upload(g.q, bb.b.plan, bb.b.scratch);
        g.q.memset(bb.b.state, 0, p.state_bytes()).wait();
        double best = 1e30, span = 1e30;
        for (int r = 0; r < reps; ++r) {
          std::vector<sycl::event> evs;
          bp::run_per_op(g.q, p, bb.b, &evs).wait();
          double sum = 0;
          for (auto& e : evs) sum += ns_of(e);
          best = std::min(best, sum / evs.size());
          span = std::min(span, static_cast<double>(evs.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                    evs.front().get_profiling_info<sycl::info::event_profiling::command_start>()) /
                                    evs.size());
        }
        double pers = 1e30;
        for (int r = 0; r < reps; ++r) {
          bp::LaunchOptions o;
          o.spin_cap = kSpinCap;
          o.l2_ahead = l2_ahead_env();
          auto e = bp::run_persistent(g.q, p, bb.b, static_cast<uint32_t>(r + 1), o);
          e.wait();
          pers = std::min(pers, ns_of(e) / copies.size());
        }
        if (!check_ctl(g.q, bb.b.state, "tune")) return 2;
        res.push_back({bn, bk, tiles, best / 1e3, span / 1e3, pers / 1e3});
      }
    std::sort(res.begin(), res.end(), [](const R& a, const R& b) { return a.us < b.us; });
    std::printf("K=%5d N=%5d (%5.2f MB, floor %5.2f us):", K, N, K * N / 1e6, K * N / 585e3);
    for (size_t i = 0; i < res.size() && i < 3; ++i)
      std::printf("  %dx%d/%d: kernel %.2f us (%.0f GB/s), eager span %.2f, persistent %.2f us/task", res[i].bn,
                  res[i].bk, res[i].tiles, res[i].us, K * static_cast<double>(N) / (res[i].us * 1e3), res[i].span,
                  res[i].pers);
    std::printf("\n");
  }
  return 0;
}

int cmd_chain(Gpu& g, int M, int layers, int reps, int nwg_req, bool stats_only, int fused, bool defer, int wgs) {
  const int nmax_s = bp::max_resident_wgs(g.q, M, false, wgs);
  const int nmax_d = bp::max_resident_wgs(g.q, M, true, wgs);
  const int nwg = nwg_req > 0 ? std::min(nwg_req, std::min(nmax_s, nmax_d)) : std::min(nmax_s, nmax_d);
  ChainRig rig(g, M, layers, fused, defer);
  // Deferred: by default the GEMV tiles are the ones chosen without defer, so the difference to a
  // defer=0 run is the split-K fixup alone (CROCINFER_DEFER_OWN_TILES=1: the defer cost model chooses).
  // The same tiles without defer then give the CPU reference and the golden device result.
  auto tiles_of = [](const bp::Program& q) {
    std::vector<std::pair<int, int>> v;
    for (const bp::Task& t : q.tasks())
      if (t.op == static_cast<uint32_t>(bp::Op::Gemv)) v.push_back({t.bn, t.bk});
    return v;
  };
  auto make = [&](bool df, const std::vector<std::pair<int, int>>* tl) {
    rig.c.defer = df;
    rig.c.tile_list = tl;
    bp::Program q(M);
    rig.c.build(q);
    q.set_xmx(xmx_env());
    q.set_dataflow(fused == 2);
    q.finalize(nwg, size_t(4) << 20, wgs);
    rig.c.tile_list = nullptr;
    rig.c.defer = defer;
    return q;
  };
  bp::Program p = make(false, nullptr);
  bp::Program pref = p;
  if (defer) {
    const char* own = std::getenv("CROCINFER_DEFER_OWN_TILES");
    std::vector<std::pair<int, int>> tl = tiles_of(p);
    p = (own && std::atoi(own)) ? make(true, nullptr) : make(true, &tl);
    tl = tiles_of(p);
    pref = make(false, &tl);
  }
  const double wbytes = static_cast<double>(p.weight_bytes());
  std::printf("chain%s%s: M=%d, %d layers, %zu tasks, %zu items, %d WGs (max co-resident %d), weights %.1f MB/step, "
              "floor at 585 GB/s %.1f us\n",
              fused == 2 ? " (dataflow)" : fused ? " (fused norm/residual)" : "", defer ? " (deferred split-K)" : "", M, layers, p.num_tasks(), p.num_items(), nwg, nmax_s, wbytes / 1e6,
              wbytes / 585e3);
  {
    std::map<std::string, int> seen;
    for (size_t i = 0; i < p.num_tasks() && i < 36; ++i) {
      const bp::Task& t = p.tasks()[i];
      if (t.op != static_cast<uint32_t>(bp::Op::Gemv)) continue;
      char key[64];
      std::snprintf(key, sizeof key, "%dx%d", t.K, t.N);
      if (seen[key]++) continue;
      std::printf("  %s\n", p.describe_task(static_cast<int>(i)).c_str());
    }
  }
  Bufs st = alloc_bufs(g, p.plan_bytes(), p.state_bytes(), p.scratch_bytes());
  Bufs dy = alloc_bufs(g, 64, p.state_bytes(), 0);
  dy.b.plan = st.b.plan;
  dy.b.scratch = st.b.scratch;
  dy.plan_cap = st.plan_cap;
  std::printf("device memory in use by this test: %.1f MB\n", g.bytes / 1e6);
  p.upload(g.q, st.b.plan, st.b.scratch);
  g.q.memset(st.b.state, 0, p.state_bytes());
  g.q.memset(dy.b.state, 0, p.state_bytes()).wait();

  // reference
  auto t0 = std::chrono::steady_clock::now();
  rig.c.act_h = rig.act0;
  rig.c.reference(defer ? pref : p);
  rig.ref = rig.c.act_h;
  std::printf("CPU reference: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (defer && !stats_only) {
    Bufs rb = alloc_bufs(g, pref.plan_bytes(), pref.state_bytes(), pref.scratch_bytes());
    pref.upload(g.q, rb.b.plan, rb.b.scratch);
    g.q.memset(rb.b.state, 0, pref.state_bytes()).wait();
    rig.reset_act();
    bp::LaunchOptions o;
    o.spin_cap = kSpinCap;
    o.l2_ahead = l2_ahead_env();
    bp::run_persistent(g.q, pref, rb.b, 1, o).wait();
    if (!check_ctl(g.q, rb.b.state, "reference program")) return 2;
    if (!rig.check("persistent static, program without defer")) return 1;
  }

  uint32_t ep_s = 0, ep_d = 0;
  bp::LaunchOptions os, od;
  os.spin_cap = od.spin_cap = kSpinCap;
  os.l2_ahead = l2_ahead_env();
  std::printf("work-groups of %d lanes, static schedule L2 lookahead %u items\n", wgs, os.l2_ahead);
  od.dynamic = true;
  if (const char* r = std::getenv("CROCINFER_ORDINARY_LAUNCH"); r && std::atoi(r)) os.cooperative = od.cooperative = false;

  if (stats_only) {
    // Wait time from spin iterations: calibrate one iteration first (one WG spinning alone; under
    // load an iteration is slower, so this is a lower bound on the wait time).
    auto* ctl = static_cast<bp::Control*>(g.alloc(sizeof(bp::Control) + 4096));
    uint32_t* ctr = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(ctl) + sizeof(bp::Control));
    std::vector<double> cal;
    for (int r = 0; r < 3; ++r) {
      g.q.memset(ctl, 0, sizeof(bp::Control) + 4096).wait();
      cal.push_back(ns_of(bp::spin_probe(g.q, ctl, ctr, 1u << 14)) / (1u << 14));
    }
    const double ns_iter = vmin(cal);
    auto* stats = static_cast<bp::WgStats*>(g.alloc(sizeof(bp::WgStats) * nwg));
    for (bool dyn : {false, true}) {
      Bufs& bb = dyn ? dy : st;
      uint32_t& ep = dyn ? ep_d : ep_s;
      bp::LaunchOptions o = dyn ? od : os;
      o.stats = stats;
      std::vector<double> kt;
      std::vector<bp::WgStats> hs(nwg), best;
      for (int r = 0; r < std::max(reps, 3); ++r) {
        auto e = bp::run_persistent(g.q, p, bb.b, ++ep, o);
        e.wait();
        if (!check_ctl(g.q, bb.b.state, "stats")) {
          g.q.memcpy(hs.data(), stats, sizeof(bp::WgStats) * nwg).wait();
          std::printf("  items per WG at exit:");
          for (int w = 0; w < nwg; ++w) std::printf(" %u", hs[w].items);
          std::printf("\n");
          return 2;
        }
        kt.push_back(ns_of(e));
        if (kt.back() <= vmin(kt)) {
          g.q.memcpy(hs.data(), stats, sizeof(bp::WgStats) * nwg).wait();
          best = hs;
        }
      }
      double isum = 0, ssum = 0, stsum = 0, smax = 0, imax = 0, imin = 1e30;
      for (auto& s : best) {
        isum += s.items;
        ssum += s.spins;
        stsum += s.stalls;
        smax = std::max<double>(smax, s.spins);
        imax = std::max<double>(imax, s.items);
        imin = std::min<double>(imin, s.items);
      }
      std::printf("%s: kernel %.1f us (min of %zu); per WG: items %.1f (min %.0f max %.0f), stalled waits %.1f, "
                  "spin iterations %.0f (max %.0f) = ~%.1f us of waiting at %.1f ns/iteration (%.0f%% of the kernel)\n",
                  dyn ? "dynamic" : "static", vmin(kt) / 1e3, kt.size(), isum / nwg, imin, imax, stsum / nwg,
                  ssum / nwg, smax, ssum / nwg * ns_iter / 1e3, ns_iter, 100.0 * ssum / nwg * ns_iter / vmin(kt));
    }
    return 0;
  }

  // correctness, each mode from the same initial activations
  bool ok = true;
  rig.reset_act();
  {
    auto e = bp::run_persistent(g.q, p, st.b, ++ep_s, os);
    e.wait();
    if (!check_ctl(g.q, st.b.state, "static")) {
      // debug: per-task completed units (sum of the 16 sub-counters, 256 B apart) and split-K counters
      std::vector<uint32_t> stt(p.state_bytes() / 4);
      g.q.memcpy(stt.data(), st.b.state, p.state_bytes()).wait();
      const uint32_t* done = stt.data() + p.state_off_done() / 4;
      const uint32_t* cnt = stt.data() + p.state_off_cnt() / 4;
      for (int i = 0; i < 12 && i < static_cast<int>(p.num_tasks()); ++i) {
        uint32_t sum = 0;
        for (int j = 0; j < 16; ++j) sum += done[(i * 16 + j) * 64];
        const bp::Task& t = p.tasks()[i];
        std::printf("  task %2d units %u/%u  %s", i, sum, t.units, p.describe_task(i).c_str());
        if (t.op == 1 && t.K / t.bk > 1) {
          std::printf("  colcnt:");
          for (int n = 0; n < t.N / t.bn && n < 8; ++n) std::printf(" %u", cnt[(t.cnt_off + n) * 64]);
        }
        std::printf("\n");
      }
      return 2;
    }
    ok &= rig.check("persistent static");
  }
  rig.reset_act();
  {
    auto e = bp::run_persistent(g.q, p, dy.b, ++ep_d, od);
    e.wait();
    if (!check_ctl(g.q, dy.b.state, "dynamic")) return 2;
    ok &= rig.check("persistent dynamic");
  }
  rig.reset_act();
  bp::run_per_op(g.q, p, st.b).wait();
  ok &= rig.check("one kernel per op");

  syclex::command_graph<syclex::graph_state::modifiable> graph(g.q.get_context(), g.q.get_device());
  graph.begin_recording(g.q);
  bp::run_per_op(g.q, p, st.b);
  graph.end_recording(g.q);
  auto gexec = graph.finalize();
  rig.reset_act();
  g.q.ext_oneapi_graph(gexec).wait();
  ok &= rig.check("SYCL graph");
  if (!ok) {
    std::printf("correctness FAILED, skipping timing\n");
    return 1;
  }

  // timing
  std::vector<double> t_s, t_d, t_op_span, t_op_sum, t_op_wall, t_g, t_g_wall;
  std::map<uint32_t, double> op_type_ns;  // per-op mode: kernel time by op type (best run)
  for (int r = 0; r < reps; ++r) {
    {
      auto e = bp::run_persistent(g.q, p, st.b, ++ep_s, os);
      e.wait();
      t_s.push_back(ns_of(e));
    }
    {
      auto e = bp::run_persistent(g.q, p, dy.b, ++ep_d, od);
      e.wait();
      t_d.push_back(ns_of(e));
    }
    {
      std::vector<sycl::event> evs;
      evs.reserve(p.num_tasks());
      auto w0 = std::chrono::steady_clock::now();
      bp::run_per_op(g.q, p, st.b, &evs).wait();
      t_op_wall.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count());
      const double span =
          static_cast<double>(evs.back().get_profiling_info<sycl::info::event_profiling::command_end>() -
                              evs.front().get_profiling_info<sycl::info::event_profiling::command_start>());
      double sum = 0;
      std::map<uint32_t, double> by;
      for (size_t i = 0; i < evs.size(); ++i) {
        const double k = ns_of(evs[i]);
        sum += k;
        by[p.tasks()[i].op] += k;
      }
      if (t_op_span.empty() || span < vmin(t_op_span)) op_type_ns = by;
      t_op_span.push_back(span);
      t_op_sum.push_back(sum);
    }
    {
      auto w0 = std::chrono::steady_clock::now();
      auto e = g.q.ext_oneapi_graph(gexec);
      e.wait();
      t_g_wall.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count());
      try {
        t_g.push_back(ns_of(e));
      } catch (const sycl::exception&) {
      }
    }
  }
  if (!check_ctl(g.q, st.b.state, "static timing") || !check_ctl(g.q, dy.b.state, "dynamic timing")) return 2;
  auto row = [&](const char* name, const std::vector<double>& t) {
    if (t.empty()) {
      std::printf("| %-40s | %10s | %10s | %8s | %6s |\n", name, "n/a", "n/a", "", "");
      return;
    }
    const double mn = vmin(t), md = median(t);
    std::printf("| %-40s | %10.1f | %10.1f | %8.0f | %5.0f%% |\n", name, mn / 1e3, md / 1e3, wbytes / mn,
                100.0 * (wbytes / mn) / 585.0);
  };
  std::printf("\nM=%d, %d layers, %zu tasks (%d GEMV), %d WGs, %d reps\n", M, layers, p.num_tasks(), 10 * layers, nwg, reps);
  std::printf("| %-40s | %10s | %10s | %8s | %6s |\n", "mode", "min us", "median us", "GB/s", "of 585");
  std::printf("|%s|%s|%s|%s|%s|\n", std::string(42, '-').c_str(), std::string(12, '-').c_str(),
              std::string(12, '-').c_str(), std::string(10, '-').c_str(), std::string(8, '-').c_str());
  row("persistent, static schedule", t_s);
  row("persistent, dynamic queue", t_d);
  row("one kernel per op, eager (device span)", t_op_span);
  row("one kernel per op, eager (wall)", t_op_wall);
  row("one kernel per op, SYCL graph (event)", t_g);
  row("one kernel per op, SYCL graph (wall)", t_g_wall);
  row("  sum of per-op kernel times (no gaps)", t_op_sum);
  std::printf("floor: %.1f us of weight reads at 585 GB/s\n", wbytes / 585e3);
  std::printf("per-op kernel time by type (best eager run): gemv %.1f us, rmsnorm %.1f us, add %.1f us\n",
              op_type_ns[1] / 1e3, op_type_ns[2] / 1e3, op_type_ns[3] / 1e3);
  return 0;
}

}  // namespace

// The chain one kernel per op with the runtime's tiles against the same chain with every GEMV
// launched by crocinfer::gemv_small (gs::choose per shape). The runtime's rows are the baseline of the
// same session: deferred split-K (the 5.8 ms configuration for fused=0) and plain.
int cmd_smallchain(Gpu& g, int M, int layers, int reps, int fused) {
  namespace gs = crocinfer::gemv_small;
  const int wgs = 128;
  const int nwg = std::min(bp::max_resident_wgs(g.q, M, false, wgs), bp::max_resident_wgs(g.q, M, true, wgs));
  ChainRig rig(g, M, layers, fused, false);
  std::vector<std::pair<int, int>> tl;
  auto make = [&](bool df, const std::vector<std::pair<int, int>>* list) {
    rig.c.defer = df;
    rig.c.tile_list = list;
    bp::Program q(M);
    rig.c.build(q);
    q.set_xmx(xmx_env());
    q.finalize(nwg, size_t(4) << 20, wgs);
    rig.c.tile_list = nullptr;
    rig.c.defer = false;
    return q;
  };
  bp::Program p = make(false, nullptr);
  for (const bp::Task& t : p.tasks())
    if (t.op == static_cast<uint32_t>(bp::Op::Gemv)) tl.push_back({t.bn, t.bk});
  bp::Program pd = make(true, &tl);
  const double wbytes = static_cast<double>(p.weight_bytes());
  std::printf("smallchain%s: M=%d, %d layers, %zu tasks, weights %.1f MB/step, floor at 585 GB/s %.1f us\n",
              fused ? " (fused norm/residual)" : "", M, layers, p.num_tasks(), wbytes / 1e6, wbytes / 585e3);

  // gemv_small launcher: one Desc per task, config from choose(); all GEMVs run in order on the
  // in-order queue, so they share one scratch and one counter area (counters return to zero).
  float* gscr = static_cast<float*>(g.alloc(size_t(16) << 20));
  auto* gctr = static_cast<uint32_t*>(g.alloc(size_t(256) << 10));
  g.q.memset(gctr, 0, size_t(256) << 10).wait();
  auto desc_of = [&](const bp::Task& t) {
    gs::Desc d;
    d.M = t.M;
    d.K = t.K;
    d.N = t.N;
    d.x = static_cast<const uint16_t*>(t.x.ptr);
    d.ldx = t.x.ld;
    d.w = t.w;
    d.scale = t.scale;
    d.out = t.out;
    d.out_f32 = t.out_type == static_cast<uint32_t>(bp::DType::F32);
    d.ldo = t.ld_out;
    if (t.gamma) {
      d.norm_gamma = t.gamma;
      d.norm_d = static_cast<int>(t.norm_d);
      d.norm_eps = t.eps;
    }
    if (t.y.ptr) {
      d.residual = static_cast<const uint16_t*>(t.y.ptr);
      d.ldr = t.y.ld;
    }
    return d;
  };
  std::map<std::string, int> shown;
  for (const bp::Task& t : p.tasks()) {
    if (t.op != static_cast<uint32_t>(bp::Op::Gemv)) continue;
    if (t.x.type != static_cast<uint32_t>(bp::DType::BF16) || t.x.parts > 1) {
      std::printf("unsupported GEMV input for gemv_small\n");
      return 1;
    }
    const gs::Desc d = desc_of(t);
    const gs::Config c = gs::choose(M, t.K, t.N);
    const std::string why = gs::check(d, c);
    char key[96];
    std::snprintf(key, sizeof key, "%dx%d%s%s", t.K, t.N, d.norm_gamma ? " +norm" : "", d.residual ? " +residual" : "");
    if (!why.empty()) {
      std::printf("gemv_small rejects %s: %s\n", key, why.c_str());
      return 1;
    }
    if (gs::scratch_floats(d, c) * 4 > (size_t(16) << 20) || gs::counter_words(d, c) * 4 > (size_t(256) << 10)) {
      std::printf("gemv_small scratch too small for %s\n", key);
      return 1;
    }
    if (!shown[key]++)
      std::printf("  %-26s %s ks %d, %d WGs\n", key, gs::describe(c).c_str(), gs::k_slices(d, c), gs::num_wgs(d, c));
  }
  // gs_pairs (timing only): first and last event of every GEMV (two-kernel GEMVs submit two).
  std::vector<std::pair<sycl::event, sycl::event>>* gs_pairs = nullptr;
  const bp::GemvLauncher gl = [&](sycl::queue& q, const bp::Task& t) {
    if (!gs_pairs) return gs::run(q, desc_of(t), gs::choose(t.M, t.K, t.N), gscr, gctr);
    std::vector<sycl::event> ev;
    auto e = gs::run(q, desc_of(t), gs::choose(t.M, t.K, t.N), gscr, gctr, &ev);
    gs_pairs->push_back({ev.front(), ev.back()});
    return e;
  };

  Bufs bp_ = alloc_bufs(g, p.plan_bytes(), p.state_bytes(), p.scratch_bytes());
  Bufs bd = alloc_bufs(g, pd.plan_bytes(), pd.state_bytes(), pd.scratch_bytes());
  p.upload(g.q, bp_.b.plan, bp_.b.scratch);
  pd.upload(g.q, bd.b.plan, bd.b.scratch);
  g.q.memset(bp_.b.state, 0, p.state_bytes());
  g.q.memset(bd.b.state, 0, pd.state_bytes()).wait();
  std::printf("device memory in use by this test: %.1f MB\n", g.bytes / 1e6);

  auto t0 = std::chrono::steady_clock::now();
  rig.c.act_h = rig.act0;
  rig.c.reference(p);
  rig.ref = rig.c.act_h;
  std::printf("CPU reference: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  // correctness: runtime tiles (checked as in `chain`), then gemv_small vs the CPU and run to run
  bool ok = true;
  rig.reset_act();
  bp::run_per_op(g.q, p, bp_.b).wait();
  ok &= rig.check("runtime tiles, one kernel per op");
  const bool cpu_gate = layers <= 4;
  std::vector<uint8_t> gs_first;
  auto check_gs = [&](const char* what) {
    std::vector<uint8_t> got(rig.c.A.total);
    g.q.memcpy(got.data(), rig.c.act_d, got.size()).wait();
    std::printf("  check %s:\n", what);
    bool good = true;
    auto bf = [&](size_t off, size_t n, const char* name) {
      Cmp r = compare_bf16(reinterpret_cast<const uint16_t*>(got.data() + off),
                           reinterpret_cast<const uint16_t*>(rig.ref.data() + off), n);
      std::printf("    %-3s rel_l2 %.2e  max|err|/rms %.2e\n", name, r.rel_l2, r.max_rel);
      good &= !cpu_gate || r.rel_l2 < 1e-2;
    };
    bf(rig.c.A.h, static_cast<size_t>(M) * 2048, "h");
    bf(rig.c.A.hs, static_cast<size_t>(M) * 8192, "hs");
    bf(rig.c.A.s, static_cast<size_t>(M) * 1024, "s");
    Cmp r = compare_f32(reinterpret_cast<const float*>(got.data() + rig.c.A.r),
                        reinterpret_cast<const float*>(rig.ref.data() + rig.c.A.r), static_cast<size_t>(M) * 256);
    std::printf("    r   rel_l2 %.2e  max|err|/rms %.2e%s\n", r.rel_l2, r.max_rel,
                cpu_gate ? "" : "   (vs CPU: informational at this depth)");
    good &= !cpu_gate || r.rel_l2 < 1e-2;
    if (gs_first.empty()) {
      gs_first = got;
    } else {
      const bool same = std::memcmp(gs_first.data(), got.data(), got.size()) == 0;
      std::printf("    bit-identical to the first gemv_small run: %s\n", same ? "yes" : "NO");
      good &= same;
    }
    std::printf("  -> %s\n", good ? "PASS" : "FAIL");
    return good;
  };
  for (int r = 0; r < 2; ++r) {
    rig.reset_act();
    bp::run_per_op(g.q, p, bp_.b, nullptr, gl).wait();
    ok &= check_gs(r ? "gemv_small, one kernel per op (rerun)" : "gemv_small, one kernel per op");
  }

  auto record = [&](bp::Program& prog, Bufs& bb, const bp::GemvLauncher& l) {
    syclex::command_graph<syclex::graph_state::modifiable> graph(g.q.get_context(), g.q.get_device());
    graph.begin_recording(g.q);
    bp::run_per_op(g.q, prog, bb.b, nullptr, l);
    graph.end_recording(g.q);
    return graph.finalize();
  };
  auto g_def = record(pd, bd, {});
  auto g_tile = record(p, bp_, {});
  auto g_gs = record(p, bp_, gl);
  rig.reset_act();
  g.q.ext_oneapi_graph(g_gs).wait();
  ok &= check_gs("gemv_small, SYCL graph");
  if (!ok) {
    std::printf("correctness FAILED, skipping timing\n");
    return 1;
  }

  // timing: modes interleaved per rep (production shares the card, so compare min and median)
  struct Mode {
    const char* name;
    bp::Program* p;
    Bufs* b;
    const bp::GemvLauncher* l;
    decltype(g_gs)* graph;
    std::vector<double> span, wall, gwall, sum;
    std::map<std::string, double> gemv_by_shape;  // best eager run
    double gemv_ns = 0, other_ns = 0;
  };
  const bp::GemvLauncher none;
  std::vector<Mode> modes = {{"runtime tiles, deferred split-K", &pd, &bd, &none, &g_def},
                             {"runtime tiles, plain", &p, &bp_, &none, &g_tile},
                             {"gemv_small", &p, &bp_, &gl, &g_gs}};
  for (int r = 0; r < reps; ++r) {
    for (Mode& m : modes) {
      std::vector<sycl::event> evs;
      evs.reserve(m.p->num_tasks() * 2);
      std::vector<std::pair<sycl::event, sycl::event>> pairs;
      pairs.reserve(m.p->num_tasks());
      gs_pairs = *m.l ? &pairs : nullptr;
      auto w0 = std::chrono::steady_clock::now();
      bp::run_per_op(g.q, *m.p, m.b->b, &evs, *m.l).wait();
      m.wall.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count());
      gs_pairs = nullptr;
      auto t_start = [](const sycl::event& e) { return e.get_profiling_info<sycl::info::event_profiling::command_start>(); };
      auto t_end = [](const sycl::event& e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
      const bool first_gs = !pairs.empty() && m.p->tasks()[0].op == static_cast<uint32_t>(bp::Op::Gemv);
      const double span = static_cast<double>(t_end(evs.back()) - (first_gs ? t_start(pairs[0].first) : t_start(evs.front())));
      double sum = 0, gemv = 0;
      std::map<std::string, double> by;
      size_t gi = 0;
      for (size_t i = 0; i < evs.size(); ++i) {
        const bool is_gemv = m.p->tasks()[i].op == static_cast<uint32_t>(bp::Op::Gemv);
        const double k = is_gemv && !pairs.empty() ? static_cast<double>(t_end(pairs[gi].second) - t_start(pairs[gi].first))
                                                   : ns_of(evs[i]);
        if (is_gemv) ++gi;
        sum += k;
        const bp::Task& t = m.p->tasks()[i];
        if (t.op == static_cast<uint32_t>(bp::Op::Gemv)) {
          gemv += k;
          char key[32];
          std::snprintf(key, sizeof key, "%dx%d", t.K, t.N);
          by[key] += k;
        }
      }
      if (m.span.empty() || span < vmin(m.span)) {
        m.gemv_by_shape = by;
        m.gemv_ns = gemv;
        m.other_ns = sum - gemv;
      }
      m.span.push_back(span);
      m.sum.push_back(sum);
      w0 = std::chrono::steady_clock::now();
      g.q.ext_oneapi_graph(*m.graph).wait();
      m.gwall.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - w0).count());
    }
  }
  std::printf("\nM=%d, %d layers, %zu tasks, %d reps (modes interleaved); times in us\n", M, layers, p.num_tasks(), reps);
  std::printf("| mode | eager span min / med | eager wall min / med | graph wall min / med | sum of kernels min | "
              "GEMV kernels | other kernels |\n|---|---|---|---|---|---|---|\n");
  for (Mode& m : modes)
    std::printf("| %s | %.1f / %.1f | %.1f / %.1f | %.1f / %.1f | %.1f | %.1f | %.1f |\n", m.name, vmin(m.span) / 1e3,
                median(m.span) / 1e3, vmin(m.wall) / 1e3, median(m.wall) / 1e3, vmin(m.gwall) / 1e3,
                median(m.gwall) / 1e3, vmin(m.sum) / 1e3, m.gemv_ns / 1e3, m.other_ns / 1e3);
  std::printf("floor: %.1f us of weight reads at 585 GB/s\n", wbytes / 585e3);
  std::printf("\nGEMV kernel time per step by shape (best eager run, us):\n| shape | count |");
  for (Mode& m : modes) std::printf(" %s |", m.name);
  std::printf("\n|---|---|---|---|---|\n");
  std::map<std::string, int> count;
  for (const bp::Task& t : p.tasks())
    if (t.op == static_cast<uint32_t>(bp::Op::Gemv)) {
      char key[32];
      std::snprintf(key, sizeof key, "%dx%d", t.K, t.N);
      ++count[key];
    }
  for (auto& [k, n] : count) {
    std::printf("| %s | %d |", k.c_str(), n);
    for (Mode& m : modes) std::printf(" %.1f (%.2f each) |", m.gemv_by_shape[k] / 1e3, m.gemv_by_shape[k] / 1e3 / n);
    std::printf("\n");
  }
  return 0;
}

// Host only (no device is opened): finalize the chain program and print its tasks, to check tile
// choice and deferred-input binding without a GPU.
int cmd_plan(int M, int layers, int nwg, int fused, bool defer, int show, int wgs) {
  Chain c;
  c.M = M;
  c.layers = layers;
  c.fused = fused;
  c.defer = defer;
  c.layout();
  c.act_d = reinterpret_cast<char*>(uintptr_t(1) << 40);  // fake device addresses, never dereferenced
  c.par_d = reinterpret_cast<char*>(uintptr_t(1) << 41);
  bp::Program p(M);
  c.build(p);
  p.set_xmx(xmx_env());
  p.set_dataflow(fused == 2);
  p.finalize(nwg, size_t(4) << 20, wgs);
  int deferred = 0, bound = 0;
  for (size_t i = 0; i < p.num_tasks(); ++i) {
    const bp::Task& t = p.tasks()[i];
    deferred += (t.flags & bp::kTaskDefer) && t.K / t.bk > 1;
    bound += (t.x.parts > 1) + (t.y.parts > 1);
    if (static_cast<int>(i) < show) {
      std::printf("  %s\n", p.describe_task(static_cast<int>(i)).c_str());
      if (p.dataflow()) {  // waits of the first and last tile
        size_t first = 0;
        for (size_t j = 0; j < i; ++j) first += p.tasks()[j].ntiles;
        std::printf("      tile 0 waits:%s\n", p.describe_waits(first).c_str());
        if (t.ntiles > 1) std::printf("      tile %u waits:%s\n", t.ntiles - 1, p.describe_waits(first + t.ntiles - 1).c_str());
      }
    }
  }
  std::printf("M=%d %d layers nwg %d x %d lanes%s%s: %zu tasks, %zu wait entries, %zu items, %d deferred GEMVs, %d inputs bound to partials, "
              "plan %zu B, state %zu B, scratch %zu B\n",
              M, layers, nwg, wgs, fused == 2 ? " dataflow" : fused ? " fused" : "", defer ? " defer" : "", p.num_tasks(),
              p.num_wait_entries(), p.num_items(), deferred, bound,
              p.plan_bytes(), p.state_bytes(), p.scratch_bytes());
  return 0;
}

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "info";
  auto arg = [&](int i, int def) { return argc > i ? std::atoi(argv[i]) : def; };
  if (cmd == "plan") {
    try {
      return cmd_plan(arg(2, 1), arg(3, 40), arg(4, 128), arg(5, 0), arg(6, 0) != 0, arg(7, 40), arg(8, 128));
    } catch (const std::exception& e) {
      std::printf("exception: %s\n", e.what());
      return 5;
    }
  }
  try {
    Gpu g;
    if (cmd != "info") warmup(g.q);
    if (cmd == "info") return cmd_info(g);
    if (cmd == "spin") return cmd_spin(g);
    if (cmd == "resident") return cmd_resident(g, arg(2, 0));
    if (cmd == "micro") return cmd_micro(g);
    if (cmd == "tune") return cmd_tune(g, arg(2, 1), arg(3, 5), arg(4, 0), arg(5, 0) != 0, arg(6, 128));
    if (cmd == "chain")
      return cmd_chain(g, arg(2, 1), arg(3, 40), arg(4, 20), arg(5, 0), false, arg(6, 0), arg(7, 0) != 0, arg(8, 128));
    if (cmd == "smallchain") return cmd_smallchain(g, arg(2, 1), arg(3, 40), arg(4, 10), arg(5, 0));
    if (cmd == "stats")
      return cmd_chain(g, arg(2, 1), arg(3, 40), arg(4, 5), arg(5, 0), true, arg(6, 0), arg(7, 0) != 0, arg(8, 128));
    std::printf("unknown command %s\n", cmd.c_str());
    return 1;
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    return 5;
  }
}

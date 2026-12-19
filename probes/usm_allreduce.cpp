// SPDX-License-Identifier: Apache-2.0
// probes/usm_allreduce.cpp: can ONE process drive both B70s and all-reduce through host USM?
//
// Hypothesis: with one sycl::context spanning both devices, a plain host USM allocation
// (sycl::malloc_host -> zeMemAllocHost) is readable and writable by kernels on both cards,
// so a one-shot all-reduce needs no IPC, no /dev/shm import and no oneCCL.
//
// Modes:
//   --mode usm      (default) kernels exchange through host USM, one flag per work-group:
//     flag-u32 atomic    4 B per lane slot stores, flag via sycl::atomic_ref system-scope
//                        release store / acquire load (as SYCL spells it)
//     flag-v16 atomic    same with 16 B per lane (sycl::vec<uint32_t,4>) slot stores/loads
//     flag-v16 gpufence  flag via plain volatile store/load + sycl::atomic_fence(system)
//     flag-v16 sysfence  flag via plain volatile store/load + inline vISA sysrel/sysacq fences
//     ll-v16 gpufence    NCCL LL protocol: every 8 B word = bf16 pair | seq << 32, no flags,
//     ll-v16 sysfence    no atomics; fences as above
//   --mode staging  device memory + queue.memcpy with cross-queue event dependencies:
//     staging d2d        memcpy straight into the peer card's receive buffer, then add kernel
//     staging d2h2d      memcpy to a host USM stage, peer memcpys it to its card, add kernel
//   --mode all      both
//
// Why both fence kinds: IGC (DPC++ 2026.1, bmg-g31) lowers memory_scope::system fences to GPU
// scope (lsc fence.ugm.{none,invalidate}.gpu), and an acquire atomic_ref::load to an RMW
// atomic_or(0) on the host page. The sysfence variants emit lsc_fence ... sysrel / sysacq
// directly, so the run shows whether GPU scope is enough for host USM across two cards.
//
// Safety: every spin is bounded (--spin-log2, default 2^20 iterations, roughly 0.1-2 s).
// A timeout writes an error marker to host USM and the kernel exits. Timing runs in batches;
// after each batch both queues are drained and the marker is checked, so a broken variant
// costs at most one batch of timeouts. The host then resets the exchange area (both queues
// idle) and moves on; after 3 timed-out rows, or any exception, all spinning stops.
// Non-spinning preflight checks run first and gate the spinning variants; the atomic flag
// variants also need the preflight RMW-atomic test to pass. --no-atomics skips all atomics.
//
// Build: scripts/run.sh "icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs '-device bmg-g31' -O3 \
//          probes/usm_allreduce.cpp -o probes/usm_allreduce"
// Run (cards must be idle): CARDS=0,1 scripts/run.sh "probes/usm_allreduce --mode all"

#include <sycl/sycl.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace sycl;

namespace {

constexpr int CHUNK = 1024;            // bf16 elements per work-group (one flag each)
constexpr int MAX_N = 32768;           // 64 KiB of bf16
constexpr int MAX_WG = MAX_N / CHUNK;  // 32
constexpr int LINE = 16;               // uint32 per 64-byte line
constexpr int SIZES_BYTES[] = {2048, 8192, 32768, 65536};
constexpr int BATCH = 250;             // timing calls between drain + error checks

// One exchange area per rank, all inside a single host USM allocation.
struct HostRank {
  alignas(64) uint16_t data[2][MAX_N];        // two parities so a rank may run one call ahead
  alignas(64) uint32_t flags[MAX_WG * LINE];  // one flag per work-group, one cache line each
  alignas(64) uint64_t ll[2][MAX_N / 2];      // LL words, two parities
};
struct HostShared {
  HostRank rank[2];
  alignas(64) uint32_t error[2][LINE];        // [r][0] = wg+1 of a timed-out group, [r][1] = seq
  alignas(64) uint32_t scratch[2][1024];      // preflight
  alignas(64) uint32_t atom[2][LINE];         // preflight RMW atomic test
};

// ---- bf16 helpers (storage is uint16_t; usable on host and device) ----
inline float bf2f(uint32_t b) { return sycl::bit_cast<float>(b << 16); }
inline uint32_t f2bf(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;  // quiet NaN
  u += 0x7fffu + ((u >> 16) & 1u);                                // round to nearest even
  return u >> 16;
}
inline uint32_t add_pair(uint32_t a, uint32_t b) {
  uint32_t lo = f2bf(bf2f(a & 0xffffu) + bf2f(b & 0xffffu));
  uint32_t hi = f2bf(bf2f(a >> 16) + bf2f(b >> 16));
  return lo | (hi << 16);
}

template <typename T>
using sys_atomic = atomic_ref<T, memory_order::relaxed, memory_scope::system,
                              access::address_space::global_space>;

// SYS=false: SYCL system-scope fence (lowered to GPU scope by IGC on bmg-g31).
// SYS=true : explicit LSC system-scope fences via inline vISA.
template <bool SYS>
inline void fence_rel() {
  if constexpr (SYS) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__ volatile("lsc_fence.ugm.none.sysrel" ::: "memory");
#endif
  } else {
    atomic_fence(memory_order::release, memory_scope::system);
  }
}
template <bool SYS>
inline void fence_acq() {
  if constexpr (SYS) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__ volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#endif
  } else {
    atomic_fence(memory_order::acquire, memory_scope::system);
  }
}

enum Variant {
  FLAG_U32_ATOMIC,
  FLAG_V16_ATOMIC,
  FLAG_V16_GPUFENCE,
  FLAG_V16_SYSFENCE,
  LL_GPUFENCE,
  LL_SYSFENCE,
  STG_D2D,
  STG_D2H2D
};
const char* variant_name(Variant v) {
  switch (v) {
    case FLAG_U32_ATOMIC: return "flag-u32 atomic";
    case FLAG_V16_ATOMIC: return "flag-v16 atomic";
    case FLAG_V16_GPUFENCE: return "flag-v16 gpufence";
    case FLAG_V16_SYSFENCE: return "flag-v16 sysfence";
    case LL_GPUFENCE: return "ll-v16 gpufence";
    case LL_SYSFENCE: return "ll-v16 sysfence";
    case STG_D2D: return "staging d2d";
    case STG_D2H2D: return "staging d2h2d";
  }
  return "?";
}
bool is_spinning(Variant v) { return v <= LL_SYSFENCE; }

struct Probe {
  std::vector<device> devs;
  context ctx;
  queue q[2];
  HostShared* hs = nullptr;
  uint16_t* in[2]{};
  uint16_t* out[2]{};
  uint16_t* recv[2][2]{};   // staging: [rank][parity] on device rank
  uint16_t* tmp[2]{};       // staging: on device rank
  uint16_t* stage[2][2]{};  // staging: host USM [rank][parity]
  uint32_t seq = 0;         // global, monotonically increasing; 0 never used in flight
  uint32_t spin_max = 1u << 20;
};

// ---- one-shot all-reduce through host USM with per-work-group flags ----
// W = uint32 (bf16 pairs) per lane: 1 -> 4 B accesses, 4 -> 16 B accesses.
template <int W, bool ATOMIC, bool SYS>
event launch_flag(Probe& P, int r, int n, uint32_t seq) {
  using V = sycl::vec<uint32_t, W>;
  constexpr int lanes = CHUNK / (2 * W);
  const int groups = (n + CHUNK - 1) / CHUNK;
  HostShared* hs = P.hs;
  const uint16_t* in = P.in[r];
  uint16_t* out = P.out[r];
  const uint32_t spin_max = P.spin_max;
  return P.q[r].parallel_for(nd_range<1>(groups * lanes, lanes), [=](nd_item<1> it) {
    auto g = it.get_group();
    const int wg = it.get_group(0);
    const int lane = it.get_local_id(0);
    const int p = seq & 1;
    const int base = wg * CHUNK + lane * 2 * W;
    const bool active = base < n;  // n is a multiple of 2W
    HostRank& me = hs->rank[r];
    HostRank& peer = hs->rank[1 - r];
    uint32_t* my_flag = &me.flags[wg * LINE];
    uint32_t* peer_flag = &peer.flags[wg * LINE];

    V x{};
    if (active) {
      x = *reinterpret_cast<const V*>(in + base);
      *reinterpret_cast<V*>(&me.data[p][base]) = x;
    }
    // Every lane (EU thread) fences its own slot stores, then the group meets, then lane 0
    // raises the flag.
    fence_rel<SYS>();
    group_barrier(g, memory_scope::system);
    uint32_t ok = 1;
    if (lane == 0) {
      if constexpr (ATOMIC) {
        sys_atomic<uint32_t>(*my_flag).store(seq, memory_order::release);
      } else {
        fence_rel<SYS>();
        *reinterpret_cast<volatile uint32_t*>(my_flag) = seq;
        fence_rel<SYS>();  // push the flag out now rather than at kernel end
      }
      uint32_t spins = 0;
      for (;;) {
        uint32_t f;
        if constexpr (ATOMIC) {
          f = sys_atomic<uint32_t>(*peer_flag).load(memory_order::acquire);
        } else {
          fence_acq<SYS>();
          f = *reinterpret_cast<volatile uint32_t*>(peer_flag);
        }
        // >= seq (wrap-safe): the peer may already have published seq+1 for its next call.
        if (static_cast<int32_t>(f - seq) >= 0) break;
        if (++spins >= spin_max) {
          ok = 0;
          break;
        }
      }
      if (!ok) {
        volatile uint32_t* e = hs->error[r];
        e[1] = seq;
        e[0] = wg + 1;
      }
    }
    group_barrier(g, memory_scope::system);
    ok = group_broadcast(g, ok, 0);
    if (ok && active) {
      fence_acq<SYS>();
      V y = *reinterpret_cast<const V*>(&peer.data[p][base]);
      V s;
      for (int i = 0; i < W; ++i) s[i] = add_pair(x[i], y[i]);
      *reinterpret_cast<V*>(out + base) = s;
    }
  });
}

// ---- LL protocol: data and seq travel together in each aligned 8-byte word ----
template <bool SYS>
event launch_ll(Probe& P, int r, int n, uint32_t seq) {
  using U2 = sycl::vec<uint32_t, 2>;  // 4 bf16
  using L2 = sycl::vec<uint64_t, 2>;  // 16 B per lane
  constexpr int lanes = CHUNK / 4;
  const int groups = (n + CHUNK - 1) / CHUNK;
  HostShared* hs = P.hs;
  const uint16_t* in = P.in[r];
  uint16_t* out = P.out[r];
  const uint32_t spin_max = P.spin_max;
  return P.q[r].parallel_for(nd_range<1>(groups * lanes, lanes), [=](nd_item<1> it) {
    const int lane = it.get_local_id(0);
    const int wg = it.get_group(0);
    const int base = wg * CHUNK + lane * 4;
    if (base >= n) return;  // no barriers in this kernel, early exit is fine
    const int p = seq & 1;
    const uint64_t tag = static_cast<uint64_t>(seq) << 32;
    U2 x = *reinterpret_cast<const U2*>(in + base);
    L2 w;
    w[0] = tag | x[0];
    w[1] = tag | x[1];
    *reinterpret_cast<L2*>(&hs->rank[r].ll[p][base / 2]) = w;
    fence_rel<SYS>();
    const L2* src = reinterpret_cast<const L2*>(&hs->rank[1 - r].ll[p][base / 2]);
    L2 y;
    uint32_t spins = 0;
    bool ok = true;
    for (;;) {
      fence_acq<SYS>();
      y = *src;
      // Equality: the peer cannot reuse this parity before we publish seq+1.
      // Non-short-circuit & keeps this one 16 B load instead of two dependent 8 B loads.
      if (int(static_cast<uint32_t>(y[0] >> 32) == seq) & int(static_cast<uint32_t>(y[1] >> 32) == seq)) break;
      if (++spins >= spin_max) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      volatile uint32_t* e = hs->error[r];
      e[1] = seq;
      e[0] = wg + 1;
      return;
    }
    U2 s;
    s[0] = add_pair(x[0], static_cast<uint32_t>(y[0]));
    s[1] = add_pair(x[1], static_cast<uint32_t>(y[1]));
    *reinterpret_cast<U2*>(out + base) = s;
  });
}

event launch_usm(Probe& P, Variant v, int r, int n, uint32_t seq) {
  switch (v) {
    case FLAG_U32_ATOMIC: return launch_flag<1, true, false>(P, r, n, seq);
    case FLAG_V16_ATOMIC: return launch_flag<4, true, false>(P, r, n, seq);
    case FLAG_V16_GPUFENCE: return launch_flag<4, false, false>(P, r, n, seq);
    case FLAG_V16_SYSFENCE: return launch_flag<4, false, true>(P, r, n, seq);
    case LL_GPUFENCE: return launch_ll<false>(P, r, n, seq);
    default: return launch_ll<true>(P, r, n, seq);
  }
}

event launch_add(queue& q, const uint16_t* a, const uint16_t* b, uint16_t* out, int n,
                 const std::vector<event>& deps) {
  return q.submit([&](handler& h) {
    h.depends_on(deps);
    h.parallel_for(range<1>(n / 2), [=](id<1> i) {
      reinterpret_cast<uint32_t*>(out)[i] = add_pair(reinterpret_cast<const uint32_t*>(a)[i],
                                                     reinterpret_cast<const uint32_t*>(b)[i]);
    });
  });
}

// ---- staging: device memory + memcpy, cross-queue event dependencies ----
// Keeps the events of the last two calls so a parity buffer is rewritten only after the
// peer finished reading it two calls earlier.
struct StagingState {
  event reader[2][2];  // [rank][parity]: last op of rank that read the parity buffer
  bool have[2] = {false, false};
};

void submit_staging(Probe& P, Variant v, StagingState& S, int n, uint32_t seq, event first[2],
                    event last[2]) {
  const int p = seq & 1;
  const size_t bytes = static_cast<size_t>(n) * 2;
  event c1[2], add[2];
  if (v == STG_D2D) {
    for (int r = 0; r < 2; ++r) {
      std::vector<event> deps;
      if (S.have[p]) deps.push_back(S.reader[1 - r][p]);  // peer's add that read recv[peer][p]
      c1[r] = P.q[r].memcpy(P.recv[1 - r][p], P.in[r], bytes, deps);
    }
    for (int r = 0; r < 2; ++r) {
      add[r] = launch_add(P.q[r], P.in[r], P.recv[r][p], P.out[r], n, {c1[1 - r]});
      S.reader[r][p] = add[r];
    }
  } else {  // STG_D2H2D
    event c2[2];
    for (int r = 0; r < 2; ++r) {
      std::vector<event> deps;
      if (S.have[p]) deps.push_back(S.reader[1 - r][p]);  // peer's memcpy that read stage[r][p]
      c1[r] = P.q[r].memcpy(P.stage[r][p], P.in[r], bytes, deps);
    }
    for (int r = 0; r < 2; ++r) {
      c2[r] = P.q[r].memcpy(P.tmp[r], P.stage[1 - r][p], bytes, std::vector<event>{c1[1 - r]});
      S.reader[r][p] = c2[r];
    }
    for (int r = 0; r < 2; ++r) add[r] = launch_add(P.q[r], P.in[r], P.tmp[r], P.out[r], n, {});
  }
  S.have[p] = true;
  for (int r = 0; r < 2; ++r) {
    first[r] = c1[r];
    last[r] = add[r];
  }
}

// ---- host side ----
uint16_t rand_bf16(std::mt19937& rng) {
  std::uniform_real_distribution<float> d(-4.0f, 4.0f);
  return static_cast<uint16_t>(f2bf(d(rng)));
}

bool error_set(const Probe& P) {
  return __atomic_load_n(&P.hs->error[0][0], __ATOMIC_ACQUIRE) ||
         __atomic_load_n(&P.hs->error[1][0], __ATOMIC_ACQUIRE);
}

// Call only with both queues idle.
bool report_and_reset(Probe& P, const char* where) {
  bool bad = false;
  for (int r = 0; r < 2; ++r) {
    uint32_t e = __atomic_load_n(&P.hs->error[r][0], __ATOMIC_ACQUIRE);
    if (e) {
      std::printf("  !! rank %d SPIN TIMEOUT in %s: work-group %u, seq %u (bound %u spins)\n", r, where,
                  e - 1, P.hs->error[r][1], P.spin_max);
      bad = true;
    }
  }
  if (bad) {  // nothing runs on either card now: clear all exchange state
    for (int r = 0; r < 2; ++r) {
      std::memset(P.hs->rank[r].flags, 0, sizeof(P.hs->rank[r].flags));
      std::memset(P.hs->rank[r].ll, 0, sizeof(P.hs->rank[r].ll));
    }
    std::memset(P.hs->error, 0, sizeof(P.hs->error));
  }
  return bad;
}

double dev_us(const event& a, const event& b) {
  auto s = a.get_profiling_info<info::event_profiling::command_start>();
  auto e = b.get_profiling_info<info::event_profiling::command_end>();
  return (e - s) * 1e-3;
}

struct Row {
  Variant v;
  int bytes;
  std::string check;
  double wall_us = -1, dev0_us = -1, dev1_us = -1;
};

// Fresh random inputs, poisoned outputs, one all-reduce, compare with the CPU sum. x3.
std::string correctness(Probe& P, Variant v, int n, std::mt19937& rng, StagingState& S) {
  std::vector<uint16_t> a(n), b(n), ref(n), o0(n), o1(n);
  for (int rep = 0; rep < 3; ++rep) {
    for (int i = 0; i < n; ++i) {
      a[i] = rand_bf16(rng);
      b[i] = rand_bf16(rng);
      ref[i] = static_cast<uint16_t>(f2bf(bf2f(a[i]) + bf2f(b[i])));
    }
    P.q[0].memcpy(P.in[0], a.data(), n * 2);
    P.q[1].memcpy(P.in[1], b.data(), n * 2);
    P.q[0].memset(P.out[0], 0xff, n * 2);
    P.q[1].memset(P.out[1], 0xff, n * 2);
    P.q[0].wait_and_throw();
    P.q[1].wait_and_throw();
    uint32_t seq = ++P.seq;
    if (is_spinning(v)) {
      launch_usm(P, v, 0, n, seq);
      launch_usm(P, v, 1, n, seq);
    } else {
      event f[2], l[2];
      submit_staging(P, v, S, n, seq, f, l);
    }
    P.q[0].wait_and_throw();
    P.q[1].wait_and_throw();
    if (report_and_reset(P, "correctness")) return "TIMEOUT";
    P.q[0].memcpy(o0.data(), P.out[0], n * 2).wait();
    P.q[1].memcpy(o1.data(), P.out[1], n * 2).wait();
    int bad = 0, first = -1;
    for (int i = 0; i < n; ++i)
      if (o0[i] != ref[i] || o1[i] != ref[i]) {
        if (first < 0) first = i;
        ++bad;
      }
    if (bad) {
      std::printf("  !! %s n=%d rep %d: %d mismatches, first at %d: ref %04x r0 %04x r1 %04x\n",
                  variant_name(v), n, rep, bad, first, ref[first], o0[first], o1[first]);
      return "FAIL";
    }
  }
  return "ok";
}

// Returns false on a spin timeout.
bool timing(Probe& P, Variant v, int n, int iters, Row& row, StagingState& S) {
  const int warm = 50;
  if (is_spinning(v)) {
    for (int i = 0; i < warm; ++i) {
      uint32_t seq = ++P.seq;
      launch_usm(P, v, 0, n, seq);
      launch_usm(P, v, 1, n, seq);
    }
    P.q[0].wait_and_throw();
    P.q[1].wait_and_throw();
    if (report_and_reset(P, "warm-up")) return false;

    // One submitting thread per queue so host launch cost overlaps. Every BATCH calls both
    // threads drain their queue, meet, and stop together if any kernel timed out.
    const uint32_t seq0 = P.seq;
    double dev_sum[2] = {0, 0};
    int done = 0;
    std::atomic<int> calls_done{0};
    std::barrier start(3), sync(2);
    auto worker = [&](int r) {
      start.arrive_and_wait();
      for (int b0 = 0; b0 < iters; b0 += BATCH) {
        const int b1 = std::min(iters, b0 + BATCH);
        event first, last;
        for (int i = b0; i < b1; ++i) {
          event e = launch_usm(P, v, r, n, seq0 + 1 + i);
          if (i == b0) first = e;
          last = e;
        }
        P.q[r].wait_and_throw();
        dev_sum[r] += dev_us(first, last);
        sync.arrive_and_wait();       // both queues idle now
        const bool stop = error_set(P);
        if (r == 0) calls_done = b1;
        sync.arrive_and_wait();       // same decision on both threads
        if (stop) break;
      }
    };
    std::thread t0(worker, 0), t1(worker, 1);
    start.arrive_and_wait();
    auto t_start = std::chrono::steady_clock::now();
    t0.join();
    t1.join();
    auto t_end = std::chrono::steady_clock::now();
    done = calls_done;
    P.seq = seq0 + done;
    if (report_and_reset(P, "timing")) return false;
    row.wall_us = std::chrono::duration<double, std::micro>(t_end - t_start).count() / done;
    row.dev0_us = dev_sum[0] / done;
    row.dev1_us = dev_sum[1] / done;
  } else {
    event f[2], l[2], first[2];
    for (int i = 0; i < warm; ++i) submit_staging(P, v, S, n, ++P.seq, f, l);
    P.q[0].wait_and_throw();
    P.q[1].wait_and_throw();
    auto t_start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      submit_staging(P, v, S, n, ++P.seq, f, l);
      if (i == 0) first[0] = f[0], first[1] = f[1];
    }
    P.q[0].wait_and_throw();
    P.q[1].wait_and_throw();
    auto t_end = std::chrono::steady_clock::now();
    row.wall_us = std::chrono::duration<double, std::micro>(t_end - t_start).count() / iters;
    row.dev0_us = dev_us(first[0], l[0]) / iters;
    row.dev1_us = dev_us(first[1], l[1]) / iters;
  }
  return true;
}

// Non-spinning checks that host USM in the shared context works from each card.
// Returns {plain access ok, RMW atomics ok}.
std::pair<bool, bool> preflight(Probe& P, bool test_atomics) {
  bool all_ok = true, atom_ok = test_atomics;
  constexpr int M = 1024;
  uint32_t* dbuf[2];
  for (int r = 0; r < 2; ++r) dbuf[r] = malloc_device<uint32_t>(M, P.devs[r], P.ctx);

  // 1. device r writes host USM, host reads.
  for (int r = 0; r < 2; ++r) {
    std::memset(P.hs->scratch[r], 0, sizeof(P.hs->scratch[r]));
    uint32_t* s = P.hs->scratch[r];
    const uint32_t tag = 0xA5000000u | (r << 16);
    P.q[r].parallel_for(range<1>(M), [=](id<1> i) { s[i] = tag | static_cast<uint32_t>(i); }).wait_and_throw();
    int bad = 0;
    for (int i = 0; i < M; ++i) bad += s[i] != (tag | i);
    std::printf("  preflight dev%d writes host USM, host reads : %s\n", r, bad ? "FAIL" : "ok");
    all_ok &= !bad;
  }
  // 2. host writes, device r reads.
  for (int r = 0; r < 2; ++r) {
    uint32_t* s = P.hs->scratch[r];
    for (int i = 0; i < M; ++i) s[i] = 0x5A000000u | (r << 16) | i;
    uint32_t* d = dbuf[r];
    P.q[r].parallel_for(range<1>(M), [=](id<1> i) { d[i] = s[i]; }).wait_and_throw();
    std::vector<uint32_t> h(M);
    P.q[r].memcpy(h.data(), d, M * 4).wait();
    int bad = 0;
    for (int i = 0; i < M; ++i) bad += h[i] != (0x5A000000u | (r << 16) | i);
    std::printf("  preflight host writes host USM, dev%d reads : %s\n", r, bad ? "FAIL" : "ok");
    all_ok &= !bad;
  }
  // 3. device w writes, device (1-w) reads, sequenced by the host.
  for (int w = 0; w < 2; ++w) {
    const int rd = 1 - w;
    uint32_t* s = P.hs->scratch[0];
    const uint32_t tag = 0xC3000000u | (w << 16);
    P.q[w].parallel_for(range<1>(M), [=](id<1> i) { s[i] = tag | static_cast<uint32_t>(i); }).wait_and_throw();
    uint32_t* d = dbuf[rd];
    P.q[rd].parallel_for(range<1>(M), [=](id<1> i) { d[i] = s[i]; }).wait_and_throw();
    std::vector<uint32_t> h(M);
    P.q[rd].memcpy(h.data(), d, M * 4).wait();
    int bad = 0;
    for (int i = 0; i < M; ++i) bad += h[i] != (tag | i);
    std::printf("  preflight dev%d writes, dev%d reads host USM  : %s\n", w, rd, bad ? "FAIL" : "ok");
    all_ok &= !bad;
  }
  // 4. system-scope RMW atomics on host USM. Over PCIe this needs AtomicOps routing to
  //    the root complex; the atomic flag variants (whose acquire load IGC turns into
  //    atomic_or 0) only run if this passes.
  if (test_atomics) {
    for (int r = 0; r < 2; ++r) {
      uint32_t* a = &P.hs->atom[r][0];
      *a = 0;
      P.q[r].parallel_for(range<1>(M), [=](id<1>) {
        sys_atomic<uint32_t>(*a).fetch_add(1u, memory_order::relaxed);
      }).wait_and_throw();
      const bool ok = *a == static_cast<uint32_t>(M);
      std::printf("  preflight dev%d fetch_add x%d on host USM -> %u : %s\n", r, M, *a,
                  ok ? "ok" : "FAIL (RMW atomics on host USM broken)");
      atom_ok &= ok;
    }
  }
  for (int r = 0; r < 2; ++r) free(dbuf[r], P.ctx);
  return {all_ok, atom_ok};
}

void usage(const char* argv0) {
  std::printf("usage: %s [--mode usm|staging|all] [--iters N] [--spin-log2 K] [--no-atomics]\n", argv0);
}

std::string fmt(double x) {
  char b[32];
  if (x < 0) std::snprintf(b, sizeof b, "-");
  else std::snprintf(b, sizeof b, "%.2f", x);
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "usm";
  int iters = 2000;
  int spin_log2 = 20;
  bool atomics = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--spin-log2" && i + 1 < argc) spin_log2 = std::atoi(argv[++i]);
    else if (a == "--no-atomics") atomics = false;
    else {
      usage(argv[0]);
      return 2;
    }
  }
  if ((mode != "usm" && mode != "staging" && mode != "all") || iters < 1 || spin_log2 < 4 ||
      spin_log2 > 30) {
    usage(argv[0]);
    return 2;
  }

  Probe P;
  P.spin_max = 1u << spin_log2;

  // 1. Enumerate GPUs and build one context spanning both.
  auto gpus = device::get_devices(info::device_type::gpu);
  std::printf("GPUs visible: %zu\n", gpus.size());
  for (size_t i = 0; i < gpus.size(); ++i)
    std::printf("  [%zu] %s | backend %s | driver %s\n", i, gpus[i].get_info<info::device::name>().c_str(),
                gpus[i].get_backend() == backend::ext_oneapi_level_zero ? "level_zero" : "other",
                gpus[i].get_info<info::device::driver_version>().c_str());
  if (gpus.size() < 2) {
    std::printf("need 2 GPUs (ONEAPI_DEVICE_SELECTOR=level_zero:0,1; CARDS=0,1 for scripts/run.sh)\n");
    return 1;
  }
  P.devs = {gpus[0], gpus[1]};
  if (P.devs[0].get_platform() != P.devs[1].get_platform())
    std::printf("WARNING: the two GPUs are on different platforms; a shared context will fail\n");
  try {
    P.ctx = context(P.devs);
  } catch (const sycl::exception& e) {
    std::printf("multi-device context: FAILED (%s)\n", e.what());
    return 1;
  }
  std::printf("multi-device context: OK, %zu devices\n", P.ctx.get_devices().size());
  for (int r = 0; r < 2; ++r) {
    device& d = P.devs[r];
    device& o = P.devs[1 - r];
    std::printf("  dev%d aspects: usm_host=%d usm_atomic_host=%d usm_system=%d | peer access=%d peer atomics=%d\n", r,
                d.has(aspect::usm_host_allocations), d.has(aspect::usm_atomic_host_allocations),
                d.has(aspect::usm_system_allocations),
                d.ext_oneapi_can_access_peer(o, ext::oneapi::peer_access::access_supported),
                d.ext_oneapi_can_access_peer(o, ext::oneapi::peer_access::atomics_supported));
  }
  property_list qprops{property::queue::in_order(), property::queue::enable_profiling()};
  for (int r = 0; r < 2; ++r) P.q[r] = queue(P.ctx, P.devs[r], qprops);

  // 2. Allocations.
  P.hs = static_cast<HostShared*>(aligned_alloc_host(4096, sizeof(HostShared), P.ctx));
  if (!P.hs) {
    std::printf("malloc_host in the shared context: FAILED\n");
    return 1;
  }
  std::memset(P.hs, 0, sizeof(HostShared));
  std::printf("host USM: %zu bytes at %p (one allocation, both ranks' slots)\n", sizeof(HostShared),
              static_cast<void*>(P.hs));
  for (int r = 0; r < 2; ++r) {
    P.in[r] = malloc_device<uint16_t>(MAX_N, P.devs[r], P.ctx);
    P.out[r] = malloc_device<uint16_t>(MAX_N, P.devs[r], P.ctx);
    P.tmp[r] = malloc_device<uint16_t>(MAX_N, P.devs[r], P.ctx);
    for (int p = 0; p < 2; ++p) {
      P.recv[r][p] = malloc_device<uint16_t>(MAX_N, P.devs[r], P.ctx);
      P.stage[r][p] = static_cast<uint16_t*>(aligned_alloc_host(4096, MAX_N * 2, P.ctx));
    }
  }

  std::printf("\npreflight (no spinning):\n");
  bool pre_ok = false, atom_ok = false;
  try {
    std::tie(pre_ok, atom_ok) = preflight(P, atomics);
  } catch (const sycl::exception& e) {
    std::printf("  preflight threw: %s\n", e.what());
  }

  std::vector<Variant> variants;
  if (mode == "usm" || mode == "all") {
    if (!pre_ok) {
      std::printf("preflight failed: skipping all spinning host USM variants\n");
    } else {
      if (atom_ok) variants.insert(variants.end(), {FLAG_U32_ATOMIC, FLAG_V16_ATOMIC});
      else std::printf("skipping the atomic flag variants (%s)\n", atomics ? "RMW preflight failed" : "--no-atomics");
      variants.insert(variants.end(), {FLAG_V16_GPUFENCE, FLAG_V16_SYSFENCE, LL_GPUFENCE, LL_SYSFENCE});
    }
  }
  if (mode == "staging" || mode == "all") variants.insert(variants.end(), {STG_D2D, STG_D2H2D});

  std::printf("\nrunning: %d iterations per size (batches of %d), spin bound 2^%d\n", iters, BATCH, spin_log2);
  std::mt19937 rng(1234);
  std::vector<Row> rows;
  int timeouts = 0;
  bool stop_spinning = false;
  for (Variant v : variants) {
    const bool spins = is_spinning(v);
    StagingState S;
    bool variant_dead = false;
    for (int bytes : SIZES_BYTES) {
      Row row{v, bytes, "skipped", -1, -1, -1};
      if (variant_dead || (spins && stop_spinning)) {
        rows.push_back(row);
        continue;
      }
      const int n = bytes / 2;
      try {
        row.check = correctness(P, v, n, rng, S);
        if (row.check != "TIMEOUT" && !timing(P, v, n, iters, row, S)) row.check += "/TIMEOUT";
      } catch (const sycl::exception& e) {
        std::printf("  !! %s %d B threw: %s\n", variant_name(v), bytes, e.what());
        row.check = "EXCEPTION";
        variant_dead = true;
        if (spins) stop_spinning = true;  // state unknown: never spin again in this run
      }
      if (row.check.find("TIMEOUT") != std::string::npos) {
        variant_dead = true;  // remaining sizes of this variant are skipped
        if (++timeouts >= 3) stop_spinning = true;
      }
      std::printf("  %-18s %6d B  %-9s wall %8s us  dev0 %8s us  dev1 %8s us\n", variant_name(v), bytes,
                  row.check.c_str(), fmt(row.wall_us).c_str(), fmt(row.dev0_us).c_str(), fmt(row.dev1_us).c_str());
      std::fflush(stdout);
      rows.push_back(row);
    }
  }

  std::printf("\n=== summary: mean per all-reduce, 2 ranks, bf16 ===\n");
  std::printf("%-18s %8s %-12s %10s %10s %10s\n", "variant", "bytes", "check", "wall_us", "dev0_us", "dev1_us");
  for (const Row& r : rows)
    std::printf("%-18s %8d %-12s %10s %10s %10s\n", variant_name(r.v), r.bytes, r.check.c_str(),
                fmt(r.wall_us).c_str(), fmt(r.dev0_us).c_str(), fmt(r.dev1_us).c_str());
  std::printf(
      "wall = host clock over back-to-back calls (usm: one submit thread per queue, drained every %d calls).\n"
      "devN = sum over batches of (last end - first start) / calls, from queue profiling; includes launch gaps.\n"
      "check: ok = 3 fresh-data calls bit-exact vs CPU on both ranks; TIMEOUT = bounded spin gave up.\n"
      "reference: oneCCL ~52 us floor; two-process /dev/shm LL ~29 us at 64 KiB.\n",
      BATCH);

  for (int r = 0; r < 2; ++r) {
    free(P.in[r], P.ctx);
    free(P.out[r], P.ctx);
    free(P.tmp[r], P.ctx);
    for (int p = 0; p < 2; ++p) {
      free(P.recv[r][p], P.ctx);
      free(P.stage[r][p], P.ctx);
    }
  }
  free(P.hs, P.ctx);
  return (timeouts || stop_spinning) ? 3 : 0;
}

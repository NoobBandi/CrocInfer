// SPDX-License-Identifier: Apache-2.0
// Persistent megakernel runtime: see include/crocinfer/persistent.h for the model.
//
// Synchronisation recipe (Xe2, device memory only):
//   producer: every lane `atomic_fence(release, device)` after its global stores, work-group
//             barrier, then lane 0 bumps the counter (device-scope atomic RMW, release);
//   consumer: lane 0 spins on relaxed device-scope loads of the counter, then every lane issues
//             `atomic_fence(acquire, device)` after a work-group broadcast/barrier (the L1 is not
//             coherent across Xe-cores, so the fence must invalidate it before activations are
//             read).
// Weights are read only, so a GEMV tile issues its first weight loads *before* waiting for its
// inputs: the DRAM latency of the next tile overlaps the dependency wait.

#include "crocinfer/persistent.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace crocinfer::persistent {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;

template <typename T>
using dev_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

// Same-address atomics serialise in L2 at ~10 ns each, so a 256-tile task signalling one counter
// costs ~2.5 us. A task therefore has kSub done sub-counters (unit u bumps u % kSub), each on its
// own line, and a waiter checks all of them with one 16-lane gather.
#ifndef CROCINFER_COUNTER_STRIDE
#define CROCINFER_COUNTER_STRIDE 64  // uint32 between counters: 256 B = one L2 line (64 B: 2x slower barriers)
#endif
constexpr int kLine = CROCINFER_COUNTER_STRIDE;
#ifndef CROCINFER_POLL_BACKOFF
#define CROCINFER_POLL_BACKOFF 8  // dependent SLM loads between two polls of a counter (0 = none)
#endif
constexpr int kSub = 16;  // = sub-group size

// ---- numerics (same tricks as moe_decode.cpp) --------------------------------------------------

// e4m3 byte pair (bits 0-7 and 8-15 of w) -> two fp16 bit patterns holding value * 2^-8.
inline uint32_t e4m3x2_to_half2_bits(uint32_t w) {
  return ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
}

// 16 e4m3 bytes -> 16 floats (times 2^-8); callers fold the 256 into their scale.
inline void decode16(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t w = v[i];
    auto lo = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w));
    auto hi = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w >> 16));
    f[4 * i + 0] = static_cast<float>(lo[0]);
    f[4 * i + 1] = static_cast<float>(lo[1]);
    f[4 * i + 2] = static_cast<float>(hi[0]);
    f[4 * i + 3] = static_cast<float>(hi[1]);
  }
}

inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }

inline uint32_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (finite inputs)
  return u >> 16;
}
inline uint32_t pack_bf16x2(float lo, float hi) { return float_to_bf16(lo) | (float_to_bf16(hi) << 16); }

inline const sycl::uint4& ld16(const void* p) { return *reinterpret_cast<const sycl::uint4*>(p); }
inline float round_bf16(float v) { return bf16_to_float(static_cast<uint16_t>(float_to_bf16(v))); }

// ---- deferred input norm: 1/rms weights of split-K slices ---------------------------------

// inv[g] = 1/rms of norm group g (< G <= 4) for token row m, column block b, from per-slice sums
// of x^2 ss[q][nb][M] (parts slices, parts / G per group, in order).
inline void normw_inv(const float* ss, int parts, int nb, int b, int M, int m, int G, int nd, float eps,
                      float* inv) {
  const int spg = parts / G;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float q2 = 0.f;
    if (g < G)
      for (int j = 0; j < spg; ++j) q2 += ss[(static_cast<size_t>(g * spg + j) * nb + b) * M + m];
    inv[g] = g < G ? sycl::rsqrt(q2 / static_cast<float>(nd) + eps) : 0.f;
  }
}
inline float pick4(const float* v, int g) { return g == 0 ? v[0] : g == 1 ? v[1] : g == 2 ? v[2] : v[3]; }

// sum over slices q in order of inv[group of q] * p[q * pstride] (explicit fma: every site that
// reduces such partials -- the fixup and the consumers' loads -- must round identically).
inline float normw_sum(const float* p, size_t pstride, int parts, int G, const float* inv) {
  const int spg = parts / G;
  float s = 0.f;
  for (int q = 0; q < parts; ++q) s = sycl::fma(pick4(inv, q / spg), p[q * pstride], s);
  return s;
}

// Element (m, col) of a task input. Partial slices are summed in slice order from 0, exactly as
// the split-K fixup does, so a deferred input is bit-identical to the stored output.
inline float op_load(const Operand& o, int m, int col) {
  const size_t i = static_cast<size_t>(m) * o.ld + col;
  if (o.parts > 1) {
    const float* p = static_cast<const float*>(o.ptr) + i;
    float s = 0.f;
    if (o.flags & kOpNormW) {
      float inv[4];
      normw_inv(o.ss, o.parts, o.pnb, (col + o.coff) / o.pbn, o.pm, m, o.groups, o.nd, o.eps, inv);
      s = normw_sum(p, o.pstride, o.parts, o.groups, inv);
    } else {
#pragma unroll 4
      for (uint32_t q = 0; q < o.parts; ++q) s += p[q * o.pstride];
    }
    return (o.flags & kOpRoundBf16) ? round_bf16(s) : s;
  }
  if (o.type == static_cast<uint32_t>(DType::F32)) return static_cast<const float*>(o.ptr)[i];
  return bf16_to_float(static_cast<const uint16_t*>(o.ptr)[i]);
}

// Elements (m, col .. col + 7) (col a multiple of 8, rows 16 B aligned) of a bf16-valued input
// (bf16, or partial slices of a bf16 producer), packed as bf16 pairs like the stored data.
inline sycl::uint4 op_load8_bf16(const Operand& o, int m, int col) {
  const size_t i = static_cast<size_t>(m) * o.ld + col;
  if (o.parts > 1) {
    const float* p = static_cast<const float*>(o.ptr) + i;
    sycl::float4 a(0.f), b(0.f);
    if (o.flags & kOpNormW) {
      float inv[4];
      normw_inv(o.ss, o.parts, o.pnb, (col + o.coff) / o.pbn, o.pm, m, o.groups, o.nd, o.eps, inv);
      const int spg = static_cast<int>(o.parts) / o.groups;
      for (uint32_t q = 0; q < o.parts; ++q) {
        const sycl::float4 w(pick4(inv, static_cast<int>(q) / spg));
        a = sycl::fma(w, *reinterpret_cast<const sycl::float4*>(p + q * o.pstride), a);
        b = sycl::fma(w, *reinterpret_cast<const sycl::float4*>(p + q * o.pstride + 4), b);
      }
    } else {
#pragma unroll 4
      for (uint32_t q = 0; q < o.parts; ++q) {
        a += *reinterpret_cast<const sycl::float4*>(p + q * o.pstride);
        b += *reinterpret_cast<const sycl::float4*>(p + q * o.pstride + 4);
      }
    }
    return sycl::uint4(pack_bf16x2(a[0], a[1]), pack_bf16x2(a[2], a[3]), pack_bf16x2(b[0], b[1]),
                       pack_bf16x2(b[2], b[3]));
  }
  return ld16(static_cast<const uint16_t*>(o.ptr) + i);
}

// Fences as raw LSC instructions. sycl::atomic_fence(device) also emits an SLM fence and an
// atomic with release/acq_rel order adds one more fence before the RMW; the hot path uses:
//   release_lanes(): every thread waits until its own global stores are performed in L2;
//   acquire_l1():    invalidate the Xe-core's L1 (one thread is enough: the L1 is shared).
// Counter RMWs are then relaxed, ordered by these fences and the work-group barrier around them.
inline void release_lanes() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.none.gpu" ::: "memory");
#endif
}
inline void acquire_l1() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.invalidate.gpu" ::: "memory");
#endif
}

// ---- dependency spin -----------------------------------------------------------------------

// Plain load that bypasses the (non-coherent) L1 and is served by L2, where the atomics live.
// A relaxed atomic_ref::load is lowered by IGC to an atomic_or(0) RMW, which serialises all
// pollers of a counter; this is a real load. Must be executed by a whole sub-group.
inline uint32_t load_l1uc(const uint32_t* p) {
#ifdef __SYCL_DEVICE_ONLY__
  uint32_t v;
  __asm__ volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(v) : "rw"(p));
  return v;
#else
  return *p;
#endif
}

inline void record_error(Control* ctl, uint32_t task, uint32_t wg, uint32_t value) {
  uint32_t expected = 0;
  if (dev_atomic<uint32_t>(ctl->error).compare_exchange_strong(expected, 1u)) {
    dev_atomic<uint32_t>(ctl->err_task).store(task);
    dev_atomic<uint32_t>(ctl->err_wg).store(wg);
    dev_atomic<uint32_t>(ctl->err_value).store(value);
  }
}

// Whole sub-group. Lane j polls sub-counter j of a task until it reaches its share of
// `units * epoch` (wrap-safe). Returns false on timeout or when another work-group has already
// flagged an error.
inline bool spin_on(const sycl::sub_group& sg, const uint32_t* p, uint32_t target, Control* ctl, uint32_t cap,
                    uint32_t task, uint32_t wg, uint32_t& spins, const volatile float* slm) {
  const uint32_t j = sg.get_local_linear_id();
  uint32_t i = 0;
  for (;;) {
    const uint32_t v = load_l1uc(p);
    if (sycl::all_of_group(sg, static_cast<int32_t>(v - target) >= 0)) {
      spins += i;
      return true;
    }
    ++i;
#if CROCINFER_POLL_BACKOFF > 0
    // Back off between polls with a chain of dependent SLM loads (~20 ns each, almost no issue
    // slots), so idle pollers steal neither L2 bandwidth nor EU issue from working threads.
    uint32_t x = i & 63u;
    for (int k = 0; k < CROCINFER_POLL_BACKOFF; ++k) x = (x + sycl::bit_cast<uint32_t>(slm[x])) & 63u;
#ifdef __SYCL_DEVICE_ONLY__
    __asm__ volatile("" ::"rw"(x));  // keep the chain alive
#endif
#endif
    if ((i & 15u) == 0) {
      if (load_l1uc(&ctl->error) != 0) return false;
      if (i >= cap) {
        if (j == 0) record_error(ctl, task, wg, v);
        return false;
      }
    }
  }
}

inline bool spin_task(const sycl::sub_group& sg, const uint32_t* sub, uint32_t units, uint32_t epoch,
                      Control* ctl, uint32_t cap, uint32_t task, uint32_t wg, uint32_t& spins,
                      const volatile float* slm) {
  const uint32_t j = sg.get_local_linear_id();
  const uint32_t target = (units / kSub + (j < units % kSub ? 1u : 0u)) * epoch;
  return spin_on(sg, sub + j * kLine, target, ctl, cap, task, wg, spins, slm);
}

// Dataflow wait: entries ent[2e] = counter index, ent[2e + 1] = target per launch; up to 16
// counters per poll (lanes past the end repeat the last entry).
inline bool spin_entries(const sycl::sub_group& sg, const uint32_t* ent, uint32_t n, const uint32_t* ctr,
                         uint32_t epoch, Control* ctl, uint32_t cap, uint32_t task, uint32_t wg, uint32_t& spins,
                         const volatile float* slm) {
  const uint32_t j = sg.get_local_linear_id();
  for (uint32_t c0 = 0; c0 < n; c0 += kSub) {
    const uint32_t e = sycl::min(c0 + j, n - 1u);
    if (!spin_on(sg, ctr + static_cast<size_t>(ent[2 * e]) * kLine, ent[2 * e + 1] * epoch, ctl, cap, task, wg, spins,
                 slm))
      return false;
  }
  return true;
}

// ---- tasks ---------------------------------------------------------------------------------

inline void store_out(const Task& t, int m, int n, float v) {
  const size_t i = static_cast<size_t>(m) * t.ld_out + n;
  if (t.y.ptr != nullptr) {  // fused residual add, numerics of gemv -> bf16 -> add -> bf16
    v = round_bf16(v) + op_load(t.y, m, n);
    static_cast<uint16_t*>(t.out)[i] = static_cast<uint16_t>(float_to_bf16(v));
  } else if (t.out_type == static_cast<uint32_t>(DType::F32))
    static_cast<float*>(t.out)[i] = v;
  else
    static_cast<uint16_t*>(t.out)[i] = static_cast<uint16_t>(float_to_bf16(v));
}

// SLM per work-group (floats): GEMV staging / reduction area of 8 floats per lane and token row
// per pass (the row-group reduction needs exactly RG/2 * BN * MB = 8 * WGS * MB).
constexpr int slm_floats(int M, int WGS) { return 8 * WGS * (M > 4 ? 4 : M); }
// Extra SLM after the tile area: fused-norm inverse RMS [32] (8 token rows for XMX tiles) and
// sub-group partials [WGS/16][16].
constexpr int slm_extra(int WGS) { return 32 + (WGS / 16) * 16; }
constexpr int slm_total(int M, int WGS) { return slm_floats(M, WGS) + slm_extra(WGS); }

// Lane geometry of a GEMV tile: LPR lanes cover the BN columns of a row with 16 B each, RG row
// groups split the BK rows; lane (c, r) reads rows r, r + RG, ... (rpl rows) of its 16 columns.
struct GemvGeo {
  int LPR, RG, c, r, nb, ks, nbi, ksi, rpl;
  const uint8_t* wl;
  size_t rstep;
};

template <int WGS>
inline GemvGeo gemv_geo(int lid, const Task& t, uint32_t tile) {
  GemvGeo g;
  g.LPR = t.bn >> 4;
  g.RG = WGS / g.LPR;
  g.rpl = t.bk / g.RG;
  g.c = lid % g.LPR;
  g.r = lid / g.LPR;
  g.nb = t.N / t.bn;
  g.ks = t.K / t.bk;
  g.nbi = static_cast<int>(tile) % g.nb;
  g.ksi = static_cast<int>(tile) / g.nb;
  g.wl = t.w + static_cast<size_t>(g.ksi * t.bk + g.r) * t.N + g.nbi * t.bn + g.c * 16;
  g.rstep = static_cast<size_t>(g.RG) * t.N;
  return g;
}

// Weight loads per lane per chunk (16 B each), and how many rows a tile loads up front, before
// it stages x (or, in the persistent kernel, before it waits for its inputs). A tile of up to
// kNPre rows per lane is then a single DRAM round trip.
constexpr int kPF(int M) { return M <= 2 ? 8 : 8; }
constexpr int kNPre(int M) { return M <= 1 ? 16 : 8; }

// Timing experiments only (results become wrong): bit 1 skips the split-K fixup, bit 2 the x
// loads, bit 4 the weight loads.
#ifndef CROCINFER_DBG_SKIP
#define CROCINFER_DBG_SKIP 0
#endif

template <int NPRE, int WGS>
inline void gemv_prefetch(int lid, const Task& t, uint32_t tile, sycl::uint4* pre) {
  const GemvGeo g = gemv_geo<WGS>(lid, t, tile);
#pragma unroll
  for (int i = 0; i < NPRE; ++i)  // never read past the tile
    if (i < g.rpl) pre[i] = (CROCINFER_DBG_SKIP & 4) ? sycl::uint4(lid + i) : ld16(g.wl + i * g.rstep);
}

// L2 prefetch: a load without destination (one send, nothing waits for it), L1 uncached.
// Whole sub-group, no divergence; every lane supplies an in-bounds address (16 B / 4 B).
inline void prefetch_l2(const void* p) {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_load.ugm.uc.ca (M1, 16) %%null:d32x4 flat[%0]:a64" ::"rw"(p));
#else
  (void)p;
#endif
}
inline void prefetch_l2_d32(const void* p) {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_load.ugm.uc.ca (M1, 16) %%null:d32 flat[%0]:a64" ::"rw"(p));
#else
  (void)p;
#endif
}

// Pull a whole GEMV tile (weights and its block scales) into L2: issued for upcoming items of the
// static schedule, so DRAM keeps streaming while the dependency chain is busy elsewhere.
template <int WGS>
inline void gemv_prefetch_l2(int lid, const Task& t, uint32_t tile, bool scales_only) {
  const GemvGeo g = gemv_geo<WGS>(lid, t, tile);
  if (!scales_only)
    for (int i = 0; i < g.rpl; ++i) prefetch_l2(g.wl + i * g.rstep);
  // block scales of the tile, one float per lane (lanes past the end repeat the last one)
  const int kb0 = (g.ksi * t.bk) >> 7, nkb = (((g.ksi + 1) * t.bk - 1) >> 7) - kb0 + 1;
  const int ncb = t.bn >> 7, n = nkb * ncb;
  for (int r0 = 0; r0 < n; r0 += WGS) {
    const int j = sycl::min(r0 + lid, n - 1);
    prefetch_l2_d32(t.scale + static_cast<size_t>(kb0 + j / ncb) * (t.N >> 7) + g.nbi * ncb + j % ncb);
  }
}

// One GEMV tile. Returns the done unit it completed, or -1: the tile itself without split-K, else
// only the last tile of its column block (which also reduces the partials) completes unit nbi.
// Fused input RMSNorm: inverse RMS of token rows m0 .. m0 + MB per norm group (<= 4 groups) over
// the whole K (bf16 x from L2), reduced per sub-group, then across sub-groups through SLM.
// invs[mm * 4 + q]; part: [WGS / 16][MB * 4] scratch. Whole work-group, ends with a barrier.
template <int MB, int WGS>
inline void norm_invs(const sycl::nd_item<1>& it, const Task& t, int m0, float* invs, float* part) {
  constexpr int kG = 4;
  auto grp = it.get_group();
  const int lid = static_cast<int>(it.get_local_id(0));
  const int nd = static_cast<int>(t.norm_d);
  const int G = t.K / nd;
  float ss[MB][kG];
#pragma unroll
  for (int mm = 0; mm < MB; ++mm)
#pragma unroll
    for (int q = 0; q < kG; ++q) ss[mm][q] = 0.f;
  for (int c = lid; c < t.K / 8; c += WGS) {
    const int q = c * 8 / nd;
#pragma unroll
    for (int mm = 0; mm < MB; ++mm) {
      const sycl::uint4 v = op_load8_bf16(t.x, m0 + mm, c * 8);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) a += bf16_lo(v[i]) * bf16_lo(v[i]) + bf16_hi(v[i]) * bf16_hi(v[i]);
#pragma unroll
      for (int qq = 0; qq < kG; ++qq) ss[mm][qq] += qq == q ? a : 0.f;
    }
  }
  auto sg = it.get_sub_group();
  const int sgi = static_cast<int>(sg.get_group_linear_id());
#pragma unroll
  for (int mm = 0; mm < MB; ++mm)
#pragma unroll
    for (int q = 0; q < kG; ++q) {
      const float r = sycl::reduce_over_group(sg, ss[mm][q], sycl::plus<float>());
      if (sg.get_local_linear_id() == 0) part[sgi * MB * kG + mm * kG + q] = r;
    }
  sycl::group_barrier(grp);
  if (lid < MB * G) {
    const int mm = lid / G, q = lid % G;
    float tot = 0.f;
    for (int j = 0; j < WGS / 16; ++j) tot += part[j * MB * kG + mm * kG + q];
    invs[mm * kG + q] = sycl::rsqrt(tot / static_cast<float>(nd) + t.eps);
  }
  sycl::group_barrier(grp);
}

// End of a GEMV tile whose outputs (or split-K partials) are stored. Returns the done unit it
// completed, or -1: the tile itself without split-K or when deferred (consumers sum the partials),
// else only the last tile of its column block, which also reduces the partials in slice order.
template <int M, int WGS>
inline int gemv_finish(const sycl::nd_item<1>& it, const Task& t, uint32_t tile, int nbi, int ks, uint32_t* cnt) {
  if (ks == 1 || (t.flags & kTaskDefer) || (CROCINFER_DBG_SKIP & 1)) return static_cast<int>(tile);
  auto grp = it.get_group();
  const int lid = static_cast<int>(it.get_local_id(0));
  const int BN = t.bn, N = t.N, n0 = nbi * BN;
  release_lanes();
  sycl::group_barrier(grp);
  uint32_t last = 0;
  if (lid == 0) {
    dev_atomic<uint32_t> ctr(cnt[static_cast<size_t>(t.cnt_off + nbi) * kLine]);
    const uint32_t old = ctr.fetch_add(1u);
    last = old == static_cast<uint32_t>(ks - 1) ? 1u : 0u;
    if (last) ctr.store(0u);  // ready for the next launch; nobody else touches it in this one
  }
  last = sycl::group_broadcast(grp, last, 0);
  if (!last) return -1;
  if (it.get_sub_group().get_group_linear_id() == 0) acquire_l1();
  sycl::group_barrier(grp);
  const bool ndefer = (t.flags & kTaskNormDefer) != 0;
  for (int o = lid; o < M * BN; o += WGS) {
    const int m = o / BN, col = o % BN, n = n0 + col;
    float s = 0.f;
    if (ndefer) {  // slices weighted by 1/rms of their norm group
      const int nd = static_cast<int>(t.norm_d), G = t.K / nd;
      float inv[4];
      normw_inv(t.ssbuf, ks, N / BN, nbi, M, m, G, nd, t.eps, inv);
      s = normw_sum(t.partial + static_cast<size_t>(m) * N + n, static_cast<size_t>(M) * N, ks, G, inv);
    } else {
      for (int q = 0; q < ks; ++q) s += t.partial[(static_cast<size_t>(q) * M + m) * N + n];
    }
    store_out(t, m, n, s);
  }
  return nbi;
}

template <int M, int WGS>
int gemv_tile(const sycl::nd_item<1>& it, const Task& t, uint32_t tile, float* slm,
               const sycl::uint4* pre, uint32_t* cnt) {
  constexpr int MB = M > 4 ? 4 : M;  // token rows per pass (register budget)
  // 128-lane work-groups only take tiles of whole chunks; wider ones also allow fewer rows per
  // lane than a chunk (small tiles), with uniform per-row guards.
  constexpr bool kGuard = WGS > 128;
  auto grp = it.get_group();
  const int lid = static_cast<int>(it.get_local_id(0));
  const GemvGeo g = gemv_geo<WGS>(lid, t, tile);
  const int BN = t.bn, BK = t.bk, N = t.N;
  const int H = g.RG >> 1;
  constexpr int PF = kPF(M);
  const int nchunks = kGuard ? (g.rpl + PF - 1) / PF : g.rpl / PF;
  const int ncb = BN >> 7, cbl = g.c >> 3;
  const int n0 = g.nbi * BN;
  const int sN = N >> 7;
  const bool split = g.ks > 1;
  const int nd = static_cast<int>(t.norm_d);
  const bool ndefer = (t.flags & kTaskNormDefer) != 0;  // gamma now, 1/rms at the reduction
  const bool has_norm = nd != 0 && !ndefer;             // normalise x while staging
  constexpr int NPRE = kNPre(M);
  constexpr int PCH = NPRE / PF;  // prefetched chunks
  // Without a prefetch (one kernel per op) the x staging goes first and the weights are loaded
  // after it: measured ~0.8 us faster per GEMV kernel than issuing the weight loads first.

  for (int m0 = 0; m0 < M; m0 += MB) {
    // Stage x[m0 .. m0+MB, k-slice] into SLM, pre-multiplied by the block scale of each 128-column
    // block of the tile (and the 256 the decode leaves out): xs[cb][mm][kk].
    sycl::group_barrier(grp);  // previous users of the SLM are done
    float* invs = slm + slm_floats(M, WGS);  // [MB * groups] inverse RMS for the fused norm
    if (has_norm) norm_invs<MB, WGS>(it, t, m0, invs, invs + MB * 4);
    // xs[cb][mm][kk]: x loaded (and normalised) once per element, one scaled copy per block.
    float sq[MB];  // deferred norm: this lane's part of the slice's sum of x^2 per token row
#pragma unroll
    for (int mm = 0; mm < MB; ++mm) sq[mm] = 0.f;
    for (int e = lid; e < MB * BK; e += WGS) {
      const int kk = e % BK, mm = e / BK;
      const int k = g.ksi * BK + kk;
      float xv = (CROCINFER_DBG_SKIP & 2) ? 0.5f * kk : op_load(t.x, m0 + mm, k);
      if (has_norm) xv = round_bf16(xv * invs[mm * 4 + k / nd] * bf16_to_float(t.gamma[k]));
      if (ndefer) {
#pragma unroll
        for (int j = 0; j < MB; ++j) sq[j] += j == mm ? xv * xv : 0.f;
        xv *= bf16_to_float(t.gamma[k]);
      }
      const float* srow = t.scale + static_cast<size_t>(k >> 7) * sN + (n0 >> 7);
      for (int cb = 0; cb < ncb; ++cb)
        slm[(cb * MB + mm) * BK + kk] = (CROCINFER_DBG_SKIP & 2) ? xv : xv * srow[cb] * 256.0f;
    }
    float* sqp = invs + 32;  // deferred norm: per sub-group sums [WGS / 16][MB]
    if (ndefer) {
      auto sg = it.get_sub_group();
#pragma unroll
      for (int mm = 0; mm < MB; ++mm) {
        const float r = sycl::reduce_over_group(sg, sq[mm], sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) sqp[static_cast<int>(sg.get_group_linear_id()) * MB + mm] = r;
      }
    }
    sycl::group_barrier(grp);
    // slice sum of x^2 for token row m0 + mm, summed over sub-groups in order
    auto slice_ss = [&](int mm) {
      float tot = 0.f;
      for (int j = 0; j < WGS / 16; ++j) tot += sqp[j * MB + mm];
      return tot;
    };
    if (ndefer && split && lid < MB)
      t.ssbuf[(static_cast<size_t>(g.ksi) * g.nb + g.nbi) * M + m0 + lid] = slice_ss(lid);

    float acc[MB][16];
#pragma unroll
    for (int mm = 0; mm < MB; ++mm)
#pragma unroll
      for (int j = 0; j < 16; ++j) acc[mm][j] = 0.f;
    const float* xs = slm + cbl * MB * BK + g.r;
    auto fma_chunk = [&](const sycl::uint4* v, int ch) {
#pragma unroll
      for (int i = 0; i < PF; ++i) {
        if (kGuard && ch * PF + i >= g.rpl) break;
        float wf[16];
        decode16(v[i], wf);
        const int kk = (ch * PF + i) * g.RG;
#pragma unroll
        for (int mm = 0; mm < MB; ++mm) {
          const float xv = xs[mm * BK + kk];
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[mm][j] += xv * wf[j];
        }
      }
    };
    auto load_chunk = [&](sycl::uint4* v, int ch) {
      const uint8_t* p = g.wl + static_cast<size_t>(ch) * PF * g.rstep;
#pragma unroll
      for (int i = 0; i < PF; ++i) {
        if (kGuard && ch * PF + i >= g.rpl) break;
        v[i] = (CROCINFER_DBG_SKIP & 4) ? sycl::uint4(lid + i + ch) : ld16(p + i * g.rstep);
      }
    };
#pragma unroll
    for (int ch = 0; ch < PCH; ++ch) {  // prefetched chunks peeled, so their registers die after
      if (ch < nchunks) {
        sycl::uint4 v[PF];
        if (m0 == 0 && pre != nullptr) {
#pragma unroll
          for (int i = 0; i < PF; ++i) v[i] = pre[ch * PF + i];  // rows past rpl unused
        } else {
          load_chunk(v, ch);
        }
        fma_chunk(v, ch);
      }
    }
    for (int ch = PCH; ch < nchunks; ++ch) {
      sycl::uint4 v[PF];
      load_chunk(v, ch);
      fma_chunk(v, ch);
    }

    // Reduce the RG row groups: upper half parks its sums in SLM, lower half adds, then every
    // lane sums H slots for its outputs. red[H][MB][BN].
    sycl::group_barrier(grp);
    float* red = slm;
    const int lc = g.c * 16;
    if (g.r >= H) {
#pragma unroll
      for (int mm = 0; mm < MB; ++mm)
#pragma unroll
        for (int j = 0; j < 16; j += 4)
          *reinterpret_cast<sycl::float4*>(red + ((g.r - H) * MB + mm) * BN + lc + j) =
              sycl::float4(acc[mm][j], acc[mm][j + 1], acc[mm][j + 2], acc[mm][j + 3]);
    }
    sycl::group_barrier(grp);
    if (g.r < H) {
#pragma unroll
      for (int mm = 0; mm < MB; ++mm)
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
          auto* p = reinterpret_cast<sycl::float4*>(red + (g.r * MB + mm) * BN + lc + j);
          *p += sycl::float4(acc[mm][j], acc[mm][j + 1], acc[mm][j + 2], acc[mm][j + 3]);
        }
    }
    sycl::group_barrier(grp);
    // P lanes per output (adjacent lanes of one sub-group) sum every P-th slot, then a butterfly.
    // 128-lane groups always have P = 1 (one output per lane, slots in order).
    int P = 1;
    while (P < 16 && 2 * P <= H && 2 * P * MB * BN <= WGS) P *= 2;
    const int pj = lid % P;
    auto sg = it.get_sub_group();
    for (int o0 = 0; o0 < MB * BN; o0 += WGS / P) {
      const int o = o0 + lid / P, oc = sycl::min(o, MB * BN - 1);
      float s = 0.f;
      for (int rr = pj; rr < H; rr += P) s += red[(rr * MB + (oc / BN)) * BN + oc % BN];
      for (int x = P >> 1; x > 0; x >>= 1) s += sycl::permute_group_by_xor(sg, s, x);
      if (pj == 0 && o < MB * BN) {
        const int m = m0 + o / BN, n = n0 + o % BN;
        if (split)
          t.partial[(static_cast<size_t>(g.ksi) * M + m) * N + n] = s;
        else if (ndefer)  // whole K in this tile (one norm group)
          store_out(t, m, n, s * sycl::rsqrt(slice_ss(o / BN) / static_cast<float>(nd) + t.eps));
        else
          store_out(t, m, n, s);
      }
    }
  }
  return gemv_finish<M, WGS>(it, t, tile, g.nbi, g.ks, cnt);
}

// ---- XMX GEMV tile (M >= 4) --------------------------------------------------------------
//
// y[M, BN] = x[M, BK] @ W[BK, BN] with bf16 DPAS (8 x 16 x 16, fp32 accumulate):
//   A = x as bf16 in SLM, 8 token rows (rows >= M are zero), staged once per tile (with the fused
//       norm when present). x must be bf16-valued, so A is exact.
//   B = the fp8 weights decoded exactly to bf16 (w * 2^-8: an e4m3 value has 4 significant bits),
//       VNNI-packed per sub-group in SLM: lane j loads row j of a 16-row step (16 B = its strip),
//       swaps half a row with lane j ^ 1 and stores the packed pairs of rows 2p, 2p + 1.
//   Each 128-row block accumulates into a fresh fp32 C; the block scale (times 256) is applied
//   when it is added to the running total, so the block-scaled sum is computed exactly as
//   sum_kb s[kb] * (x . w)_kb, only the order of the fp32 additions differs from the SIMT tile.
// Sub-group g owns strip g % S (16 columns, S = BN / 16) and K part g / S (KP = NSG / S parts of
// BK / KP rows); the K parts are summed in order through SLM at the end. Requires S <= NSG,
// BK / KP a multiple of 128 and the SLM bound in xmx_tile_ok().
namespace jmx = sycl::ext::oneapi::experimental::matrix;
using bf16_t = sycl::ext::oneapi::bfloat16;

template <int M, int WGS>
int gemv_tile_xmx(const sycl::nd_item<1>& it, const Task& t, uint32_t tile, float* slm, uint32_t* cnt) {
  static_assert(M >= 4 && M <= 8, "XMX tile: 4..8 token rows");
  constexpr int NSG = WGS / 16;
  auto grp = it.get_group();
  auto sg = it.get_sub_group();
  const int lid = static_cast<int>(it.get_local_id(0));
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sgi = static_cast<int>(sg.get_group_linear_id());
  const int BN = t.bn, BK = t.bk, N = t.N;
  const int nb = N / BN, ks = t.K / BK;
  const int nbi = static_cast<int>(tile) % nb, ksi = static_cast<int>(tile) / nb;
  const int n0 = nbi * BN, k0 = ksi * BK;
  const int S = BN >> 4, KP = NSG / S, BKp = BK / KP;
  const int st = sgi % S, kp = sgi / S;
  const int sN = N >> 7;

  // SLM: A [8][BK] bf16 | B buffers [NSG][2][16 x 16] bf16; afterwards C [NSG][8][16] fp32 (aliased)
  uint16_t* xa = reinterpret_cast<uint16_t*>(slm);
  uint32_t* bbuf = reinterpret_cast<uint32_t*>(slm + 4 * BK) + sgi * 256;
  float* invs = slm + slm_floats(M, WGS);

  sycl::group_barrier(grp);  // previous users of the SLM are done
  if (t.norm_d != 0) {
    norm_invs<4, WGS>(it, t, 0, invs, invs + 32);
    if constexpr (M > 4) norm_invs<4, WGS>(it, t, 4, invs + 16, invs + 32);
  }
  const int nd = t.norm_d != 0 ? static_cast<int>(t.norm_d) : 1;
  for (int e = lid; e < 8 * BK; e += WGS) {
    const int mm = e / BK, kk = e % BK, k = k0 + kk;
    uint32_t bits = 0;
    if (mm < M) {
      float xv = op_load(t.x, mm, k);
      if (t.norm_d != 0) xv = round_bf16(xv * invs[mm * 4 + k / nd] * bf16_to_float(t.gamma[k]));
      bits = float_to_bf16(xv);  // exact: x is bf16-valued
    }
    xa[e] = static_cast<uint16_t>(bits);
  }
  sycl::group_barrier(grp);

  jmx::joint_matrix<sycl::sub_group, bf16_t, jmx::use::a, 8, 16, jmx::layout::row_major> ma;
  jmx::joint_matrix<sycl::sub_group, bf16_t, jmx::use::b, 16, 16, jmx::layout::ext_intel_packed> mb;
  jmx::joint_matrix<sycl::sub_group, float, jmx::use::accumulator, 8, 16> cblk, ctot;
  jmx::joint_matrix_fill(sg, ctot, 0.0f);
  auto local_bf16 = [](const void* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
        reinterpret_cast<bf16_t*>(const_cast<void*>(p)));
  };
  const int kbeg = kp * BKp;  // within the tile
  const uint8_t* wl = t.w + static_cast<size_t>(k0 + kbeg + lane) * N + n0 + st * 16;
  const bool odd = (lane & 1) != 0;
  for (int kb = 0; kb < BKp; kb += 128) {
    sycl::uint4 v[8];
#pragma unroll
    for (int s8 = 0; s8 < 8; ++s8) v[s8] = ld16(wl + static_cast<size_t>(kb + s8 * 16) * N);
    jmx::joint_matrix_fill(sg, cblk, 0.0f);
#pragma unroll
    for (int s8 = 0; s8 < 8; ++s8) {
      // row `lane` of this 16-row step, 16 columns, as bf16 bits
      float f[16];
      decode16(v[s8], f);
      uint32_t b[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) b[c] = sycl::bit_cast<uint32_t>(f[c]) >> 16;  // exact truncation
      // even lane (row 2p) keeps columns 0..7, odd lane (row 2p + 1) columns 8..15
      uint32_t snd[4], rcv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        snd[i] = odd ? (b[2 * i] | (b[2 * i + 1] << 16)) : (b[8 + 2 * i] | (b[8 + 2 * i + 1] << 16));
#pragma unroll
      for (int i = 0; i < 4; ++i) rcv[i] = sycl::permute_group_by_xor(sg, snd[i], 1u);
      uint32_t o[8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t other = (rcv[n >> 1] >> (16 * (n & 1))) & 0xFFFFu;
        o[n] = odd ? (other | (b[8 + n] << 16)) : (b[n] | (other << 16));
      }
      uint32_t* bp = bbuf + (s8 & 1) * 128 + lane * 8;  // packed row lane/2, columns (lane&1)*8..+7
      *reinterpret_cast<sycl::uint4*>(bp) = sycl::uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<sycl::uint4*>(bp + 4) = sycl::uint4(o[4], o[5], o[6], o[7]);
      sycl::group_barrier(sg);
      jmx::joint_matrix_load(sg, mb, local_bf16(bbuf + (s8 & 1) * 128), 32);
      jmx::joint_matrix_load(sg, ma, local_bf16(xa + kbeg + kb + s8 * 16), BK);
      jmx::joint_matrix_mad(sg, cblk, ma, mb, cblk);
    }
    const float sc = t.scale[static_cast<size_t>((k0 + kbeg + kb) >> 7) * sN + ((n0 + st * 16) >> 7)] * 256.0f;
    jmx::joint_matrix_apply(sg, cblk, ctot, [=](float& a, float& c) { c += a * sc; });
  }

  sycl::group_barrier(grp);  // A and B areas are free: C goes on top
  float* cs = slm;           // [KP][S][8][16] = [NSG][8][16]
  jmx::joint_matrix_store(
      sg, ctot,
      sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(cs + sgi * 128),
      16, jmx::layout::row_major);
  sycl::group_barrier(grp);
  const bool split = ks > 1;
  for (int o = lid; o < M * BN; o += WGS) {
    const int m = o / BN, col = o % BN;
    float s = 0.f;
    for (int q = 0; q < KP; ++q) s += cs[((q * S + (col >> 4)) * 8 + m) * 16 + (col & 15)];
    const int n = n0 + col;
    if (split)
      t.partial[(static_cast<size_t>(ksi) * M + m) * N + n] = s;
    else
      store_out(t, m, n, s);
  }
  return gemv_finish<M, WGS>(it, t, tile, nbi, ks, cnt);
}

// One row of D (token m, group g): y = x * rsqrt(mean(x^2) + eps) * gamma, bf16.
template <int WGS>
inline bool rmsnorm_tile(const sycl::nd_item<1>& it, const Task& t, uint32_t tile) {
  constexpr int kMaxChunks = 4;  // D <= 4096
  auto grp = it.get_group();
  const int lid = static_cast<int>(it.get_local_id(0));
  const int D = t.N, G = t.K;
  const int m = static_cast<int>(tile) / G, gi = static_cast<int>(tile) % G;
  const int x0 = gi * D;
  const uint16_t* gam = t.gamma + gi * D;
  uint16_t* y = static_cast<uint16_t*>(t.out) + static_cast<size_t>(m) * t.ld_out + gi * D;
  const int nch = (D / 8 + WGS - 1) / WGS;  // lanes past D / 8 idle (wide groups)
  sycl::uint4 v[kMaxChunks];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < nch && (c * WGS + lid) * 8 < D) {
      v[c] = op_load8_bf16(t.x, m, x0 + (c * WGS + lid) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = bf16_lo(v[c][i]), b = bf16_hi(v[c][i]);
        ss += a * a + b * b;
      }
    }
  }
  const float tot = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
  const float inv = sycl::rsqrt(tot / static_cast<float>(D) + t.eps);
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (c < nch && (c * WGS + lid) * 8 < D) {
      const int off = (c * WGS + lid) * 8;
      const sycl::uint4 gv = ld16(gam + off);
      sycl::uint4 o;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        o[i] = pack_bf16x2(bf16_lo(v[c][i]) * inv * bf16_lo(gv[i]), bf16_hi(v[c][i]) * inv * bf16_hi(gv[i]));
      *reinterpret_cast<sycl::uint4*>(y + off) = o;
    }
  }
  return true;
}

// t.bn elements (one tile width) of one token row: out = a + b, bf16. 16 per lane.
inline bool add_tile(const sycl::nd_item<1>& it, const Task& t, uint32_t tile) {
  const int lid = static_cast<int>(it.get_local_id(0));
  if (lid >= t.bn / 16) return true;  // narrow tiles and wide groups leave lanes idle
  const int tpr = t.N / t.bn;
  const int m = static_cast<int>(tile) / tpr, part = static_cast<int>(tile) % tpr;
  const int off = part * t.bn + lid * 16;
  uint16_t* y = static_cast<uint16_t*>(t.out) + static_cast<size_t>(m) * t.ld_out + off;
  const sycl::uint4 a0 = op_load8_bf16(t.x, m, off), a1 = op_load8_bf16(t.x, m, off + 8);
  const sycl::uint4 b0 = op_load8_bf16(t.y, m, off), b1 = op_load8_bf16(t.y, m, off + 8);
  sycl::uint4 o0, o1;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o0[i] = pack_bf16x2(bf16_lo(a0[i]) + bf16_lo(b0[i]), bf16_hi(a0[i]) + bf16_hi(b0[i]));
    o1[i] = pack_bf16x2(bf16_lo(a1[i]) + bf16_lo(b1[i]), bf16_hi(a1[i]) + bf16_hi(b1[i]));
  }
  *reinterpret_cast<sycl::uint4*>(y) = o0;
  *reinterpret_cast<sycl::uint4*>(y + 8) = o1;
  return true;
}

// Returns the done unit completed by this tile, or -1.
template <int M, int WGS>
inline int execute(const sycl::nd_item<1>& it, const Task& t, uint32_t tile, float* slm,
                   const sycl::uint4* pre, uint32_t* cnt) {
  switch (static_cast<Op>(t.op)) {
    case Op::Gemv:
      if constexpr (M >= 4)
        if (t.flags & kTaskXmx) return gemv_tile_xmx<M, WGS>(it, t, tile, slm, cnt);
      return gemv_tile<M, WGS>(it, t, tile, slm, pre, cnt);
    case Op::RmsNorm: rmsnorm_tile<WGS>(it, t, tile); break;
    case Op::Add: add_tile(it, t, tile); break;
    default: break;
  }
  return static_cast<int>(tile);
}


// GRF mode: 128 registers (8 threads per vector engine, 256 resident WGs) or 256 registers
// (4 threads, 128 WGs). M >= 3 spills ~100 registers in 128-GRF mode.
#ifndef CROCINFER_LARGE_GRF_FROM_M
#define CROCINFER_LARGE_GRF_FROM_M 3
#endif
// A 1024-lane group fills a whole Xe-core (64 threads) and needs 128 registers.
constexpr unsigned kGrf(int M, int WGS) { return WGS < 1024 && M >= CROCINFER_LARGE_GRF_FROM_M ? 256u : 128u; }

// ---- persistent kernel ---------------------------------------------------------------------

struct KArgs {
  const Task* tasks;
  const uint32_t* items;
  const uint32_t* sched_off;
  const uint32_t* sched;
  uint32_t nitems, nwg, epoch, spin_cap;
  uint32_t l2_ahead;  // static schedule: items of this WG kept in flight towards L2
  uint32_t dataflow;  // per-tile wait entries and per-block done counters
  const uint32_t* entries;
  const uint32_t* item_deps;   // by global item: entry offset << 8 | count
  const uint32_t* sched_deps;  // the same by static schedule position
  uint32_t* dfc;               // dataflow counters (kLine apart)
  Control* ctl;
  uint32_t* done;
  uint32_t* cnt;
  WgStats* stats;
};

template <int M, bool DYN, bool INSTR, bool ROOT, int WGS>
struct PersistentKernel {
  KArgs a;
  sycl::local_accessor<float, 1> slm_acc;

  auto get(syclex::properties_tag) const {
    namespace sie = sycl::ext::intel::experimental;
    if constexpr (ROOT)
      return syclex::properties{syclex::sub_group_size<16>, sie::grf_size<kGrf(M, WGS)>, syclex::use_root_sync};
    else
      return syclex::properties{syclex::sub_group_size<16>, sie::grf_size<kGrf(M, WGS)>};
  }

  void prefetch_item_l2(int lid, uint32_t item) const {
    const Task& t = a.tasks[item >> 16];
    if (t.op == static_cast<uint32_t>(Op::Gemv)) gemv_prefetch_l2<WGS>(lid, t, item & 0xFFFFu, false);
  }

  void operator()(sycl::nd_item<1> it) const {
    auto grp = it.get_group();
    float* slm = slm_acc.get_multi_ptr<sycl::access::decorated::no>().get();
    const int lid = static_cast<int>(it.get_local_id(0));
    const uint32_t wg = static_cast<uint32_t>(it.get_group(0));
    const bool leader = lid == 0;
    uint32_t pos = 0, end = 0;
    if constexpr (!DYN) {
      pos = a.sched_off[wg];
      end = a.sched_off[wg + 1];
    }
    const uint32_t base = DYN ? (a.epoch - 1) * (a.nitems + a.nwg) : 0u;
    uint32_t nitems = 0, spins = 0, stalls = 0;
    if constexpr (!DYN)
      for (uint32_t d = 0; d < a.l2_ahead && pos + d < end; ++d) prefetch_item_l2(lid, a.sched[pos + d]);
#ifdef CROCINFER_TRACE
    if (leader) dev_atomic<uint32_t>(a.ctl->pad[0]).fetch_add(1u);  // arrived
#endif
    for (;;) {
      uint32_t item, deps = 0;
      if constexpr (DYN) {
        uint32_t idx = 0;
        if (leader) idx = dev_atomic<uint32_t>(a.ctl->head[0]).fetch_add(1u) - base;
        idx = sycl::group_broadcast(grp, idx, 0);
        if (idx >= a.nitems) break;
        item = a.items[idx];
        if (a.dataflow) deps = a.item_deps[idx];
      } else {
        if (pos >= end) break;
        if (a.dataflow) deps = a.sched_deps[pos];
        item = a.sched[pos++];
        if (a.l2_ahead != 0 && pos - 1 + a.l2_ahead < end) prefetch_item_l2(lid, a.sched[pos - 1 + a.l2_ahead]);
      }
      const uint32_t ti = item >> 16, tile = item & 0xFFFFu;
      const Task& t = a.tasks[ti];
      const bool is_gemv = t.op == static_cast<uint32_t>(Op::Gemv);
      sycl::uint4 pre[kNPre(M)];
      if (is_gemv) {  // in flight while we wait
        if (M >= 4 && (t.flags & kTaskXmx))
          gemv_prefetch_l2<WGS>(lid, t, tile, false);  // XMX tiles load in their own pattern
        else
          gemv_prefetch<kNPre(M), WGS>(lid, t, tile, pre);
      }
      const uint32_t nd = a.dataflow ? (deps & 0xFFu) : t.ndeps;
      if (nd != 0) {
        uint32_t ok = 1;
        auto sg = it.get_sub_group();
        if (sg.get_group_linear_id() == 0) {
          const uint32_t s0 = spins;
          if (a.dataflow)
            ok = spin_entries(sg, a.entries + 2 * static_cast<size_t>(deps >> 8), nd, a.dfc, a.epoch, a.ctl,
                              a.spin_cap, ti, wg, spins, slm)
                     ? 1u
                     : 0u;
          else
            for (uint32_t d = 0; d < nd && ok; ++d)
              ok = spin_task(sg, a.done + static_cast<size_t>(t.dep[d]) * kSub * kLine, t.dep_units[d], a.epoch,
                             a.ctl, a.spin_cap, ti, wg, spins, slm)
                       ? 1u
                       : 0u;
          stalls += spins != s0 ? 1u : 0u;
          acquire_l1();
        }
        ok = sycl::group_broadcast(grp, ok, 0);  // also the barrier that orders the invalidate
        if (!ok) break;
      }
      const int unit = execute<M, WGS>(it, t, tile, slm, is_gemv ? pre : nullptr, a.cnt);
      if (unit >= 0) {
        release_lanes();
        sycl::group_barrier(grp);
        if (leader) {
          if (a.dataflow) {
            // block counter; the block's last unit also counts the block towards task completion
            const uint32_t b = static_cast<uint32_t>(unit) % t.nblk;
            const uint32_t old = dev_atomic<uint32_t>(a.dfc[static_cast<size_t>(t.blk_off + b) * kLine]).fetch_add(1u);
            if (old + 1u == t.blk_target * a.epoch)
              dev_atomic<uint32_t>(a.dfc[static_cast<size_t>(t.blk_off + t.nblk) * kLine]).fetch_add(1u);
          } else {
            dev_atomic<uint32_t>(a.done[(static_cast<size_t>(ti) * kSub + unit % kSub) * kLine]).fetch_add(1u);
          }
        }
      }
      ++nitems;
    }
#ifdef CROCINFER_TRACE
    if (leader) {
      dev_atomic<uint32_t>(a.ctl->pad[1]).fetch_add(1u);  // exited
      dev_atomic<uint32_t>(a.ctl->pad[2 + (wg & 7)]).fetch_add(nitems);
    }
#endif
    if constexpr (INSTR) {
      if (leader) {
        WgStats s;
        s.items = nitems;
        s.spins = spins;
        s.stalls = stalls;
        s.pad = 0;
        a.stats[wg] = s;
      }
    }
  }
};

template <int M, bool DYN, bool INSTR, bool ROOT, int WGS>
sycl::event launch_persistent(sycl::queue& q, const KArgs& a, uint32_t nwg) {
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_total(M, WGS)), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nwg) * WGS, WGS),
                    PersistentKernel<M, DYN, INSTR, ROOT, WGS>{a, slm});
  });
}

template <int M, bool DYN, int WGS>
int max_wgs_impl(sycl::queue& q) {
  auto kid = sycl::get_kernel_id<PersistentKernel<M, DYN, false, true, WGS>>();
  auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()}, {kid});
  auto k = kb.get_kernel(kid);
  const size_t n = k.template ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
      q, sycl::range<1>(WGS), static_cast<size_t>(slm_total(M, WGS)) * sizeof(float));
  return static_cast<int>(n);
}

// ---- per-op kernels ------------------------------------------------------------------------

template <int M, int WGS>
struct GemvKernel {
  const Task* t;
  uint32_t* cnt;
  sycl::local_accessor<float, 1> slm_acc;
  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, sycl::ext::intel::experimental::grf_size<kGrf(M, WGS)>};
  }
  void operator()(sycl::nd_item<1> it) const {
    float* slm = slm_acc.get_multi_ptr<sycl::access::decorated::no>().get();
    const uint32_t tile = static_cast<uint32_t>(it.get_group(0));
    if constexpr (M >= 4)
      if (t->flags & kTaskXmx) {
        gemv_tile_xmx<M, WGS>(it, *t, tile, slm, cnt);
        return;
      }
    gemv_tile<M, WGS>(it, *t, tile, slm, nullptr, cnt);
  }
};
// Same work-group size as the persistent kernel: the sum of squares is reduced over the group,
// so a different size changes its rounding (and breaks bit-identity across modes).
template <int WGS>
struct NormKernel {
  const Task* t;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    rmsnorm_tile<WGS>(it, *t, static_cast<uint32_t>(it.get_group(0)));
  }
};
struct AddKernel {
  const Task* t;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    add_tile(it, *t, static_cast<uint32_t>(it.get_group(0)));
  }
};
struct NopKernel {
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1>) const {}
};

template <int M, int WGS>
sycl::event per_op_impl(sycl::queue& q, const Program& p, const DeviceBuffers& b, std::vector<sycl::event>* events,
                        const GemvLauncher& gemv) {
  const Task* dt = static_cast<const Task*>(b.plan);
  uint32_t* cnt = reinterpret_cast<uint32_t*>(static_cast<char*>(b.state) + p.state_off_cnt());
  sycl::event last;
  for (size_t i = 0; i < p.num_tasks(); ++i) {
    const Task& h = p.tasks()[i];
    const sycl::nd_range<1> r(static_cast<size_t>(h.ntiles) * kWg, kWg);
    const Task* t = dt + i;
    switch (static_cast<Op>(h.op)) {
      case Op::Gemv:
        if (gemv) {
          last = gemv(q, h);
          break;
        }
        last = q.submit([&](sycl::handler& cg) {
          sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_total(M, WGS)), cg);
          cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(h.ntiles) * WGS, WGS), GemvKernel<M, WGS>{t, cnt, slm});
        });
        break;
      case Op::RmsNorm:
        last = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(h.ntiles) * WGS, WGS), NormKernel<WGS>{t});
        break;
      case Op::Add: last = q.parallel_for(r, AddKernel{t}); break;
      default: last = q.parallel_for(r, NopKernel{}); break;
    }
    if (events) events->push_back(last);
  }
  return last;
}

struct SpinProbeKernel {
  Control* ctl;
  uint32_t* counter;
  uint32_t iters;
  sycl::local_accessor<float, 1> slm;
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    auto sg = it.get_sub_group();
    if (sg.get_group_linear_id() == 0) {
      uint32_t spins = 0;
      spin_task(sg, counter, 1u, 0x40000000u, ctl, iters, 0xFFFFFFFFu, 0, spins,
                slm.get_multi_ptr<sycl::access::decorated::no>().get());
    }
  }
};

template <typename F>
auto dispatch_m(int M, F&& f) {
  switch (M) {
    case 1: return f(std::integral_constant<int, 1>{});
    case 2: return f(std::integral_constant<int, 2>{});
    case 3: return f(std::integral_constant<int, 3>{});
    case 4: return f(std::integral_constant<int, 4>{});
    case 8: return f(std::integral_constant<int, 8>{});
    default: throw std::runtime_error("persistent: M must be 1..4 or 8");
  }
}

// f(M, WGS) for the built work-group sizes: 128 and 512 for every M, 1024 for M <= 2 (128
// registers only, and more token rows spill).
template <typename F>
auto dispatch_mw(int M, int wgs, F&& f) {
  return dispatch_m(M, [&](auto mc) {
    constexpr int Mv = decltype(mc)::value;
    switch (wgs) {
      case 128: return f(mc, std::integral_constant<int, 128>{});
      case 512: return f(mc, std::integral_constant<int, 512>{});
      case 1024:
        if constexpr (Mv <= 2) return f(mc, std::integral_constant<int, 1024>{});
        [[fallthrough]];
      default: throw std::runtime_error("persistent: work-group size must be 128, 512 or 1024 (1024 only for M <= 2)");
    }
  });
}

bool wgs_supported(int M, int wgs) { return wgs == 128 || wgs == 512 || (wgs == 1024 && M <= 2); }

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

}  // namespace

// ---- Program -------------------------------------------------------------------------------

namespace {
Operand plain_operand(const void* p, int ld, DType type) {
  Operand o{};
  o.ptr = p;
  o.ld = ld;
  o.type = static_cast<uint32_t>(type);
  o.parts = 1;
  return o;
}
}  // namespace

Program::Program(int M) : M_(M) {
  if (!(M >= 1 && M <= 4) && M != 8) throw std::runtime_error("persistent: M must be 1..4 or 8");
}

int Program::add_task(Task t, std::initializer_list<int> deps) {
  if (finalized_) throw std::runtime_error("persistent: program already finalized");
  if (deps.size() > static_cast<size_t>(kMaxDeps)) throw std::runtime_error("persistent: too many deps");
  const int id = static_cast<int>(tasks_.size());
  if (id >= 65535) throw std::runtime_error("persistent: too many tasks");
  t.ndeps = 0;
  for (int d : deps) {
    if (d < 0 || d >= id) throw std::runtime_error("persistent: dependency must be an earlier task");
    t.dep[t.ndeps++] = static_cast<uint32_t>(d);
  }
  t.M = M_;
  tasks_.push_back(t);
  return id;
}

int Program::gemv(const GemvDesc& d, std::initializer_list<int> deps) {
  Task t{};
  t.op = static_cast<uint32_t>(Op::Gemv);
  t.K = d.K;
  t.N = d.N;
  t.bn = d.bn;
  t.bk = d.bk;
  t.ld_out = d.ldo ? d.ldo : d.N;
  t.out_type = static_cast<uint32_t>(d.out_type);
  t.x = plain_operand(d.x, d.ldx ? d.ldx : d.K, d.x_type);
  t.w = d.w;
  t.scale = d.scale;
  t.out = d.out;
  if (d.K % 128 || d.N % 128 || !d.x || !d.w || !d.scale || !d.out)
    throw std::runtime_error("persistent: gemv needs K, N multiples of 128 and all pointers");
  if (d.norm_defer && !d.norm_gamma) throw std::runtime_error("persistent: gemv norm_defer needs norm_gamma");
  if (d.norm_gamma) {
    if (d.x_type != DType::BF16 || d.norm_d <= 0 || d.norm_d % 1024 || d.K % d.norm_d || d.K / d.norm_d > 4)
      throw std::runtime_error("persistent: gemv fused norm needs bf16 x, norm_d % 1024 == 0, K / norm_d <= 4");
    if (d.norm_defer) t.flags |= kTaskNormDefer;
    t.gamma = d.norm_gamma;
    t.norm_d = static_cast<uint32_t>(d.norm_d);
    t.eps = d.norm_eps;
  }
  if (d.residual) {
    if (d.out_type != DType::BF16) throw std::runtime_error("persistent: gemv fused residual needs bf16 out");
    if (d.defer) throw std::runtime_error("persistent: gemv defer cannot be combined with a fused residual");
    t.y = plain_operand(d.residual, d.ldr ? d.ldr : d.N, DType::BF16);
  }
  if (d.defer) t.flags |= kTaskDefer;
  return add_task(t, deps);
}

int Program::rmsnorm(const RmsNormDesc& d, std::initializer_list<int> deps) {
  Task t{};
  t.op = static_cast<uint32_t>(Op::RmsNorm);
  t.N = d.D;
  t.K = d.groups;
  t.ld_out = d.ldo ? d.ldo : d.D * d.groups;
  t.x = plain_operand(d.x, d.ldx ? d.ldx : d.D * d.groups, DType::BF16);
  t.gamma = d.gamma;
  t.out = d.out;
  t.eps = d.eps;
  if (d.D % (kWg * 8) || d.D > 4096 || d.groups < 1) throw std::runtime_error("persistent: rmsnorm D");
  return add_task(t, deps);
}

int Program::add(const AddDesc& d, std::initializer_list<int> deps) {
  Task t{};
  t.op = static_cast<uint32_t>(Op::Add);
  t.N = d.D;
  t.ld_out = d.ldo ? d.ldo : d.D;
  t.x = plain_operand(d.a, d.lda ? d.lda : d.D, DType::BF16);
  t.y = plain_operand(d.b, d.ldb ? d.ldb : d.D, DType::BF16);
  t.out = d.out;
  t.bn = d.tile ? d.tile : 2048;  // columns per tile
  if (t.bn != 256 && t.bn != 512 && t.bn != 1024 && t.bn != 2048)
    throw std::runtime_error("persistent: add tile must be 256, 512, 1024 or 2048 columns");
  if (d.D % t.bn) throw std::runtime_error("persistent: add D must be a multiple of the tile width");
  return add_task(t, deps);
}

int Program::nop(int tiles, std::initializer_list<int> deps) {
  Task t{};
  t.op = static_cast<uint32_t>(Op::Nop);
  t.ntiles = static_cast<uint32_t>(tiles);
  return add_task(t, deps);
}

namespace {
bool gemv_tile_ok(int K, int N, int bn, int bk, int wgs) {
  if (bn != 128 && bn != 256 && bn != 512 && bn != 1024) return false;
  if (N % bn || bk <= 0 || K % bk) return false;
  const int rg = wgs / (bn / 16);
  // 128 lanes: whole 8-row chunks per lane; wider groups: any whole number of rows per lane
  if (bk % (wgs == kWg ? rg * 8 : rg)) return false;
  if (bk / rg > 256) return false;
  return (bn / 128) * bk <= 8 * wgs;  // scaled x copies fit the staging area
}

// XMX tile (M >= 4): S = bn / 16 strips over NSG = wgs / 16 sub-groups (S <= NSG), KP = NSG / S
// K parts of whole 128-row blocks, and SLM for A [8][bk] bf16 plus double B buffers per
// sub-group within the GEMV area (8 * wgs * 4 floats).
bool xmx_tile_ok(int K, int N, int bn, int bk, int wgs) {
  const int nsg = wgs / 16;
  if (bn < 128 || bn % 128 || N % bn || bk <= 0 || K % bk) return false;
  const int S = bn / 16;
  if (S > nsg) return false;
  const int kp = nsg / S;
  if (bk % (kp * 128)) return false;
  return 4 * bk + 256 * nsg <= 32 * wgs;
}

// Rough cost model (ns) to pick a GEMV tile for nwg work-groups: waves of tiles, each paying a
// fixed latency plus its bytes at the per-WG share of DRAM bandwidth, plus the split-K fixup.
// A deferred split-K GEMV has no fixup; instead each consumer load sums ks fp32 slices from L2,
// charged CROCINFER_DEFER_PART_NS per slice (a guess until measured; tile overrides bypass the model).
#ifndef CROCINFER_WG_BW
#define CROCINFER_WG_BW 48.0
#endif
#ifndef CROCINFER_DEFER_PART_NS
#define CROCINFER_DEFER_PART_NS 60.0
#endif
double gemv_cost(int M, int K, int N, int bn, int bk, int nwg, bool defer, int wgs) {
  const double tiles = static_cast<double>(N / bn) * (K / bk);
  const double waves = std::ceil(tiles / nwg);
  double bw_wg = 585.0 / std::min<double>(nwg, tiles);  // bytes per ns per WG
  // One work-group cannot pull the whole device bandwidth: wide groups are capped at
  // CROCINFER_WG_BW bytes/ns per 1024 lanes (a guess until tune measures it; 128-lane groups keep the
  // uncapped phase 1a model so their tile choice stays comparable).
  if (wgs > kWg) bw_wg = std::min(bw_wg, CROCINFER_WG_BW * wgs / 1024.0);
  const double t_tile = 700.0 + static_cast<double>(bn) * bk / bw_wg + 40.0 * std::ceil(bk / (wgs / (bn / 16)) / 8.0);
  const int ks = K / bk;
  double fix = 0.0;
  if (ks > 1) fix = defer ? CROCINFER_DEFER_PART_NS * ks : 900.0 + ks * (bn * 4.0 * M) / 64.0;
  return waves * t_tile + fix;
}
}  // namespace

void Program::finalize(int nwg, size_t scratch_floats, int wgs) {
  if (finalized_) throw std::runtime_error("persistent: finalize twice");
  if (nwg < 1) throw std::runtime_error("persistent: nwg < 1");
  if (!wgs_supported(M_, wgs)) throw std::runtime_error("persistent: unsupported work-group size");
  nwg_ = nwg;
  wgs_ = wgs;
  scratch_floats_ = scratch_floats;
  ncnt_ = 0;
  const int T = static_cast<int>(tasks_.size());
  // ancestors, for the scratch reuse and deferred-input checks
  const int words = (T + 63) / 64;
  std::vector<uint64_t> anc(static_cast<size_t>(T) * words, 0);
  auto is_anc = [&](int i, int j) { return ((anc[static_cast<size_t>(i) * words + j / 64] >> (j % 64)) & 1) != 0; };
  // Split-K scratch regions in a ring. A region dies when a later region overlaps it; that later
  // task must be ordered (by the DAG) after the region's producer and after every task that reads
  // the region as a deferred input.
  struct Region { int task; size_t lo, hi; bool dead; std::vector<int> readers; };
  std::vector<Region> regions;
  std::vector<int> region_of(T, -1);
  // Outputs written so far, in program order (element (m, c) at base + (m * ld + c) * esize).
  struct Write { int task; uintptr_t base; int ld, cols, esize; };
  std::vector<Write> writes;
  auto esize_of = [](uint32_t type) { return type == static_cast<uint32_t>(DType::F32) ? 4 : 2; };
  // Dataflow bookkeeping: data sources of each task input (producer, column offset of the
  // input's column 0 in the producer's output, or a whole-task wait), whole-task waits, and the
  // memory reads / regular writes still to be ordered against later writers.
  struct Src { int slot, task; long coff; bool full; };
  std::vector<std::vector<Src>> srcs(T);
  std::vector<std::vector<int>> fulldeps(T);
  struct Extent { int task; uintptr_t lo, hi; };
  std::vector<Extent> live_reads, live_writes;
  // Bind input `o` (slot 0 = x, 1 = y; cols per row) of task i: if its latest writer is a
  // deferred split-K GEMV, point it at that GEMV's partial slices.
  auto bind = [&](int i, Operand& o, int cols, int slot) {
    if (o.ptr == nullptr) return;
    const int es = esize_of(o.type);
    const uintptr_t rb = reinterpret_cast<uintptr_t>(o.ptr);
    const uintptr_t re = rb + (static_cast<size_t>(M_ - 1) * o.ld + cols) * es;
    bool partial_regular = false;  // a newer regular writer covers part of the range
    bool scratch = false;
    for (size_t k = writes.size(); k-- > 0;) {
      const Write& w = writes[k];
      const uintptr_t we = w.base + (static_cast<size_t>(M_ - 1) * w.ld + w.cols) * w.esize;
      if (!(rb < we && w.base < re)) continue;
      const bool contained = w.ld == o.ld && w.esize == es && rb >= w.base && (rb - w.base) % es == 0 &&
                             (rb - w.base) / es + cols <= static_cast<uintptr_t>(w.cols);
      const Task& pt = tasks_[w.task];
      const bool deferred = region_of[w.task] >= 0 && (pt.flags & kTaskDefer) != 0;
      if (!deferred) {
        srcs[i].push_back({slot, w.task, contained ? static_cast<long>((rb - w.base) / es) : 0L, !contained});
        if (contained) break;  // real data
        partial_regular = true;
        continue;
      }
      if (!contained || partial_regular)
        throw std::runtime_error("persistent: " + describe_task(i) + " reads part of the deferred output of " +
                                 describe_task(w.task) + " (needs the same row stride and a column range inside it)");
      if (!dataflow_ && !is_anc(i, w.task))
        throw std::runtime_error("persistent: " + describe_task(i) + " reads the deferred output of " +
                                 describe_task(w.task) + " without depending on it");
      Region& r = regions[region_of[w.task]];
      if (r.dead)
        throw std::runtime_error("persistent: deferred partials of " + describe_task(w.task) +
                                 " overwritten before " + describe_task(i) + " reads them (grow the ring)");
      const size_t off = (rb - w.base) / es;
      if (off % 8) throw std::runtime_error("persistent: deferred input of " + describe_task(i) + " not 8-aligned");
      o.ptr = reinterpret_cast<const void*>(r.lo + off);  // scratch offset until upload()
      o.ld = pt.N;
      o.pstride = static_cast<uint64_t>(M_) * pt.N;
      o.parts = static_cast<uint32_t>(pt.K / pt.bk);
      o.flags = kOpScratch | (pt.out_type == static_cast<uint32_t>(DType::BF16) ? kOpRoundBf16 : 0u);
      o.type = static_cast<uint32_t>(DType::F32);
      if (pt.flags & kTaskNormDefer) {  // slices weighted by the producer's 1/rms
        o.flags |= kOpNormW;
        o.ss = pt.ssbuf;  // scratch offset until upload()
        o.pnb = pt.N / pt.bn;
        o.pbn = pt.bn;
        o.coff = static_cast<int32_t>(off);
        o.groups = pt.K / static_cast<int>(pt.norm_d);
        o.nd = static_cast<int32_t>(pt.norm_d);
        o.pm = M_;
        o.eps = pt.eps;
      }
      if (r.readers.empty() || r.readers.back() != i) r.readers.push_back(i);
      srcs[i].push_back({slot, w.task, static_cast<long>(off), false});
      scratch = true;
      break;
    }
    if (!scratch) live_reads.push_back({i, rb, re});
  };
  // Dataflow: task i writes [lo, hi): wait for every earlier reader and regular writer of it.
  auto order_write = [&](int i, uintptr_t lo, uintptr_t hi) {
    for (auto* list : {&live_reads, &live_writes}) {
      std::vector<Extent> keep;
      for (const Extent& e : *list) {
        if (e.task != i && e.lo < hi && lo < e.hi) fulldeps[i].push_back(e.task);
        if (!(e.task != i && lo <= e.lo && e.hi <= hi)) keep.push_back(e);  // fully covered: ordered by i
      }
      *list = std::move(keep);
    }
    live_writes.push_back({i, lo, hi});
  };
  size_t cursor = 0;
  for (int i = 0; i < T; ++i) {
    Task& t = tasks_[i];
    for (uint32_t d = 0; d < t.ndeps; ++d) {
      const int dj = static_cast<int>(t.dep[d]);
      for (int w = 0; w < words; ++w) anc[static_cast<size_t>(i) * words + w] |= anc[static_cast<size_t>(dj) * words + w];
      anc[static_cast<size_t>(i) * words + dj / 64] |= uint64_t(1) << (dj % 64);
    }
    switch (static_cast<Op>(t.op)) {
      case Op::Gemv:
        bind(i, t.x, t.K, 0);
        bind(i, t.y, t.N, 1);
        break;
      case Op::RmsNorm: bind(i, t.x, t.N * t.K, 0); break;
      case Op::Add:
        bind(i, t.x, t.N, 0);
        bind(i, t.y, t.N, 1);
        break;
      default: break;
    }
    switch (static_cast<Op>(t.op)) {
      case Op::Gemv: {
        const bool defer = (t.flags & kTaskDefer) != 0;
        // XMX for M >= 4 when enabled and x is bf16-valued (bf16, or partials of a bf16 output)
        const bool x_bf16 = t.x.type == static_cast<uint32_t>(DType::BF16) || (t.x.flags & kOpRoundBf16);
        const bool ndefer = (t.flags & kTaskNormDefer) != 0;
        bool xmx = xmx_ && M_ >= 4 && x_bf16 && !ndefer;
        if (xmx && t.bn != 0 && t.bk != 0) xmx = xmx_tile_ok(t.K, t.N, t.bn, t.bk, wgs);
        if (xmx && t.bn == 0) {
          bool any = false;
          for (int bn : {128, 256, 512, 1024})
            for (int bk = 128; bk <= t.K; bk += 128) any = any || xmx_tile_ok(t.K, t.N, bn, bk, wgs);
          xmx = any;
        }
        if (xmx) t.flags |= kTaskXmx;
        auto tile_ok = [&](int bn, int bk) {
          if (ndefer && static_cast<int>(t.norm_d) % bk) return false;  // a slice inside one norm group
          return xmx ? xmx_tile_ok(t.K, t.N, bn, bk, wgs) : gemv_tile_ok(t.K, t.N, bn, bk, wgs);
        };
        if (t.bn == 0 || t.bk == 0) {
          double best = 1e30;
          for (int bn : {128, 256, 512, 1024})
            for (int bk = 64; bk <= t.K; bk += 64)
              if (tile_ok(bn, bk)) {
                const double c = gemv_cost(M_, t.K, t.N, bn, bk, nwg, defer, wgs);
                if (c < best) {
                  best = c;
                  t.bn = bn;
                  t.bk = bk;
                }
              }
          if (best >= 1e30) throw std::runtime_error("persistent: no GEMV tile for " + describe_task(i));
        } else if (!tile_ok(t.bn, t.bk)) {
          throw std::runtime_error("persistent: bad GEMV tile for " + describe_task(i));
        }
        const int nb = t.N / t.bn, ks = t.K / t.bk;
        t.ntiles = static_cast<uint32_t>(nb * ks);
        if (ks > 1) {
          if (defer) {
            t.units = t.ntiles;  // every tile completes on its own
          } else {
            t.units = static_cast<uint32_t>(nb);
            t.cnt_off = ncnt_;
            ncnt_ += static_cast<uint32_t>(nb);
          }
          const size_t pfl = align_up(static_cast<size_t>(ks) * M_ * t.N, 64);
          const size_t need = pfl + (ndefer ? align_up(static_cast<size_t>(ks) * nb * M_, 64) : 0);
          if (need > scratch_floats) throw std::runtime_error("persistent: scratch ring too small");
          if (cursor + need > scratch_floats) cursor = 0;
          const size_t lo = cursor, hi = cursor + need;
          for (Region& r : regions)
            if (!r.dead && r.lo < hi && lo < r.hi) {
              if (dataflow_) {  // wait for the region's producer and readers
                fulldeps[i].push_back(r.task);
                for (int rd : r.readers) fulldeps[i].push_back(rd);
              } else {
                bool ordered = is_anc(i, r.task);
                for (int rd : r.readers) ordered = ordered && is_anc(i, rd);
                if (!ordered)
                  throw std::runtime_error("persistent: scratch ring reuse not ordered by the DAG at " +
                                           describe_task(i) + " (grow the ring)");
              }
              r.dead = true;
            }
          region_of[i] = static_cast<int>(regions.size());
          regions.push_back({i, lo, hi, false, {}});
          t.partial = reinterpret_cast<float*>(lo);  // offset until upload()
          t.ssbuf = ndefer ? reinterpret_cast<float*>(lo + pfl) : nullptr;
          cursor = hi;
        } else {
          t.units = t.ntiles;
          t.partial = nullptr;
          t.ssbuf = nullptr;
        }
        writes.push_back({i, reinterpret_cast<uintptr_t>(t.out), t.ld_out, t.N, esize_of(t.out_type)});
        t.nblk = static_cast<uint32_t>(nb);
        break;
      }
      case Op::RmsNorm:
        t.ntiles = static_cast<uint32_t>(M_ * t.K);
        t.units = t.ntiles;
        writes.push_back({i, reinterpret_cast<uintptr_t>(t.out), t.ld_out, t.N * t.K, 2});
        t.nblk = static_cast<uint32_t>(t.K);
        break;
      case Op::Add:
        t.ntiles = static_cast<uint32_t>(M_ * (t.N / t.bn));
        t.units = t.ntiles;
        writes.push_back({i, reinterpret_cast<uintptr_t>(t.out), t.ld_out, t.N, 2});
        t.nblk = static_cast<uint32_t>(t.N / t.bn);
        break;
      default:
        if (t.ntiles < 1) throw std::runtime_error("persistent: nop needs tiles");
        t.units = t.ntiles;
        t.nblk = 1;
        break;
    }
    t.blk_target = t.units / t.nblk;
    if (dataflow_) {
      // memory written by this task (deferred split-K GEMVs only write scratch)
      const bool mem_write = !(t.op == static_cast<uint32_t>(Op::Gemv) && region_of[i] >= 0 && (t.flags & kTaskDefer));
      if (t.op != static_cast<uint32_t>(Op::Nop) && mem_write) {
        const Write& w = writes.back();
        order_write(i, w.base, w.base + (static_cast<size_t>(M_ - 1) * w.ld + w.cols) * w.esize);
      }
      // declared edges that are not data sources stay whole-task waits
      for (uint32_t d = 0; d < t.ndeps; ++d) {
        bool data = false;
        for (const Src& sr : srcs[i]) data = data || sr.task == static_cast<int>(t.dep[d]);
        if (!data) fulldeps[i].push_back(static_cast<int>(t.dep[d]));
      }
    }
    if (t.ntiles >= 65536) throw std::runtime_error("persistent: too many tiles in " + describe_task(i));
  }
  for (Task& t : tasks_)
    for (uint32_t d = 0; d < t.ndeps; ++d) t.dep_units[d] = tasks_[t.dep[d]].units;

  items_.clear();
  for (int i = 0; i < T; ++i)
    for (uint32_t k = 0; k < tasks_[i].ntiles; ++k) items_.push_back((static_cast<uint32_t>(i) << 16) | k);

  entries_.clear();
  item_deps_.clear();
  ndfc_ = 0;
  if (dataflow_) {
    for (Task& t : tasks_) {
      t.blk_off = ndfc_;
      ndfc_ += t.nblk + 1;
    }
    // column width of one done block of a task's output
    auto blk_width = [&](const Task& p) {
      return p.op == static_cast<uint32_t>(Op::RmsNorm) ? p.N : p.op == static_cast<uint32_t>(Op::Nop) ? 1 << 30 : p.bn;
    };
    std::vector<uint64_t> ent;  // (counter << 32) | target
    for (int i = 0; i < T; ++i) {
      const Task& t = tasks_[i];
      std::vector<int> full = fulldeps[i];
      for (const Src& sr : srcs[i])
        if (sr.full) full.push_back(sr.task);
      std::sort(full.begin(), full.end());
      full.erase(std::unique(full.begin(), full.end()), full.end());
      for (uint32_t tile = 0; tile < t.ntiles; ++tile) {
        ent.clear();
        for (int f : full) ent.push_back((static_cast<uint64_t>(tasks_[f].blk_off + tasks_[f].nblk) << 32) | tasks_[f].nblk);
        for (const Src& sr : srcs[i]) {
          if (sr.full || std::binary_search(full.begin(), full.end(), sr.task)) continue;
          // this tile's input columns [lo, hi) of the operand
          long lo = 0, hi = 0;
          switch (static_cast<Op>(t.op)) {
            case Op::Gemv: {
              const int nb = t.N / t.bn, nbi = static_cast<int>(tile) % nb, ksi = static_cast<int>(tile) / nb;
              if (sr.slot == 0) { lo = static_cast<long>(ksi) * t.bk; hi = lo + t.bk; }
              else { lo = static_cast<long>(nbi) * t.bn; hi = lo + t.bn; }
              break;
            }
            case Op::RmsNorm: {
              const int gi = static_cast<int>(tile) % t.K;
              lo = static_cast<long>(gi) * t.N;
              hi = lo + t.N;
              break;
            }
            case Op::Add: {
              const int part = static_cast<int>(tile) % (t.N / t.bn);
              lo = static_cast<long>(part) * t.bn;
              hi = lo + t.bn;
              break;
            }
            default: lo = 0; hi = 1; break;
          }
          const Task& p = tasks_[sr.task];
          const long W = blk_width(p);
          const long b0 = std::max(0L, (lo + sr.coff) / W), b1 = std::min<long>(p.nblk - 1, (hi + sr.coff - 1) / W);
          for (long b = b0; b <= b1; ++b) ent.push_back((static_cast<uint64_t>(p.blk_off + b) << 32) | p.blk_target);
        }
        std::sort(ent.begin(), ent.end());
        ent.erase(std::unique(ent.begin(), ent.end()), ent.end());
        if (ent.size() > 255) throw std::runtime_error("persistent: too many dataflow waits in " + describe_task(i));
        const size_t off = entries_.size() / 2;
        if (off >= (size_t(1) << 24)) throw std::runtime_error("persistent: too many dataflow wait entries");
        for (uint64_t e : ent) {
          entries_.push_back(static_cast<uint32_t>(e >> 32));
          entries_.push_back(static_cast<uint32_t>(e));
        }
        item_deps_.push_back(static_cast<uint32_t>(off << 8 | ent.size()));
      }
    }
  }
  // static: round robin over the global order
  std::vector<std::vector<uint32_t>> per(nwg);
  for (size_t j = 0; j < items_.size(); ++j) per[j % nwg].push_back(items_[j]);
  finalized_ = true;
  set_static_schedule(per);
}

void Program::set_static_schedule(const std::vector<std::vector<uint32_t>>& per_wg) {
  if (!finalized_ || static_cast<int>(per_wg.size()) != nwg_) throw std::runtime_error("persistent: schedule size");
  // validate: each list increasing in the global order, union covers every item once
  std::vector<uint8_t> seen(items_.size(), 0);
  auto gpos = [&](uint32_t item) -> int64_t {
    auto itr = std::lower_bound(items_.begin(), items_.end(), item);  // items_ is sorted (task, tile)
    if (itr == items_.end() || *itr != item) return -1;
    return itr - items_.begin();
  };
  sched_off_.assign(nwg_ + 1, 0);
  sched_.clear();
  sched_deps_.clear();
  for (int w = 0; w < nwg_; ++w) {
    int64_t prev = -1;
    for (uint32_t item : per_wg[w]) {
      const int64_t p = gpos(item);
      if (p < 0 || p <= prev || seen[p]) throw std::runtime_error("persistent: bad static schedule");
      seen[p] = 1;
      prev = p;
      sched_.push_back(item);
      if (dataflow_) sched_deps_.push_back(item_deps_[p]);
    }
    sched_off_[w + 1] = static_cast<uint32_t>(sched_.size());
  }
  if (sched_.size() != items_.size()) throw std::runtime_error("persistent: static schedule misses items");
}

size_t Program::off_items() const { return align_up(tasks_.size() * sizeof(Task), 64); }
size_t Program::off_sched_off() const { return off_items() + align_up(items_.size() * 4, 64); }
size_t Program::off_sched() const { return off_sched_off() + align_up((nwg_ + 1) * 4, 64); }
size_t Program::off_entries() const { return off_sched() + align_up(items_.size() * 4, 64); }
size_t Program::off_item_deps() const { return off_entries() + align_up(entries_.size() * 4, 64); }
size_t Program::off_sched_deps() const { return off_item_deps() + align_up(item_deps_.size() * 4, 64); }
size_t Program::plan_bytes() const { return off_sched_deps() + align_up(sched_deps_.size() * 4, 64); }
size_t Program::state_off_cnt() const { return sizeof(Control) + tasks_.size() * kSub * kLine * 4; }
size_t Program::state_off_dfc() const { return state_off_cnt() + (ncnt_ + 1) * kLine * 4; }
size_t Program::state_bytes() const { return align_up(state_off_dfc() + (ndfc_ + 1) * kLine * 4, 64); }

void Program::upload(sycl::queue& q, void* plan_dev, float* scratch_dev) {
  if (!finalized_) throw std::runtime_error("persistent: upload before finalize");
  std::vector<uint8_t> blob(plan_bytes(), 0);
  std::vector<Task> dev_tasks = tasks_;
  for (Task& t : dev_tasks) {
    if (t.op == static_cast<uint32_t>(Op::Gemv) && t.K / t.bk > 1) {
      t.partial = scratch_dev + reinterpret_cast<size_t>(t.partial);
      if (t.flags & kTaskNormDefer) t.ssbuf = scratch_dev + reinterpret_cast<size_t>(t.ssbuf);
    }
    for (Operand* o : {&t.x, &t.y})
      if (o->flags & kOpScratch) {
        o->ptr = scratch_dev + reinterpret_cast<size_t>(o->ptr);
        if (o->flags & kOpNormW) o->ss = scratch_dev + reinterpret_cast<size_t>(o->ss);
        o->flags &= ~kOpScratch;
      }
  }
  std::memcpy(blob.data(), dev_tasks.data(), dev_tasks.size() * sizeof(Task));
  std::memcpy(blob.data() + off_items(), items_.data(), items_.size() * 4);
  std::memcpy(blob.data() + off_sched_off(), sched_off_.data(), sched_off_.size() * 4);
  std::memcpy(blob.data() + off_sched(), sched_.data(), sched_.size() * 4);
  if (!entries_.empty()) std::memcpy(blob.data() + off_entries(), entries_.data(), entries_.size() * 4);
  if (!item_deps_.empty()) std::memcpy(blob.data() + off_item_deps(), item_deps_.data(), item_deps_.size() * 4);
  if (!sched_deps_.empty()) std::memcpy(blob.data() + off_sched_deps(), sched_deps_.data(), sched_deps_.size() * 4);
  q.memcpy(plan_dev, blob.data(), blob.size()).wait();
}

uint64_t Program::weight_bytes() const {
  uint64_t b = 0;
  for (const Task& t : tasks_)
    if (t.op == static_cast<uint32_t>(Op::Gemv))
      b += static_cast<uint64_t>(t.K) * t.N + static_cast<uint64_t>(t.K / 128) * (t.N / 128) * 4;
  return b;
}

std::string Program::describe_task(int i) const {
  const Task& t = tasks_[i];
  char buf[200];
  switch (static_cast<Op>(t.op)) {
    case Op::Gemv:
      std::snprintf(buf, sizeof buf, "#%d gemv K=%d N=%d tile %dx%d tiles=%u%s%s%s", i, t.K, t.N, t.bn, t.bk,
                    t.ntiles, (t.flags & kTaskDefer) && t.bk && t.K / t.bk > 1 ? " deferred" : "",
                    (t.flags & kTaskXmx) ? " xmx" : "", (t.flags & kTaskNormDefer) ? " norm-deferred" : "");
      break;
    case Op::RmsNorm: std::snprintf(buf, sizeof buf, "#%d rmsnorm D=%d groups=%d", i, t.N, t.K); break;
    case Op::Add: std::snprintf(buf, sizeof buf, "#%d add D=%d tile %d", i, t.N, t.bn); break;
    default: std::snprintf(buf, sizeof buf, "#%d nop tiles=%u", i, t.ntiles); break;
  }
  std::string r = buf;
  if (t.x.parts > 1) r += " [x: sum of " + std::to_string(t.x.parts) + " partials]";
  if (t.y.parts > 1) r += " [" + std::string(t.op == static_cast<uint32_t>(Op::Add) ? "b" : "residual") + ": sum of " +
                          std::to_string(t.y.parts) + " partials]";
  return r;
}

std::string Program::describe_waits(size_t item) const {
  if (!dataflow_ || item >= item_deps_.size()) return "";
  std::string r;
  const uint32_t off = item_deps_[item] >> 8, n = item_deps_[item] & 0xFFu;
  for (uint32_t e = 0; e < n; ++e) {
    const uint32_t c = entries_[2 * (off + e)];
    for (size_t t = 0; t < tasks_.size(); ++t) {
      const Task& k = tasks_[t];
      if (c >= k.blk_off && c <= k.blk_off + k.nblk) {
        r += " t" + std::to_string(t) + (c == k.blk_off + k.nblk ? std::string(":all") : ":b" + std::to_string(c - k.blk_off));
        break;
      }
    }
  }
  return r;
}

// ---- launches ------------------------------------------------------------------------------

bool gemv_tile_valid(int K, int N, int bn, int bk, int wgs, bool xmx) {
  return xmx ? xmx_tile_ok(K, N, bn, bk, wgs) : gemv_tile_ok(K, N, bn, bk, wgs);
}

int max_resident_wgs(sycl::queue& q, int M, bool dynamic, int wgs) {
  return dispatch_mw(M, wgs, [&](auto mc, auto wc) {
    constexpr int Mv = decltype(mc)::value, W = decltype(wc)::value;
    return dynamic ? max_wgs_impl<Mv, true, W>(q) : max_wgs_impl<Mv, false, W>(q);
  });
}

bool device_has_clock(const sycl::device& d) { return d.has(sycl::aspect::ext_oneapi_clock_device); }

sycl::event run_persistent(sycl::queue& q, const Program& p, const DeviceBuffers& b, uint32_t epoch,
                           const LaunchOptions& o) {
  if (epoch == 0) throw std::runtime_error("persistent: epoch starts at 1");
  const char* plan = static_cast<const char*>(b.plan);
  char* state = static_cast<char*>(b.state);
  KArgs a;
  a.tasks = reinterpret_cast<const Task*>(plan);
  a.items = reinterpret_cast<const uint32_t*>(plan + p.off_items());
  a.sched_off = reinterpret_cast<const uint32_t*>(plan + p.off_sched_off());
  a.sched = reinterpret_cast<const uint32_t*>(plan + p.off_sched());
  a.nitems = static_cast<uint32_t>(p.num_items());
  a.nwg = static_cast<uint32_t>(p.nwg());
  a.epoch = epoch;
  a.spin_cap = o.spin_cap;
  a.l2_ahead = o.dynamic ? 0u : o.l2_ahead;
  a.dataflow = p.dataflow() ? 1u : 0u;
  a.entries = reinterpret_cast<const uint32_t*>(plan + p.off_entries());
  a.item_deps = reinterpret_cast<const uint32_t*>(plan + p.off_item_deps());
  a.sched_deps = reinterpret_cast<const uint32_t*>(plan + p.off_sched_deps());
  a.dfc = reinterpret_cast<uint32_t*>(state + p.state_off_dfc());
  a.ctl = reinterpret_cast<Control*>(state);
  a.done = reinterpret_cast<uint32_t*>(state + p.state_off_done());
  a.cnt = reinterpret_cast<uint32_t*>(state + p.state_off_cnt());
  a.stats = o.stats;
  const uint32_t nwg = a.nwg;
  if (!o.cooperative) {
    // Experiment only: an ordinary launch does NOT guarantee co-residency (it hung with 64-192
    // WGs on a 256-WG device); kept for the comparison in test_persistent.
    if (p.M() != 1 || o.stats || p.wgs() != kWg)
      throw std::runtime_error("persistent: non-cooperative launch only built for M=1, 128 lanes, no stats");
    return o.dynamic ? launch_persistent<1, true, false, false, kWg>(q, a, nwg)
                     : launch_persistent<1, false, false, false, kWg>(q, a, nwg);
  }
  return dispatch_mw(p.M(), p.wgs(), [&](auto mc, auto wc) {
    constexpr int Mv = decltype(mc)::value, W = decltype(wc)::value;
    if (o.stats) {
      return o.dynamic ? launch_persistent<Mv, true, true, true, W>(q, a, nwg)
                       : launch_persistent<Mv, false, true, true, W>(q, a, nwg);
    }
    return o.dynamic ? launch_persistent<Mv, true, false, true, W>(q, a, nwg)
                     : launch_persistent<Mv, false, false, true, W>(q, a, nwg);
  });
}

sycl::event run_per_op(sycl::queue& q, const Program& p, const DeviceBuffers& b,
                       std::vector<sycl::event>* events, const GemvLauncher& gemv) {
  if (gemv)
    for (const Task& t : p.tasks())
      if (t.op == static_cast<uint32_t>(Op::Gemv) && (t.flags & kTaskDefer))
        throw std::runtime_error("run_per_op: a GEMV launcher needs a program without deferred split-K");
  return dispatch_mw(p.M(), p.wgs(), [&](auto mc, auto wc) {
    constexpr int Mv = decltype(mc)::value, W = decltype(wc)::value;
    return per_op_impl<Mv, W>(q, p, b, events, gemv);
  });
}

sycl::event spin_probe(sycl::queue& q, Control* ctl, uint32_t* counter, uint32_t iters) {
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(64), cg);
    cg.parallel_for(sycl::nd_range<1>(kWg, kWg), SpinProbeKernel{ctl, counter, iters, slm});
  });
}

}  // namespace crocinfer::persistent

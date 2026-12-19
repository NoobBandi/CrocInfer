// SPDX-License-Identifier: Apache-2.0
// Device helpers shared by the model-glue kernels (gdn, gemv_bf16, moe_glue, sampling): bf16
// conversion with the reference's rounding, raw LSC fences for the last-arriver pattern, and
// order-preserving float keys. Private to src/kernels.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

// Address-space qualifiers. Pointers held in a kernel's parameter struct are generic to the device
// compiler, and every generic access is emitted as a global / SLM dispatch of 4-byte loads each
// followed by a wait (measured: a 16-byte load costs ~1 us in a latency chain). Accesses through
// G / L pointers compile to plain 16-byte LSC messages.
#ifdef __SYCL_DEVICE_ONLY__
#define CROCINFER_GLOBAL __attribute__((opencl_global))
#define CROCINFER_LOCAL __attribute__((opencl_local))
#else
#define CROCINFER_GLOBAL
#define CROCINFER_LOCAL
#endif

namespace crocinfer::kc {

template <typename T>
inline CROCINFER_GLOBAL T* G(T* p) {
  return (CROCINFER_GLOBAL T*)p;
}
template <typename T>
inline const CROCINFER_GLOBAL T* G(const T* p) {
  return (const CROCINFER_GLOBAL T*)p;
}
// 16-byte global load / store and typed global load / store.
template <typename T>
inline T ldg(const T* p) {
  return *G(p);
}
template <typename T>
inline void stg(T* p, const T& v) {
  *G(p) = v;
}

template <typename T>
using dev_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

constexpr int kCtrStride = 64;  // uint32 between counters: one 256 B L2 line each

inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }
inline uint16_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even
  return static_cast<uint16_t>(u >> 16);
}
inline float rbf(float v) { return bf16_to_float(float_to_bf16(v)); }  // round through bf16

// 8 bf16 (16 bytes) -> 8 floats.
inline void unpack8(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = bf16_lo(v[i]);
    f[2 * i + 1] = bf16_hi(v[i]);
  }
}
inline sycl::uint4 ld16(const void* p) { return ldg(reinterpret_cast<const sycl::uint4*>(p)); }
#ifdef __SYCL_DEVICE_ONLY__
inline sycl::uint4 ld16(const CROCINFER_GLOBAL void* p) { return *reinterpret_cast<const CROCINFER_GLOBAL sycl::uint4*>(p); }
#endif
// float4 / uint4 views of qualified pointers (keep the address space)
#define CROCINFER_G4(p) (*reinterpret_cast<CROCINFER_GLOBAL sycl::float4*>(p))
#define CROCINFER_CG4(p) (*reinterpret_cast<const CROCINFER_GLOBAL sycl::float4*>(p))
#define CROCINFER_GU4(p) (*reinterpret_cast<CROCINFER_GLOBAL sycl::uint4*>(p))
#define CROCINFER_L4(p) (*reinterpret_cast<CROCINFER_LOCAL sycl::float4*>(p))
#define CROCINFER_CL4(p) (*reinterpret_cast<const CROCINFER_LOCAL sycl::float4*>(p))

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
// Hardware exp2 / reciprocal (a few ulp in fp32): the results here are rounded to bf16 or feed fp32
// sums, and the precise library sequences cost several microseconds on a latency-bound chain.
inline float fast_sigmoid(float x) { return sycl::native::recip(1.0f + sycl::native::exp(-x)); }

// Work-group barrier that orders SLM only. sycl::group_barrier also fences global memory, which
// waits for every outstanding global load and store of the thread (measured: ~0.5-1 us per barrier
// while a state load or a scratch store is in flight).
inline void slm_barrier(sycl::nd_item<1> it) { it.barrier(sycl::access::fence_space::local_space); }

// Global stores of this thread performed in L2 / invalidate this Xe-core's L1 (see gemv_small.cpp).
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

// Last-arriver step: every lane has finished its global stores. Returns true in every lane of the
// work-group that arrived last at counter *ctr (out of `parties`); that work-group sees all the
// others' stores. The counter is reset for the next launch. No spinning.
inline bool last_arriver(sycl::nd_item<1> it, uint32_t* ctr, uint32_t parties) {
  auto grp = it.get_group();
  release_lanes();
  sycl::group_barrier(grp);
  uint32_t last = 0;
  if (it.get_local_id(0) == 0) {
    dev_atomic<uint32_t> c(*ctr);
    const uint32_t old = c.fetch_add(1u);
    last = old == parties - 1 ? 1u : 0u;
    if (last) c.store(0u);
  }
  last = sycl::group_broadcast(grp, last, 0);
  if (!last) return false;
  if (it.get_sub_group().get_group_linear_id() == 0) acquire_l1();
  sycl::group_barrier(grp);
  return true;
}

// Float -> uint32 key with the same order (larger float, larger key); NaN sorts above +inf.
inline uint32_t f2key(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float key2f(uint32_t k) {
  return sycl::bit_cast<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

}  // namespace crocinfer::kc

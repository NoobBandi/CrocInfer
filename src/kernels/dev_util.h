// SPDX-License-Identifier: Apache-2.0
// Private device helpers shared by the layer kernels (norms, hyper-connections, PLE, attention, QSA).
// Numerics follow the HF reference: activations are bf16 tensors, so every elementwise op rounds its
// result to bf16 (round to nearest even); reductions accumulate in fp32.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer::dev {

inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }
inline uint16_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (finite inputs)
  return static_cast<uint16_t>(u >> 16);
}
inline float rbf(float v) { return bf16_to_float(float_to_bf16(v)); }  // round through bf16

inline sycl::uint4 ld16(const void* p) { return *reinterpret_cast<const sycl::uint4*>(p); }
inline void st16(void* p, const sycl::uint4& v) { *reinterpret_cast<sycl::uint4*>(p) = v; }

// 8 bf16 (16 bytes) -> 8 floats.
inline void unpack8(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = bf16_lo(v[i]);
    f[2 * i + 1] = bf16_hi(v[i]);
  }
}
// 8 floats -> 8 bf16 (rounded).
inline sycl::uint4 pack8(const float* f) {
  sycl::uint4 v;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = static_cast<uint32_t>(float_to_bf16(f[2 * i])) | (static_cast<uint32_t>(float_to_bf16(f[2 * i + 1])) << 16);
  return v;
}

// e4m3 byte pair (bits 0-7 and 8-15 of w) -> two fp16 bit patterns holding value * 2^-8 (exact for every
// e4m3 value, denormals included, because the exponent biases differ by 8). Callers fold the 256 in.
inline uint32_t e4m3x2_to_half2_bits(uint32_t w) {
  return ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
}
// 16 e4m3 bytes -> 16 floats (times 2^-8).
inline void decode16_e4m3(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = v[i];
    auto lo = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w));
    auto hi = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w >> 16));
    f[4 * i + 0] = static_cast<float>(lo[0]);
    f[4 * i + 1] = static_cast<float>(lo[1]);
    f[4 * i + 2] = static_cast<float>(hi[0]);
    f[4 * i + 3] = static_cast<float>(hi[1]);
  }
}

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

template <typename T>
using dev_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;
template <typename T>
using slm_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>;

// Fences as raw LSC instructions (see runtime/persistent.cpp): release_lanes() waits until this
// thread's global stores are performed in L2; acquire_l1() invalidates the Xe-core's L1.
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

// Segmented sum through SLM: every `seg` consecutive lanes (power of two, divides the work-group)
// sum their v; every lane gets its segment's total. slm needs one float per lane. Contains barriers:
// call from every lane of the work-group.
inline float seg_sum(const sycl::nd_item<1>& it, float* slm, float v, int seg) {
  const int lid = static_cast<int>(it.get_local_id(0));
  const int base = lid & ~(seg - 1), off = lid - base;
  slm[lid] = v;
  sycl::group_barrier(it.get_group());
  for (int s = seg >> 1; s > 0; s >>= 1) {
    if (off < s) slm[lid] += slm[lid + s];
    sycl::group_barrier(it.get_group());
  }
  const float r = slm[base];
  sycl::group_barrier(it.get_group());  // slm reusable on return
  return r;
}

}  // namespace crocinfer::dev

// SPDX-License-Identifier: Apache-2.0
// C ABI over crocinfer::gemv_small (include/crocinfer/gemv_c.h).
#include "crocinfer/gemv_c.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>

#include "crocinfer/gemv_small.h"

#define CROCINFER_API extern "C" __attribute__((visibility("default")))

namespace {

namespace gs = crocinfer::gemv_small;

struct Entry {
  gs::Config c;
  bool ok[2];  // check() passes with block scales / per-column scales
  size_t scratch_floats, counter_words;
};

thread_local std::string g_err;

// Per-(M, K, N) config, computed once. Lookups take a mutex (uncontended: tens of ns).
const Entry* entry(int M, int K, int N) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, Entry> cache;
  if (M < 1 || M > 8 || K <= 0 || N <= 0 || K >= (1 << 28) || N >= (1 << 28)) return nullptr;
  const uint64_t key = (static_cast<uint64_t>(M) << 56) | (static_cast<uint64_t>(K) << 28) | static_cast<uint64_t>(N);
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  Entry e{};
  e.c = gs::choose(M, K, N);
  gs::Desc d;
  d.M = M;
  d.K = K;
  d.N = N;
  for (int v = 0; v < 2; ++v) {
    d.scale_per_col = v == 1;
    e.ok[v] = gs::check(d, e.c).empty();
  }
  e.scratch_floats = e.ok[0] || e.ok[1] ? gs::scratch_floats(d, e.c) : 0;
  e.counter_words = e.ok[0] || e.ok[1] ? gs::counter_words(d, e.c) : 0;
  return &cache.emplace(key, e).first->second;
}

bool aligned(const void* p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

}  // namespace

CROCINFER_API int crocinfer_gemv_supported(int M, int K, int N, int scale_per_col) {
  try {
    const Entry* e = entry(M, K, N);
    return e && e->ok[scale_per_col ? 1 : 0] ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

CROCINFER_API size_t crocinfer_gemv_scratch_bytes(int max_M, int K, int N) {
  try {
    size_t b = 0;
    for (int m = 1; m <= max_M && m <= 8; ++m)
      if (const Entry* e = entry(m, K, N)) b = std::max(b, e->scratch_floats * 4);
    return b;
  } catch (...) {
    return 0;
  }
}

CROCINFER_API size_t crocinfer_gemv_counter_bytes(int max_M, int K, int N) {
  try {
    size_t b = 0;
    for (int m = 1; m <= max_M && m <= 8; ++m)
      if (const Entry* e = entry(m, K, N)) b = std::max(b, e->counter_words * 4);
    return b;
  } catch (...) {
    return 0;
  }
}

CROCINFER_API int crocinfer_gemv(void* sycl_queue, int M, int K, int N, const void* x_bf16, int ldx, const void* w_fp8,
                     const float* scale, int scale_per_col, void* out, int ldo, int out_f32, void* scratch,
                     void* counters) {
  try {
    const Entry* e = entry(M, K, N);
    if (!e || !e->ok[scale_per_col ? 1 : 0]) return CROCINFER_GEMV_UNSUPPORTED;
    if (!sycl_queue || !x_bf16 || !w_fp8 || !scale || !out || !aligned(w_fp8, 64) || !aligned(x_bf16, 16) ||
        !aligned(out, 16) || !aligned(scale, 16) || ldx < K || ldo < N || ldx % 8 != 0 || ldo % 8 != 0 ||
        (e->scratch_floats && (!scratch || !aligned(scratch, 64))) ||
        (e->counter_words && (!counters || !aligned(counters, 64)))) {
      g_err = "crocinfer_gemv: null or misaligned pointer, or bad leading dimension";
      return CROCINFER_GEMV_BAD_ARG;
    }
    sycl::queue& q = *static_cast<sycl::queue*>(sycl_queue);
    if (!q.is_in_order()) {
      g_err = "crocinfer_gemv: the queue must be in order";
      return CROCINFER_GEMV_BAD_ARG;
    }
    gs::Desc d;
    d.M = M;
    d.K = K;
    d.N = N;
    d.x = static_cast<const uint16_t*>(x_bf16);
    d.ldx = ldx;
    d.w = static_cast<const uint8_t*>(w_fp8);
    d.scale = scale;
    d.scale_per_col = scale_per_col != 0;
    d.out = out;
    d.out_f32 = out_f32 != 0;
    d.ldo = ldo;
    gs::run(q, d, e->c, static_cast<float*>(scratch), static_cast<uint32_t*>(counters));
    return CROCINFER_GEMV_OK;
  } catch (const std::exception& ex) {
    g_err = ex.what();
    return CROCINFER_GEMV_ERROR;
  } catch (...) {
    g_err = "crocinfer_gemv: unknown exception";
    return CROCINFER_GEMV_ERROR;
  }
}

CROCINFER_API const char* crocinfer_gemv_describe(int M, int K, int N) {
  thread_local std::string s;
  try {
    const Entry* e = entry(M, K, N);
    if (!e) return "unsupported";
    gs::Desc d;
    d.M = M;
    d.K = K;
    d.N = N;
    s = gs::describe(e->c) + " ks" + std::to_string(gs::k_slices(d, e->c)) + " " +
        std::to_string(gs::num_wgs(d, e->c)) + "wg";
    return s.c_str();
  } catch (...) {
    return "error";
  }
}

CROCINFER_API const char* crocinfer_gemv_last_error(void) { return g_err.c_str(); }

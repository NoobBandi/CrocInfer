// SPDX-License-Identifier: Apache-2.0
// C ABI for crocinfer::gemv_small, for loading from another runtime (e.g. Python ctypes in vLLM):
//   y[M, N] = x[M, K] (bf16) @ W[K, N] (fp8 e4m3, row major) * scale
// with scale per output column ([N] fp32, scale_per_col = 1) or per 128 x 128 block
// ([K/128, N/128] fp32, scale_per_col = 0). The config is gemv_small::choose(M, K, N), cached per
// shape.
//
// crocinfer_gemv() only submits kernels to the given sycl::queue: no allocation, no wait, no host sync,
// so it can be recorded into a SYCL graph (torch XPUGraph) and replayed. The queue must be in
// order. `scratch` and `counters` may be shared by every call in a process as long as the calls run
// one after another on in-order queues / graphs (each call leaves its counters at zero again);
// counters are zeroed once by the caller. Size them with the *_bytes functions for the largest
// shape and M.
//
// Pointer rules: w 64 B aligned; x, out, scale 16 B aligned; ldx and ldo multiples of 8 elements.
// No function throws.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CROCINFER_GEMV_OK 0
#define CROCINFER_GEMV_UNSUPPORTED 1  // shape / M / scale mode not supported (see crocinfer_gemv_supported)
#define CROCINFER_GEMV_BAD_ARG 2      // null or misaligned pointer, bad leading dimension
#define CROCINFER_GEMV_ERROR 3        // exception while submitting (message: crocinfer_gemv_last_error)

// 1 if the chosen config of (M, K, N) runs with this scale mode, else 0. M is 1..8.
int crocinfer_gemv_supported(int M, int K, int N, int scale_per_col);
// Scratch (fp32 partial slices) and counter bytes that cover every M = 1..max_M of the shape.
size_t crocinfer_gemv_scratch_bytes(int max_M, int K, int N);
size_t crocinfer_gemv_counter_bytes(int max_M, int K, int N);
// Submit y = x @ W * scale to *(sycl::queue*)sycl_queue. out is bf16 (out_f32 = 0) or fp32.
int crocinfer_gemv(void* sycl_queue, int M, int K, int N, const void* x_bf16, int ldx, const void* w_fp8,
             const float* scale, int scale_per_col, void* out, int ldo, int out_f32, void* scratch,
             void* counters);
// Human-readable config of (M, K, N), e.g. "xmx32x128/t16 ks1 64wg" (static storage per thread).
const char* crocinfer_gemv_describe(int M, int K, int N);
// Message of the last CROCINFER_GEMV_ERROR / CROCINFER_GEMV_BAD_ARG on this thread ("" if none).
const char* crocinfer_gemv_last_error(void);

#ifdef __cplusplus
}
#endif

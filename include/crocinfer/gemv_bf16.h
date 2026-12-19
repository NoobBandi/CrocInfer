// SPDX-License-Identifier: Apache-2.0
// Decode GEMV for the BF16 nn.Linear weights that stay unquantised in the Qwen4 FP8 checkpoint
// (hyper-connection down/inject, PLE key/value projections):
//   y[M, N] = x[M, K] (bf16) @ W[N, K]^T (bf16, the checkpoint's row-major [out, in] layout), M = 1..8
//
// Geometry: K is split into slices of 512; a work-group of 256 lanes covers one slice of 32 rows,
// 8 lanes per row, and every lane issues its 8 loads of 16 bytes before touching any of them (the
// x slice is staged in SLM meanwhile). Rows are summed in SLM; slices are summed by the last
// arriving work-group of a row group (self-resetting counters, zeroed once by the caller), in slice
// order, so results are deterministic. The epilogue rounds like the HF Linear (fp32 sum -> bf16)
// and can apply the hyper-connection activations directly.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace crocinfer {

enum class RowGemvEpilogue : int {
  Bf16 = 0,    // out[m, n] = bf16(y)
  HcDown = 1,  // rows < n_main: act[m, n] = bf16(silu(bf16(bf16(y) / hc)))           (bf16, ld n_main)
               // rows >= n_main: inj[m, n - n_main] = 2 * sigmoid(bf16(bf16(y) / hc)) (fp32 holding bf16 values)
};

struct RowGemvDesc {
  int M = 1, K = 0, N = 0;
  const uint16_t* x = nullptr;  // [M, ldx] bf16
  int ldx = 0;
  const uint16_t* w = nullptr;  // [N, K] bf16 (rows of K contiguous)
  // Optional second weight for rows >= n_split (lets one launch cover down + inject): row n reads
  // w2[(n - n_split) * K]. n_split = N when unused.
  const uint16_t* w2 = nullptr;
  int n_split = 0;
  RowGemvEpilogue epi = RowGemvEpilogue::Bf16;
  uint16_t* out = nullptr;  // Bf16: [M, ldo]; HcDown: act [M, n_split]
  int ldo = 0;
  float* inj = nullptr;     // HcDown: [M, N - n_split]
  float hc = 4.0f;          // HcDown divisor (hc_count)
};

// Rows per work-group and K per slice (fixed geometry).
constexpr int kRowGemvRows = 32;
constexpr int kRowGemvSlice = 512;

const char* row_gemv_check(const RowGemvDesc& d);
size_t row_gemv_part_floats(const RowGemvDesc& d);    // fp32 partial scratch
size_t row_gemv_counter_words(const RowGemvDesc& d);  // uint32 counters, zero once before first use
sycl::event row_gemv(sycl::queue& q, const RowGemvDesc& d, float* part, uint32_t* counters);

}  // namespace crocinfer

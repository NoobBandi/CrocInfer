// SPDX-License-Identifier: Apache-2.0
// Prefill-sized projection y[M, N] = x[M, K] (bf16) @ W[K, N] for the pack's KN weights, M of any
// size (meant for M > 8; decode sizes use gemv_small / gemv_kn through linear()):
//   - FP8 e4m3 with a per-output-column fp32 scale: weights decoded in registers to fp16 (exact, the
//     same bit transform as gemv_small), fp16 DPAS, fp32 accumulate. x is converted bf16 -> fp16 once
//     by a pre-pass into the workspace, in the K order the weight decode produces (per 16: the 8 even
//     then the 8 odd);
//   - BF16: bf16 x bf16 DPAS, fp32 accumulate.
// Every thread computes an RM x NC tile over the whole K, or with few tiles (small M x N, large K) over
// a K slice whose partial sums a second kernel adds in slice order (deterministic); the threads of a
// work-group take consecutive row tiles of one column tile, so its weight tile is shared through L1.
// Weights and x are read with 2D block loads (rows past M and columns past N read as zero and are not
// stored).
//
// Requirements (check() names the one that fails): N % 16 == 0, K % 16 == 0, the weight row pitch
// (N bytes for FP8, 2N for BF16) at least 64 bytes and a multiple of 16, w 64-byte aligned, ldx % 8 == 0,
// x 64-byte aligned for BF16 (2D loads) or 16 for FP8, out 16-byte aligned with 16-byte row pitch.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

namespace crocinfer::gemm {

enum Out : int { kBf16 = 0, kF32 = 1, kF32Round = 2 };  // kF32Round: bf16-rounded values stored as fp32
// Optional activation of the bf16 epilogue, applied to the rounded projection (as a bf16 tensor would be)
// and rounded again: kGeluTanh = gelu(approximate="tanh"), kGeluErf = exact gelu.
enum Act : int { kActNone = 0, kGeluTanh = 1, kGeluErf = 2 };

struct Desc {
  int M = 0, K = 0, N = 0;
  const uint16_t* x = nullptr;  // [M][ldx] bf16
  int ldx = 0;
  const void* w = nullptr;      // [K][N]: uint8_t e4m3 when scale != nullptr, else bf16
  const float* scale = nullptr; // [N] per output column (FP8)
  void* out = nullptr;          // [M][ldo] bf16 or fp32
  int ldo = 0;
  int out_mode = kBf16;
  void* ws = nullptr;           // FP8: workspace_bytes(M, K) bytes, 64-byte aligned (optional for BF16)
  size_t ws_bytes = 0;          // ws size; 0: workspace_bytes(M, K)
  // Epilogue for out_mode kBf16, in HF bf16 order: y = bf16(acc * scale + bias); y = bf16(act(y));
  // out = bf16(residual + y). residual may equal out (each element is read before it is written).
  const uint16_t* bias = nullptr;      // [N] bf16, 16-byte aligned
  int act = kActNone;
  const uint16_t* residual = nullptr;  // [M][ldr] bf16, 16-byte aligned rows
  int ldr = 0;
  // Work order. 0: down M per column tile (every column tile re-reads all of x; good while x stays in
  // L2). > 0: bands of m_band row groups (64 rows each), every column tile of a band before the next
  // band, so a large x is read about once while W stays in L2.
  int m_band = 0;
};

// The FP8 pre-pass copy of x plus room for split-K partial sums (used when the output tiles alone would
// leave threads idle and the partials fit).
size_t workspace_bytes(int M, int K);

// "" when the shape is supported, else the reason.
std::string check(const Desc& d);
sycl::event run(sycl::queue& q, const Desc& d);

}  // namespace crocinfer::gemm

// SPDX-License-Identifier: Apache-2.0
// Prefill-sized projection y[M, N] = x[M, K] (bf16) @ W[K, N] for the pack's KN weights, M of any
// size (meant for M > 8; decode sizes use gemv_small / gemv_kn through linear()):
//   - FP8 e4m3 with a per-output-column fp32 scale: weights decoded in registers to fp16 (exact, the
//     same bit transform as gemv_small), fp16 DPAS, fp32 accumulate. x is converted bf16 -> fp16 once
//     by a pre-pass into the workspace, in the K order the weight decode produces (per 16: the 8 even
//     then the 8 odd);
//   - BF16: bf16 x bf16 DPAS, fp32 accumulate.
// Every thread computes an RM x NC tile over the whole K (no split-K, deterministic); the threads of a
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

namespace b70::gemm {

enum Out : int { kBf16 = 0, kF32 = 1, kF32Round = 2 };  // kF32Round: bf16-rounded values stored as fp32

struct Desc {
  int M = 0, K = 0, N = 0;
  const uint16_t* x = nullptr;  // [M][ldx] bf16
  int ldx = 0;
  const void* w = nullptr;      // [K][N]: uint8_t e4m3 when scale != nullptr, else bf16
  const float* scale = nullptr; // [N] per output column (FP8)
  void* out = nullptr;          // [M][ldo] bf16 or fp32
  int ldo = 0;
  int out_mode = kBf16;
  void* ws = nullptr;           // FP8: workspace_bytes(M, K) bytes, 64-byte aligned
};

size_t workspace_bytes(int M, int K);

// "" when the shape is supported, else the reason.
std::string check(const Desc& d);
sycl::event run(sycl::queue& q, const Desc& d);

}  // namespace b70::gemm

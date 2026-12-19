// SPDX-License-Identifier: Apache-2.0
// Decode GEMV with BF16 weights as an ordinary kernel (eager or inside a SYCL graph):
//   y[M, N] = x[M, K] (bf16) @ W[K, N] (bf16, row major = the pack's `kn` layout), fp32 accumulate,
//   y bf16 or fp32, for the M = 1 .. 8 token rows of a decode or verify step.
//
// Two paths (Config::xmx):
//   XMX (N % 16 == 0, N >= 32, K % 32 == 0): ESIMD. A hardware thread owns nc columns x kt rows; its
//     weights arrive as 2D block loads of 32 rows x 32 columns (VNNI transform: dword (g, n) holds
//     rows 2g, 2g + 1 of column n, which is exactly a bf16 DPAS B operand), all issued before the
//     first DPAS. x is the DPAS A operand as stored (bf16), so there is no conversion at all.
//     A work-group is tpw threads on consecutive K ranges of one column group (summed in SLM in
//     thread order); ks = K / (kt * tpw) work-groups per column group sum their partial slices
//     [ks][Mp][N] through the last arriver (self-resetting counters, one 256 B line each) or a
//     second kernel, always in slice order. M = 1, 2, 4, 8 run as such; 3 runs as 4 and 5 .. 7 as 8
//     (extra rows read row M - 1 and are never stored).
//   SIMT skinny (N a power of two <= 64, K * N % 8 == 0): for the shapes too narrow for 2D block
//     loads (2048 x 1, 8192 x 4, 2048 x 16, 2048 x 32). The weight is read as a flat array of
//     16-byte chunks spread over many work-groups (every load issued first); a lane always sees the
//     same columns, so lanes are summed by a transpose-reduce butterfly (the vector of M x 8 sums
//     halves at every sub-group step) and SLM, work-groups by the last arriver, in a fixed order.
// Measured on card 1 (tests/test_gemv_kn.cpp, docs/PACK.md): 85-102% of the 585 GB/s read floor on
// 2048 x 2048 and larger, 69-83% on the 4 MB HC shapes, ~2 us per skinny call; faster than
// row_gemv's [N, K] layout on every per-rank dense shape at M = 1, 4 and 8.
// Both paths are deterministic (bit-identical between runs and between the two XMX reductions).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace crocinfer::gemv_kn {

enum class Reduce : int { LastArriver = 0, TwoKernel = 1 };

struct Desc {
  int M = 1, K = 0, N = 0;
  const uint16_t* x = nullptr;  // [M, K] bf16, row stride ldx (elements, multiple of 8), 16 B aligned
  int ldx = 0;
  const uint16_t* w = nullptr;  // [K, N] bf16 row major, 64 B aligned
  void* out = nullptr;          // [M, N], row stride ldo
  bool out_f32 = false;         // else bf16 (round to nearest even)
  bool out_round = false;       // out_f32 only: store bf16-rounded values as fp32
  int ldo = 0;
};

struct Config {
  bool xmx = true;
  // XMX path
  int nc = 32;   // columns per thread: 16, 32 or 64
  int kt = 128;  // rows per thread: 32, 64, 128 or 256 (nc * kt <= 4096)
  int tpw = 4;   // threads per work-group: 1 .. 16
  Reduce reduce = Reduce::LastArriver;
  // SIMT skinny path
  int wgs = 128;  // lanes per work-group: 64, 128, 256 or 512
  int rpl = 2;    // 16-byte chunks per lane: 1, 2 or 4
};

// Empty string when the pair is supported, else the reason.
std::string check(const Desc& d, const Config& c);
// Tuned default for the shape (tests/test_gemv_kn.cpp `sweep`).
Config choose(int M, int K, int N);
std::string describe(const Config& c);

int padded_m(int M);  // rows the kernel runs: 1, 2, 4 or 8
int k_slices(const Desc& d, const Config& c);  // XMX: K / (kt * tpw); SIMT: work-groups
int num_wgs(const Desc& d, const Config& c);
// Scratch the caller provides: fp32 partials and self-resetting counters (zeroed once). Both may be
// shared by calls that run one after another (in-order queue or graph).
size_t scratch_floats(const Desc& d, const Config& c);
size_t counter_words(const Desc& d, const Config& c);

// Returns the last event; `events` (optional) receives every event of the call in order.
sycl::event run(sycl::queue& q, const Desc& d, const Config& c, float* scratch, uint32_t* counters,
                std::vector<sycl::event>* events = nullptr);

}  // namespace crocinfer::gemv_kn

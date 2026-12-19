// SPDX-License-Identifier: Apache-2.0
// Small-shape decode GEMV as an ordinary kernel (eager or inside a SYCL graph):
//   y[M, N] = x[M, K] (bf16) @ W[K, N] (fp8 e4m3, row major, fp32 scale per 128 x 128 block or
//   per output column)
// for the M token rows of a decode or speculative-verify step: M = 1, 2 or 4 with block scales,
// 1 .. 8 with per-column scales (XMX path; 3 runs as 4 and 5 .. 7 as 8 with the extra rows masked).
//
// Small GEMVs are latency bound: at ~585 GB/s and ~450 ns DRAM latency about 260 KB must be in
// flight to stream at full rate, which is the size of a whole 2048 x 128 matrix. The kernel
// therefore spreads every matrix over many work-groups (wide split-K) and has each lane issue all
// of its weight loads (RPL rows of 16 or 32 bytes) before it touches any of them; the block scale
// and the x slice are fetched alongside.
//
// Geometry (Config): a work-group of WGS lanes covers BN columns and BK = (WGS / (BN / CW)) * RPL
// rows; lane (c, r) owns CW columns of RPL consecutive rows (one block scale per lane). Lanes are
// summed inside the work-group (sub-group shuffles, then SLM), the K slices across work-groups:
//   LastArriver (default): every work-group stores its fp32 partial, bumps a per-column-block
//     counter, and the last one to arrive sums the slices in slice order and writes y. The counter
//     resets itself, so counters are zeroed once by the caller. Deterministic.
//   TwoKernel: partials, then a second kernel sums them in slice order. Deterministic.
//   Atomic (experiment only): fp32 atomic adds into an fp32 y that run() zeroes first; the order
//     of the additions varies between runs, so results are NOT bit-reproducible.
// Optional fusions: input RMSNorm over groups of norm_d elements of every x row (each work-group
// computes 1/rms from the whole row, which is in L2; same numerics as a separate norm kernel:
// x normalised, times gamma, rounded to bf16), and a residual add in the epilogue
// (out = bf16(residual + bf16(y)); out may alias residual).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace crocinfer::gemv_small {

// Defer (XMX path): no reduction in this kernel; y stays as ks fp32 slices [ks][M][N] in scratch and
// the consumer sums them while loading its x (Desc::xp), behind its own weight loads.
enum class Reduce : int { LastArriver = 0, TwoKernel = 1, Atomic = 2, Defer = 3 };

struct Desc {
  int M = 1, K = 0, N = 0;
  const uint16_t* x = nullptr;  // [M, K] bf16, row stride ldx
  int ldx = 0;
  const uint8_t* w = nullptr;    // [K, N] fp8 e4m3
  const float* scale = nullptr;  // [K / 128, N / 128], or [N] with scale_per_col
  // Per-output-channel scale (vLLM's dense FP8): y[m, n] = scale[n] * sum_k x[m, k] * w[k, n],
  // applied in the epilogue of every K slice. Relaxes the XMX path's N % 128 to N % nc (N >= 64).
  bool scale_per_col = false;
  void* out = nullptr;           // [M, N], row stride ldo
  bool out_f32 = false;          // else bf16
  bool out_round = false;        // out_f32 only: store bf16-rounded values as fp32
  int ldo = 0;
  const uint16_t* norm_gamma = nullptr;  // optional input RMSNorm: gamma [K] bf16
  int norm_d = 0;                        // group size: K % norm_d == 0, norm_d % 512 == 0, K / norm_d <= 4
  float norm_eps = 1e-6f;
  const uint16_t* residual = nullptr;    // optional, bf16 out only: out = bf16(residual + bf16(y))
  int ldr = 0;
  // XMX path: x given as the fp32 slices of a deferred producer instead of `x`: element (m, k) is
  // the in-order sum over q < xp_parts of xp[q * xp_stride + m * ldx + k], rounded to bf16 when
  // xp_round (the producer's output type was bf16). Not combinable with the fused norm.
  const float* xp = nullptr;
  int xp_parts = 0;
  size_t xp_stride = 0;
  bool xp_round = true;
  uint64_t* debug_ts = nullptr;  // instrumentation (env CROCINFER_GS_DBG=16): [num_wgs][8] phase clocks
};

struct Config {
  int wgs = 256;  // lanes per work-group: 64, 128, 256 or 512
  int rpl = 8;    // rows per lane: 4, 8, 16 or 32
  int cw = 16;    // columns (bytes) per lane per row: 16, or 32 for M <= 2
  int bn = 256;   // columns per work-group: multiple of cw, N % bn == 0, bn / cw <= wgs
  Reduce reduce = Reduce::LastArriver;
  // XMX path (ESIMD, DPAS fp16 x fp16 -> fp32; x is converted to fp16): a hardware thread owns nc
  // columns x kt rows; a work-group is tpw threads on consecutive K ranges of one column group
  // (summed in SLM), ks = K / (kt * tpw) work-groups per column group. wgs / rpl / cw / bn unused.
  bool xmx = false;
  int nc = 64;   // 16, 32 or 64
  int kt = 128;  // 32, 64, 128 or 256 (256: nc <= 32)
  int tpw = 4;   // 1 .. 16
};

int rows_per_wg(const Config& c);         // BK
int k_slices(const Desc& d, const Config& c);
int num_wgs(const Desc& d, const Config& c);
// Empty string when the pair is supported, else the reason.
std::string check(const Desc& d, const Config& c);
// Tuned default for the shape (see tests/test_gemv_small.cpp `sweep`).
Config choose(int M, int K, int N);
std::string describe(const Config& c);

// Token rows the kernel runs for d.M (4 for 3 and 8 for 5 .. 7 with per-column scales, else M). Partials are
// laid out [ks][padded_m][N].
int padded_m(const Desc& d, const Config& c);
// Scratch the caller provides: fp32 partials and self-resetting counters (zeroed once). Both may be
// shared by any number of calls that run one after another (in-order queue or graph): every call
// leaves its counters at zero again, and no call reads partials written by an earlier one.
size_t scratch_floats(const Desc& d, const Config& c);
size_t counter_words(const Desc& d, const Config& c);

// Returns the last event; `events` (optional) receives every event of the call in order.
sycl::event run(sycl::queue& q, const Desc& d, const Config& c, float* scratch, uint32_t* counters,
                std::vector<sycl::event>* events = nullptr);

// ---- decomposition kernels (benchmarks) -----------------------------------------------------
// Empty kernel of nwg x wgs lanes.
sycl::event empty_kernel(sycl::queue& q, int nwg, int wgs);
// Reads `bytes` from p (and `sbytes` from s) and writes nothing unless the data hits a magic
// value: nwg x wgs lanes, every lane issues all of its loads (bpl bytes each) before using any.
// bytes must be a multiple of nwg * wgs * bpl with at most 32 loads per lane.
struct LoadCfg {
  int nwg = 128, wgs = 256, bpl = 16;
};
bool load_cfg_ok(size_t bytes, const LoadCfg& c);
sycl::event load_only(sycl::queue& q, const uint8_t* p, size_t bytes, const float* s, size_t sbytes, const LoadCfg& c,
                      uint32_t* sink);

}  // namespace crocinfer::gemv_small

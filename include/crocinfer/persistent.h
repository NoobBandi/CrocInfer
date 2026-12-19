// SPDX-License-Identifier: Apache-2.0
// Persistent "megakernel" runtime: one long-lived kernel runs a whole static task DAG (for
// example one decode step) with device-side scheduling, instead of one kernel launch per op.
//
// Model
//   * A Program is a list of tasks in topological order (a task may only depend on tasks added
//     before it). Every task is split into tiles; one tile is processed by one work-group.
//   * Items = (task, tile) pairs in a fixed global order: tasks in program order, tiles of a task
//     contiguous. Two schedules over that order are provided:
//       static : item i goes to work-group i % nwg, each work-group walks its own list;
//       dynamic: work-groups pop the next item from a device-memory atomic counter.
//     Both are deadlock free as long as every launched work-group is co-resident (an item only
//     waits on items earlier in the global order, and the earliest unfinished item can always run).
//     run_persistent() therefore launches at most max_resident_wgs() work-groups, as a
//     cooperative kernel: an ordinary launch does not guarantee co-residency even below the
//     maximum (measured: hangs with 64-192 of 256 WGs, bounded by the spin cap).
//   * Dependencies are task level: a task carries 16 done sub-counters in device memory (each on
//     its own line, since same-address atomics serialise in L2); "done unit" u (a tile, or a
//     column block of a split-K GEMV) bumps sub-counter u % 16. A waiting sub-group polls all 16
//     with one L1-bypassing gather and acquires after. Counters only grow: launch number `epoch`
//     (1, 2, ...) waits for epoch * units, so nothing is reset between launches.
//   * Every spin is bounded by an iteration cap. On timeout the work-group records an error in
//     device memory and exits; all other spinners poll that error word and exit too, so a broken
//     launch costs one cap, not one cap per task. Long device spins make the xe driver reset the
//     exec queue, so keep the cap at tens of milliseconds (calibrate with spin_probe()).
//
// Tasks (phase 1a)
//   * GEMV: y[M, N] = x[M, K] (bf16 or fp32) @ W[K, N] (fp8 e4m3, per 128x128 block fp32 scales),
//     y bf16 or fp32. Tiled as BN columns x BK rows; split-K partials go to scratch and the last
//     arriving tile of a column block reduces them in fixed order (deterministic). A deferred
//     split-K GEMV (GemvDesc::defer) skips that fixup: every tile completes on its own, y is never
//     written, and each consumer of y sums the partial slices in the same order while loading its
//     input -- bit-identical results, one fewer serial step (atomic + reload + store) per GEMV.
//   * RMSNorm over rows of D (optionally G groups per token row), bf16 in/out, bf16 gamma.
//     For M >= 4 a GEMV can run as an XMX tile (bf16 DPAS on exactly decoded weights, block
//     scales applied per 128-row block in fp32; Program::set_xmx).
//   * Residual add, bf16.
//   * Nop (scheduling microbenchmarks).
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; nothing here allocates
// device memory. The caller provides the plan blob, the state blob (zeroed once) and scratch.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace crocinfer::persistent {

constexpr int kWg = 128;      // default work-items per work-group (8 sub-groups of 16); see finalize()
constexpr int kMaxDeps = 4;   // per task; join more through a Nop task

enum class Op : uint32_t { Nop = 0, Gemv = 1, RmsNorm = 2, Add = 3 };
enum class DType : uint32_t { BF16 = 0, F32 = 1 };

struct GemvDesc {
  const void* x = nullptr;  // [M, K] row stride ldx elements
  DType x_type = DType::BF16;
  int ldx = 0;
  const uint8_t* w = nullptr;    // [K, N] fp8 e4m3, row major
  const float* scale = nullptr;  // [K/128, N/128]
  void* out = nullptr;           // [M, N] row stride ldo elements
  DType out_type = DType::BF16;
  int ldo = 0;
  int K = 0, N = 0;
  int bn = 0, bk = 0;  // tile override (0 = choose for the launch width at finalize())
  // Optional fusions (remove a task and a dependency edge each):
  //   input RMSNorm: x (bf16) is normalised per token row over groups of norm_d elements
  //   (K % norm_d == 0, norm_d % 1024 == 0, K / norm_d <= 4), times norm_gamma [K], rounded to
  //   bf16 -- the same numerics as a separate rmsnorm task.
  //   residual: out = bf16(residual + bf16(x @ W)) (bf16 out; may alias residual).
  const uint16_t* norm_gamma = nullptr;
  int norm_d = 0;
  float norm_eps = 1e-6f;
  const uint16_t* residual = nullptr;
  int ldr = 0;
  // Deferred split-K reduction (no effect when the chosen tile has K / bk == 1). The output is
  // left as fp32 partials in scratch; finalize() rebinds every later task input that reads `out`
  // (same row stride, column range inside [0, N), 8-element aligned) to those partials, and keeps
  // the scratch alive until the last such reader. `out` itself is then NOT written: callers must
  // not read it on the host. Not combinable with `residual`.
  bool defer = false;
  // Deferred input norm (requires norm_gamma; SIMT tiles only): instead of normalising x before
  // the GEMV, a tile computes sum_k (x_k * gamma_k) W_k over its K slice together with the slice's
  // sum of x^2, and 1/rms (per token row and norm group) multiplies the slice results where the
  // split-K partials are summed (fixup, or the consumer of a deferred GEMV). A tile then needs only
  // its own K slice of x, not the whole vector. Numerics: x * gamma is not rounded to bf16 and
  // 1/rms is applied to fp32 sums, so results differ from norm_gamma alone at rounding level.
  // Tiles are chosen with norm_d % bk == 0 (every slice inside one norm group).
  bool norm_defer = false;
};

struct RmsNormDesc {
  const uint16_t* x = nullptr;      // token row m, group g at x + m*ldx + g*D
  int ldx = 0;
  const uint16_t* gamma = nullptr;  // [groups * D] bf16
  uint16_t* out = nullptr;          // out + m*ldo + g*D
  int ldo = 0;
  int D = 0;       // multiple of 1024, <= 4096
  int groups = 1;  // rows per token
  float eps = 1e-6f;
};

struct AddDesc {  // out = a + b (out may alias a)
  const uint16_t* a = nullptr;
  int lda = 0;
  const uint16_t* b = nullptr;
  int ldb = 0;
  uint16_t* out = nullptr;
  int ldo = 0;
  int D = 0;     // multiple of the tile width
  int tile = 0;  // columns per tile (per token row): 256, 512, 1024 or 2048 (0 = 2048)
};

// Operand flags.
constexpr uint32_t kOpRoundBf16 = 1;  // round the sum of the partial slices to bf16
constexpr uint32_t kOpScratch = 2;    // ptr is a float offset into scratch until upload()
constexpr uint32_t kOpNormW = 4;      // partial slices weighted by a deferred norm's 1/rms (ss)
// Task flags.
constexpr uint32_t kTaskDefer = 1;    // Gemv: deferred split-K reduction
constexpr uint32_t kTaskXmx = 2;      // Gemv: XMX (bf16 DPAS) tile, M >= 4
constexpr uint32_t kTaskNormDefer = 4;  // Gemv: deferred input norm (GemvDesc::norm_defer)

// Task input: element (m, c) is at ptr + m * ld + c. Inputs produced by a deferred split-K GEMV
// have parts > 1: the value is the in-order fp32 sum of the slices ptr + q * pstride (q < parts),
// rounded to bf16 when the producer's output type was bf16.
// With kOpNormW (producer had a deferred input norm) slice q is weighted by 1/rms of its norm
// group: rsqrt(sum of ss over the group's slices / nd + eps), ss = per-slice sums of x^2 laid out
// [parts][pnb][M] (pnb column blocks of pbn columns; this operand starts at producer column coff).
struct Operand {
  const void* ptr;
  uint64_t pstride;
  int32_t ld;
  uint32_t type;   // DType of the stored elements (F32 for partial slices)
  uint32_t parts;
  uint32_t flags;  // kOp*
  const float* ss;
  int32_t pnb, pbn, coff, groups;
  int32_t nd, pm;
  float eps;
  uint32_t opad;
};

// Device task record. Internal layout, built by Program.
struct Task {
  uint32_t op;
  uint32_t ntiles;
  uint32_t units;   // done-counter increments that complete the task in one launch
  uint32_t ndeps;
  uint32_t dep[kMaxDeps];
  uint32_t dep_units[kMaxDeps];
  int32_t M, K, N, bn, bk, ld_out;  // Add: D in N; RmsNorm: D in N, groups in K
  uint32_t out_type, cnt_off, norm_d, flags;  // cnt_off: first split-K column counter; flags kTask*
  float eps, fpad[3];                          // Gemv: eps of the fused input norm
  // Dataflow mode: output column blocks (GEMV: bn columns, norm: one group, add: one tile width),
  // each with a done counter at blk_off + b that reaches blk_target per launch; the counter at
  // blk_off + nblk counts completed blocks (task complete at nblk per launch).
  uint32_t nblk, blk_off, blk_target, bpad;
  Operand x;              // Gemv x, RmsNorm x, Add a
  Operand y;              // Add b, Gemv fused residual (ptr == nullptr: none)
  const uint16_t* gamma;  // RmsNorm, Gemv fused norm
  const uint8_t* w;
  const float* scale;
  void* out;
  float* partial;         // split-K scratch, ks * M * N floats
  float* ssbuf;           // deferred norm with split-K: slice sums of x^2 [ks][N / bn][M]
};

struct DeviceBuffers {
  void* plan = nullptr;      // Program::plan_bytes(), filled by Program::upload()
  void* state = nullptr;     // Program::state_bytes(), zeroed once before epoch 1
  float* scratch = nullptr;  // Program::scratch_bytes()
};

// Per work-group counters of an instrumented launch. The B70 runtime does not expose a device
// clock to SYCL (aspect ext_oneapi_clock_device is false), so wait time is measured in spin
// iterations; spin_probe() gives the time of one iteration.
struct WgStats {
  uint32_t items;    // items processed
  uint32_t spins;    // dependency spin iterations (excluding the first, satisfied, check)
  uint32_t stalls;   // dependency waits that had to spin at least once
  uint32_t pad;
};

// Control words at the start of the state blob.
struct Control {
  uint32_t error;     // 0 = ok, 1 = dependency spin timed out
  uint32_t err_task;
  uint32_t err_wg;
  uint32_t err_value; // counter value seen at timeout
  uint32_t pad[12];
  uint32_t head[16];  // dynamic queue counter, own 64 B line
};

class Program {
 public:
  explicit Program(int M);  // tokens per step, 1..4 or 8

  int gemv(const GemvDesc& d, std::initializer_list<int> deps = {});
  int rmsnorm(const RmsNormDesc& d, std::initializer_list<int> deps = {});
  int add(const AddDesc& d, std::initializer_list<int> deps = {});
  int nop(int tiles, std::initializer_list<int> deps = {});

  // Choose GEMV tiles for nwg work-groups of `wgs` lanes, place split-K scratch (ring of
  // `scratch_floats`, reuse checked against the DAG) and build both schedules. Throws
  // std::runtime_error on bad input.
  // wgs: 128 (several work-groups per Xe-core), 512 or 1024 (1024: M <= 2 only). A 1024-lane group
  // fills an Xe-core: one dependency poller per core, larger tiles, x staged once per core.
  // RMSNorm and add tiles keep their 128-lane shapes (the extra lanes idle).
  void finalize(int nwg, size_t scratch_floats = size_t(4) << 20, int wgs = kWg);

  // M >= 4: run GEMVs whose x is bf16-valued as XMX (bf16 DPAS) tiles where a valid XMX tile
  // exists (see gemv_tile_valid). Call before finalize(). Results differ from the SIMT tiles only
  // in the order of fp32 additions.
  void set_xmx(bool on) { xmx_ = on; }

  // Dataflow scheduling (call before finalize()). Dependencies are derived from the data instead
  // of the declared task edges: a tile waits only for the producer column blocks that hold the
  // input columns it reads (a GEMV tile: its K slice of x), plus whole-task waits for write-after-
  // read / write-after-write hazards and scratch reuse. Declared edges that are not data producers
  // stay whole-task waits. Updating a buffer in place therefore waits for all its readers; rotate
  // buffers to avoid that.
  void set_dataflow(bool on) { dataflow_ = on; }
  bool dataflow() const { return dataflow_; }

  // Static schedule override: item order per work-group (for microbenchmarks). Each list must be
  // a subsequence of the global item order; together they must cover every item once.
  void set_static_schedule(const std::vector<std::vector<uint32_t>>& per_wg);

  size_t plan_bytes() const;
  size_t state_bytes() const;
  size_t scratch_bytes() const { return scratch_floats_ * sizeof(float); }
  void upload(sycl::queue& q, void* plan_dev, float* scratch_dev);

  int M() const { return M_; }
  int nwg() const { return nwg_; }
  int wgs() const { return wgs_; }
  size_t num_tasks() const { return tasks_.size(); }
  size_t num_items() const { return items_.size(); }
  const std::vector<Task>& tasks() const { return tasks_; }
  uint64_t weight_bytes() const;  // GEMV weight + scale bytes read per launch
  std::string describe_task(int i) const;

  // Internal layout of the plan blob (offsets in bytes).
  size_t off_items() const;
  size_t off_sched_off() const;
  size_t off_sched() const;
  size_t state_off_done() const { return sizeof(Control); }
  size_t state_off_cnt() const;

 private:
  int add_task(Task t, std::initializer_list<int> deps);
  int M_;
  int nwg_ = 0;
  int wgs_ = kWg;
  bool xmx_ = false;
  bool dataflow_ = false;
  bool finalized_ = false;
  size_t scratch_floats_ = 0;
  uint32_t ncnt_ = 0;
  std::vector<Task> tasks_;
  std::vector<uint32_t> items_;      // global order, (task << 16) | tile
  std::vector<uint32_t> sched_off_;  // nwg + 1
  std::vector<uint32_t> sched_;      // static per-WG lists, concatenated
  // dataflow: wait entries (counter index, target per launch) and per item (off << 8 | count)
  std::vector<uint32_t> entries_;
  std::vector<uint32_t> item_deps_;   // by global item
  std::vector<uint32_t> sched_deps_;  // by static schedule position
  uint32_t ndfc_ = 0;                 // dataflow counters
 public:
  size_t off_entries() const;
  size_t off_item_deps() const;
  size_t off_sched_deps() const;
  size_t state_off_dfc() const;
  size_t num_wait_entries() const { return entries_.size() / 2; }
  // Dataflow: what item `item` (global order) waits for, as text ("t12:b3" block, "t5:all").
  std::string describe_waits(size_t item) const;
};

// True when (bn, bk) is a GEMV tile the kernels support for this K x N and work-group size (xmx:
// as an XMX tile).
bool gemv_tile_valid(int K, int N, int bn, int bk, int wgs = kWg, bool xmx = false);

// Largest number of co-resident work-groups for the persistent kernel of this M and work-group
// size (Level Zero max-cooperative-group-count query through sycl_ext_oneapi_launch_queries).
int max_resident_wgs(sycl::queue& q, int M, bool dynamic, int wgs = kWg);

struct LaunchOptions {
  bool dynamic = false;
  uint32_t spin_cap = 1u << 16;  // iterations per dependency wait (see spin_probe)
  WgStats* stats = nullptr;      // device array [nwg]: instrumented kernel
  // Cooperative launch (use_root_sync -> zeCommandListAppendLaunchCooperativeKernel): the only
  // launch that guarantees all work-groups run concurrently. An ordinary launch of fewer WGs than
  // the device holds still hung (64-192 of 256), so false is for experiments only.
  bool cooperative = true;
  // Static schedule: every work-group keeps the GEMV tiles (weights and scales) of its next
  // `l2_ahead` items in flight towards L2 with destination-less loads, so DRAM streams ahead of
  // the dependency chain. 0 = off. L2 is 24 MB: keep l2_ahead * nwg * tile bytes well below.
  uint32_t l2_ahead = 0;
};

// One persistent launch of the whole program on q. epoch = 1, 2, ... for successive launches with
// the same state blob.
sycl::event run_persistent(sycl::queue& q, const Program& p, const DeviceBuffers& b, uint32_t epoch,
                           const LaunchOptions& o = {});

// Baseline: the same tiles, one kernel per task, ordered by the (in-order) queue. Usable inside
// a SYCL graph recording. Returns the last event; `events` (optional) receives one per task.
// `gemv` (optional) replaces the GEMV launches: it is called with the host task record (plain
// device pointers; programs with deferred split-K are not supported) and returns the event of the
// last kernel it submitted. Used to run the chain with crocinfer::gemv_small.
using GemvLauncher = std::function<sycl::event(sycl::queue&, const Task&)>;
sycl::event run_per_op(sycl::queue& q, const Program& p, const DeviceBuffers& b,
                       std::vector<sycl::event>* events = nullptr, const GemvLauncher& gemv = {});

// Spin-loop calibration: one work-group runs exactly `iters` iterations of the dependency spin on
// counters that never reach their target (then reports a timeout in *ctl, which is expected).
// `counter` must point to 4 KiB of device memory.
sycl::event spin_probe(sycl::queue& q, Control* ctl, uint32_t* counter, uint32_t iters);

bool device_has_clock(const sycl::device& d);

}  // namespace crocinfer::persistent

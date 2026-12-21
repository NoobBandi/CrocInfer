// SPDX-License-Identifier: Apache-2.0
// Two-card runtime foundation: one SYCL context over both B70s, one in-order queue per card, pack
// upload into device USM, the host-resident tensors (PLE n-gram table) in host USM, and the
// cross-card all-reduce through host USM.
//
// Everything runs in ONE process. No oneCCL, no IPC: both cards read and write the same host USM
// allocation (PCIe 4.0 x8 per card here). There are no PCIe atomics to the CPU on this board, so the
// all-reduce uses plain stores + system-scope LSC fences + per-work-group flags (probes/usm_allreduce:
// 7.1 us at 2 KiB, bit-exact).
#pragma once

#include <sycl/sycl.hpp>

#include <array>

#include <cstdint>
#include <string>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "io/pack_reader.h"

namespace crocinfer::rt {

inline constexpr int kWorld = 2;

struct Cluster {
  std::vector<sycl::device> dev;  // dev[r] serves tensor-parallel rank r
  sycl::context ctx;
  std::vector<sycl::queue> q;     // in-order, one per rank

  // Takes the first `world` Level Zero GPUs (ONEAPI_DEVICE_SELECTOR decides which are visible).
  explicit Cluster(int world = kWorld, bool profiling = false);
  int world() const { return static_cast<int>(dev.size()); }

  // Free device memory of rank r in bytes (Level Zero Sysman, enabled by the constructor), or
  // SIZE_MAX when the driver does not report it.
  size_t free_bytes(int r) const;
  // Throws unless rank r has `bytes` free (+ a margin), naming `what` and what holds the card. The xe
  // driver does not fail allocations past the card's memory: it spills them to system memory and the
  // engine then runs several times slower, so this is checked up front.
  void require_free(int r, size_t bytes, const std::string& what) const;
  // After a model is loaded: throws if a card has (almost) no memory left, i.e. allocations may have
  // spilled to system memory.
  void check_resident(const std::string& model) const;
  // "card 0 N MiB free, card 1 M MiB free" (empty when the driver does not report it), for load logs
  std::string free_summary() const;
};

// The message for a failed device allocation of `bytes` on rank `rank` by `who`: names the size and,
// for buffers that grow with the context (KV caches, scratch), suggests a smaller --capacity.
std::string device_alloc_error(const char* who, int rank, size_t bytes, bool capacity_hint = true);

// A tensor resident in device (or host) USM, with the pack metadata that describes it.
struct Tensor {
  const io::PackTensor* meta = nullptr;
  void* ptr = nullptr;
  template <typename T>
  T* as() const { return static_cast<T*>(ptr); }
};

// All tensors of one pack file, uploaded to one rank's device memory (or, for the host pack, left in
// the read-only file mapping for host code). Pointers stay valid for the lifetime of this object.
// The host pack is deliberately not host USM: an allocation that size is bound into both cards' GPU
// VMs, and when the kernel migrates or reclaims any of its pages (compaction, kswapd) the driver
// rebinds the whole range before the next submission, which stalled decode steps for 10-14 s.
class Weights {
 public:
  // Device pack: uploads every tensor to cluster.dev[rank]. Host pack: rank = -1, file mapping.
  Weights(Cluster& cluster, const std::string& pack_path, int rank);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  const io::PackFile& pack() const { return *pack_; }
  bool has(std::string_view name) const { return by_name_.count(std::string(name)) != 0; }
  const Tensor& get(std::string_view name) const;
  const Tensor& get(std::string_view name, pack::Layout layout, io::DType dtype) const;
  uint64_t bytes() const { return bytes_; }
  double upload_seconds() const { return upload_s_; }

 private:
  Cluster& cl_;
  int rank_;
  std::unique_ptr<io::PackFile> pack_;
  // Device packs: consecutive tensors grouped into allocations of at most kSegmentBytes (a tensor
  // larger than that gets its own). With one 19 GB device allocation, GEMVs replayed on L2-resident
  // weights ran 2-4x slower than on a copy in a small allocation (2026-12-16: HC inject 11.7 -> 2.9
  // us, HC down 16.5 -> 4.0 us; presumably translation reach). Decode, which streams the weights
  // from DRAM, measured the same either way (113.7 vs 113.9 tok/s).
  static constexpr uint64_t kSegmentBytes = 512ull << 20;
  std::vector<void*> segments_;
  uint64_t bytes_ = 0;
  double upload_s_ = 0;
  std::unordered_map<std::string, Tensor> by_name_;
};

// Cross-card all-reduce of fp32 partial sums (row-parallel projection outputs).
//
// Graph-safe: a call's kernel arguments never change between steps. Every call site in a decode step
// has its own exchange slot (`site`, 0..max_sites-1) and the step number comes from a per-rank device
// counter that end_step() increments on the device, so a captured SYCL graph can be replayed as is.
// Ordering argument: rank r can reach site s of step t+1 only after passing every later site of step
// t, each of which waits for the peer, and the peer publishes those only after reading slot s of step
// t (in-order queue). So one buffer per site suffices and the peer's flag is always t or t+1.
//
// Spins are bounded (max_spins, ~0.1-0.5 s) so a lost peer can never run into the xe job timeout; a
// timeout writes an error record that check() reports.
class AllReduce {
 public:
  AllReduce(Cluster& cluster, int max_elems = 8 * 2048, int max_sites = 128);
  ~AllReduce();
  AllReduce(const AllReduce&) = delete;
  AllReduce& operator=(const AllReduce&) = delete;

  // Sums `in` (fp32, n elements, n % 4 == 0) over both ranks. Writes the fp32 sum to out_f32 and/or
  // the bf16-rounded sum (round to nearest even) to out_bf16; either may be null. `in` may alias
  // out_f32. Must be called for both ranks with the same site.
  sycl::event run(int rank, int site, const float* in, float* out_f32, uint16_t* out_bf16, int n,
                  const std::vector<sycl::event>& deps = {});
  // Same with bf16 partials as input (summed in fp32); they cross the link as bf16 (half the bytes).
  sycl::event run_bf16in(int rank, int site, const uint16_t* in, float* out_f32, uint16_t* out_bf16, int n,
                         const std::vector<sycl::event>& deps = {});
  // Increments the rank's device step counter; call once per decode step after the last run().
  sycl::event end_step(int rank, const std::vector<sycl::event>& deps = {});
  // Rendezvous at `site` (its first flag line; do not also use the site for run()): returns on each
  // rank once both have reached it, with this rank's earlier host-USM writes visible to the peer.
  // One work-item; graph-safe like run().
  sycl::event barrier(int rank, int site, const std::vector<sycl::event>& deps = {});
  // Throws if any rank recorded a spin timeout.
  void check() const;
  void set_max_spins(uint32_t s) { max_spins_ = s; }

  int max_elems() const { return max_elems_; }

 private:
  template <typename TIn>
  sycl::event run_impl(int rank, int site, const TIn* in, float* out_f32, uint16_t* out_bf16, int n,
                       const std::vector<sycl::event>& deps);
  Cluster& cl_;
  int max_elems_, max_sites_, groups_max_;
  uint32_t max_spins_ = 1u << 20;
  float* data_ = nullptr;       // host USM [site][rank][max_elems]
  uint32_t* flags_ = nullptr;   // host USM [site][rank][groups][16]
  uint32_t* error_ = nullptr;   // host USM [rank][16]
  uint32_t* step_[kWorld] = {};  // device USM, one counter per rank
};

// All-reduce of large partials (prefill) on the copy engines, so that the transfer runs while the
// compute queues keep working (on other rows). Peer to peer when both cards can reach each other
// (CROCINFER_CX_P2P=0: never): send() copies this rank's partial straight into the peer's receive
// buffer once `dep` is done, one copy per partial. Otherwise through host memory: send() copies it
// into this rank's host slot (D2H) and post() copies the peer's slot into this rank's receive buffer
// (H2D) once the peer's send is done (a cross-device event dependency: nothing spins). reduce()
// sums both partials on the compute queue in a fixed order (rank 0's first, so both ranks get the
// same bits; the same bits as AllReduce) once both sends (and the post) are done; the caller may
// change `mine` after that sum. A receive buffer (and host slot) is reused only after its last
// reader is done, so any number of sites >= 1 works as a ring. Per site, call send() for both ranks
// before post() or reduce() for either. Each card has one copy engine, serving both directions in
// submission order: post each site right after its sends, so that a later send waiting for its
// producer does not hold the receive back.
class CopyExchange {
 public:
  CopyExchange(Cluster& cluster, size_t max_bytes, int sites);
  ~CopyExchange();
  CopyExchange(const CopyExchange&) = delete;
  CopyExchange& operator=(const CopyExchange&) = delete;

  void send(int rank, int site, const void* part, size_t bytes, const sycl::event& dep);
  void post(int rank, int site, size_t bytes);
  // n elements (n % 8 == 0) of fp32 partials
  sycl::event reduce(int rank, int site, const float* mine, uint16_t* out, int n);
  // the same into fp32 (the bits AllReduce::run writes to out_f32)
  sycl::event reduce_f32(int rank, int site, const float* mine, float* out, int n);
  // n elements (n % 8 == 0) of bf16 partials, summed in fp32
  sycl::event reduce_bf16in(int rank, int site, const uint16_t* mine, uint16_t* out, int n);
  int sites() const { return sites_; }
  void wait();  // both copy queues

 private:
  std::vector<sycl::event> recv(int rank, int site, size_t bytes);  // what a sum waits for (posts if needed)
  Cluster& cl_;
  size_t max_bytes_;
  int sites_;
  std::vector<sycl::queue> cq_;                          // copy queue per rank
  bool p2p_ = false;
  std::vector<std::array<char*, kWorld>> host_;          // [site][rank] host USM slots
  std::array<std::vector<char*>, kWorld> dev_;           // [rank][site] receive buffers
  std::vector<std::array<sycl::event, kWorld>> sent_, got_, cons_;  // [site][rank]
  std::vector<std::array<bool, kWorld>> posted_;                    // [site][rank] since the last send
};

}  // namespace crocinfer::rt

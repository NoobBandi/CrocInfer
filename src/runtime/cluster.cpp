// SPDX-License-Identifier: Apache-2.0
#include "runtime/cluster.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace b70::rt {

using sycl::event;

// ---------------------------------------------------------------------------------------------------
Cluster::Cluster(int world, bool profiling) {
  std::vector<sycl::device> gpus;
  for (auto& p : sycl::platform::get_platforms()) {
    if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
    for (auto& d : p.get_devices(sycl::info::device_type::gpu)) gpus.push_back(d);
  }
  if (static_cast<int>(gpus.size()) < world)
    throw std::runtime_error("Cluster: need " + std::to_string(world) + " Level Zero GPUs, found " +
                             std::to_string(gpus.size()));
  dev.assign(gpus.begin(), gpus.begin() + world);
  ctx = sycl::context(dev);
  sycl::property_list in_order = {sycl::property::queue::in_order()};
  sycl::property_list in_order_prof = {sycl::property::queue::in_order(),
                                       sycl::property::queue::enable_profiling()};
  for (auto& d : dev) q.emplace_back(ctx, d, profiling ? in_order_prof : in_order);
}

// ---------------------------------------------------------------------------------------------------
Weights::Weights(Cluster& cluster, const std::string& pack_path, int rank) : cl_(cluster), rank_(rank) {
  pack_ = std::make_unique<io::PackFile>(pack_path);
  const bool host = pack_->rank() == pack::kHostRank;
  if (host != (rank < 0))
    throw std::runtime_error("Weights: " + pack_path + " is a " + (host ? "host" : "device") +
                             " pack but rank " + std::to_string(rank) + " was requested");
  if (!host && pack_->rank() != rank)
    throw std::runtime_error("Weights: " + pack_path + " is rank " + std::to_string(pack_->rank()) +
                             ", requested " + std::to_string(rank));
  const auto& h = pack_->header();
  bytes_ = h.data_bytes;
  if (pack_->tensors().empty()) return;
  const auto& t0 = pack_->tensors().front();
  const uint8_t* src = t0.data - t0.offset + h.data_offset;  // start of the data region in the map

  auto t_start = std::chrono::steady_clock::now();
  if (host) {
    arena_ = sycl::malloc_host(bytes_, cl_.ctx);
    if (!arena_) throw std::runtime_error("Weights: malloc_host failed for " + std::to_string(bytes_));
    const int nthreads = 8;
    std::vector<std::thread> th;
    const uint64_t per = (bytes_ + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i)
      th.emplace_back([&, i] {
        uint64_t b = i * per, e = std::min<uint64_t>(bytes_, b + per);
        if (b < e) std::memcpy(static_cast<uint8_t*>(arena_) + b, src + b, e - b);
      });
    for (auto& t : th) t.join();
  } else {
    auto& q = cl_.q[rank];
    arena_ = sycl::malloc_device(bytes_, cl_.dev[rank], cl_.ctx);
    if (!arena_) throw std::runtime_error("Weights: malloc_device failed for " + std::to_string(bytes_));
    // Double-buffered staging through pinned host memory: the CPU copies chunk i+1 out of the mapping
    // while the card DMAs chunk i.
    constexpr uint64_t kChunk = 64ull << 20;
    uint8_t* stage[2];
    for (auto& s : stage) s = static_cast<uint8_t*>(sycl::malloc_host(kChunk, cl_.ctx));
    event inflight[2];
    bool busy[2] = {false, false};
    for (uint64_t off = 0, i = 0; off < bytes_; off += kChunk, ++i) {
      const int b = i & 1;
      if (busy[b]) inflight[b].wait();
      const uint64_t n = std::min(kChunk, bytes_ - off);
      std::memcpy(stage[b], src + off, n);
      inflight[b] = q.memcpy(static_cast<uint8_t*>(arena_) + off, stage[b], n);
      busy[b] = true;
    }
    q.wait();
    for (auto& s : stage) sycl::free(s, cl_.ctx);
  }
  upload_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  for (const auto& t : pack_->tensors()) {
    Tensor dt;
    dt.meta = &t;
    dt.ptr = static_cast<uint8_t*>(arena_) + (t.offset - h.data_offset);
    by_name_.emplace(t.name, dt);
  }
}

Weights::~Weights() {
  if (arena_) sycl::free(arena_, cl_.ctx);
}

const Tensor& Weights::get(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  if (it == by_name_.end())
    throw std::runtime_error("Weights: no tensor '" + std::string(name) + "' in " + pack_->path());
  return it->second;
}

const Tensor& Weights::get(std::string_view name, pack::Layout layout, io::DType dtype) const {
  pack_->get(name, layout, dtype);  // throws with a clear message on a mismatch
  return get(name);
}

// ---------------------------------------------------------------------------------------------------
namespace {

constexpr int kLanes = 256;              // work-items per work-group
constexpr int kPerLane = 4;              // fp32 per lane: one 16-byte access
constexpr int kChunk = kLanes * kPerLane;  // elements per work-group, one flag each
constexpr int kLine = 16;                // uint32 per 64-byte line

inline void fence_rel() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.none.sysrel" ::: "memory");
#endif
}
inline void fence_acq() {
#ifdef __SYCL_DEVICE_ONLY__
  __asm__ volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#endif
}

inline uint16_t f2bf(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace

AllReduce::AllReduce(Cluster& cluster, int max_elems, int max_sites)
    : cl_(cluster), max_elems_(max_elems), max_sites_(max_sites) {
  if (cl_.world() != kWorld) throw std::runtime_error("AllReduce: needs exactly 2 ranks");
  if (max_elems % kChunk) max_elems_ = (max_elems / kChunk + 1) * kChunk;
  groups_max_ = max_elems_ / kChunk;
  const size_t data_n = static_cast<size_t>(max_sites_) * kWorld * max_elems_;
  const size_t flag_n = static_cast<size_t>(max_sites_) * kWorld * groups_max_ * kLine;
  data_ = static_cast<float*>(sycl::malloc_host(data_n * sizeof(float), cl_.ctx));
  flags_ = static_cast<uint32_t*>(sycl::malloc_host(flag_n * sizeof(uint32_t), cl_.ctx));
  error_ = static_cast<uint32_t*>(sycl::malloc_host(kWorld * kLine * sizeof(uint32_t), cl_.ctx));
  if (!data_ || !flags_ || !error_) throw std::runtime_error("AllReduce: malloc_host failed");
  std::memset(flags_, 0, flag_n * sizeof(uint32_t));
  std::memset(error_, 0, kWorld * kLine * sizeof(uint32_t));
  for (int r = 0; r < kWorld; ++r) {
    step_[r] = sycl::malloc_device<uint32_t>(1, cl_.dev[r], cl_.ctx);
    cl_.q[r].memset(step_[r], 0, sizeof(uint32_t)).wait();
  }
}

AllReduce::~AllReduce() {
  for (auto* p : step_)
    if (p) sycl::free(p, cl_.ctx);
  for (void* p : {static_cast<void*>(data_), static_cast<void*>(flags_), static_cast<void*>(error_)})
    if (p) sycl::free(p, cl_.ctx);
}

event AllReduce::run(int rank, int site, const float* in, float* out_f32, uint16_t* out_bf16, int n,
                     const std::vector<event>& deps) {
  return run_impl(rank, site, in, out_f32, out_bf16, n, deps);
}

event AllReduce::run_bf16in(int rank, int site, const uint16_t* in, float* out_f32, uint16_t* out_bf16, int n,
                            const std::vector<event>& deps) {
  return run_impl(rank, site, in, out_f32, out_bf16, n, deps);
}

template <typename TIn>
event AllReduce::run_impl(int rank, int site, const TIn* in, float* out_f32, uint16_t* out_bf16, int n,
                          const std::vector<event>& deps) {
  if (site < 0 || site >= max_sites_) throw std::runtime_error("AllReduce: bad site");
  if (n <= 0 || n > max_elems_ || n % kPerLane) throw std::runtime_error("AllReduce: bad n");
  const int groups = (n + kChunk - 1) / kChunk;
  const size_t slot = static_cast<size_t>(site) * kWorld;
  float* mine = data_ + (slot + rank) * max_elems_;
  const float* peer = data_ + (slot + 1 - rank) * max_elems_;
  uint32_t* my_flags = flags_ + (slot + rank) * groups_max_ * kLine;
  const uint32_t* peer_flags = flags_ + (slot + 1 - rank) * groups_max_ * kLine;
  uint32_t* err = error_ + rank * kLine;
  const uint32_t* step = step_[rank];
  const uint32_t spin_max = max_spins_;
  using V = sycl::vec<float, kPerLane>;
  return cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(deps);
    h.parallel_for(sycl::nd_range<1>(groups * kLanes, kLanes), [=](sycl::nd_item<1> it) {
      auto g = it.get_group();
      const int wg = it.get_group(0);
      const int lane = it.get_local_id(0);
      const int base = wg * kChunk + lane * kPerLane;
      const bool active = base < n;
      const uint32_t tag = *step + 1;  // 0 never used: flags start at 0
      V x{};
      if (active) {
        if constexpr (std::is_same_v<TIn, float>) {
          x = *reinterpret_cast<const V*>(in + base);
        } else {
          const sycl::vec<uint16_t, kPerLane> b = *reinterpret_cast<const sycl::vec<uint16_t, kPerLane>*>(in + base);
          for (int i = 0; i < kPerLane; ++i) x[i] = sycl::bit_cast<float>(static_cast<uint32_t>(b[i]) << 16);
        }
        *reinterpret_cast<V*>(mine + base) = x;
      }
      fence_rel();
      sycl::group_barrier(g, sycl::memory_scope::system);
      uint32_t ok = 1;
      if (lane == 0) {
        fence_rel();
        *reinterpret_cast<volatile uint32_t*>(my_flags + wg * kLine) = tag;
        fence_rel();
        uint32_t spins = 0;
        for (;;) {
          fence_acq();
          const uint32_t f = *reinterpret_cast<const volatile uint32_t*>(peer_flags + wg * kLine);
          if (static_cast<int32_t>(f - tag) >= 0) break;
          if (++spins >= spin_max) {
            ok = 0;
            break;
          }
        }
        if (!ok) {
          volatile uint32_t* e = err;
          e[1] = tag;
          e[2] = wg;
          e[0] = 1;
        }
      }
      sycl::group_barrier(g, sycl::memory_scope::system);
      ok = sycl::group_broadcast(g, ok, 0);
      if (ok && active) {
        fence_acq();
        const V y = *reinterpret_cast<const V*>(peer + base);
        // Fixed summation order (rank 0's value first) so both ranks produce identical bits.
        V s;
        for (int i = 0; i < kPerLane; ++i) s[i] = rank == 0 ? x[i] + y[i] : y[i] + x[i];
        if (out_f32) *reinterpret_cast<V*>(out_f32 + base) = s;
        if (out_bf16) {
          sycl::vec<uint16_t, kPerLane> b;
          for (int i = 0; i < kPerLane; ++i) b[i] = f2bf(s[i]);
          *reinterpret_cast<sycl::vec<uint16_t, kPerLane>*>(out_bf16 + base) = b;
        }
      }
    });
  });
}

event AllReduce::end_step(int rank, const std::vector<event>& deps) {
  uint32_t* step = step_[rank];
  return cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(deps);
    h.single_task([=] { *step += 1; });
  });
}

void AllReduce::check() const {
  for (int r = 0; r < kWorld; ++r) {
    const volatile uint32_t* e = error_ + r * kLine;
    if (e[0])
      throw std::runtime_error("AllReduce: rank " + std::to_string(r) + " timed out waiting for its peer (tag " +
                               std::to_string(e[1]) + ", work-group " + std::to_string(e[2]) + ")");
  }
}

}  // namespace b70::rt

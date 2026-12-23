// SPDX-License-Identifier: Apache-2.0
#include "runtime/cluster.h"

#include <cstdlib>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <type_traits>

#include <sys/mman.h>
#include <sys/resource.h>

#include "io/parallel_read.h"

namespace crocinfer::rt {

using sycl::event;

// ---------------------------------------------------------------------------------------------------
Cluster::Cluster(int world, bool profiling) {
  // free_bytes() needs Sysman, which Level Zero reads at initialisation (the first SYCL call)
  ::setenv("ZES_ENABLE_SYSMAN", "1", 0);
  std::vector<sycl::device> gpus;
  for (auto& p : sycl::platform::get_platforms()) {
    if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
    for (auto& d : p.get_devices(sycl::info::device_type::gpu)) gpus.push_back(d);
  }
  if (static_cast<int>(gpus.size()) < world)
    throw std::runtime_error(
        "found " + std::to_string(gpus.size()) + " Level Zero GPU(s), need " + std::to_string(world) +
        (world == 2 ? ": the models run on two Arc Pro B70 cards" : "") +
        ". Select them with CARDS=0,1 (scripts/*.sh) or ONEAPI_DEVICE_SELECTOR=level_zero:0,1, and give a "
        "container /dev/dri (sycl-ls lists what is visible)");
  dev.assign(gpus.begin(), gpus.begin() + world);
  // Every kernel is compiled ahead of time for Battlemage G31 (-device bmg-g31), and for G21 too when the
  // build asked for it (CROCINFER_AOT_DEVICES=bmg-g31,bmg-g21; untested).
  namespace syclex = sycl::ext::oneapi::experimental;
  for (size_t i = 0; i < dev.size(); ++i) {
    syclex::architecture arch = syclex::architecture::unknown;
    try {
      arch = dev[i].get_info<syclex::info::device::architecture>();
    } catch (const sycl::exception&) {
    }
    const std::string name = dev[i].get_info<sycl::info::device::name>();
    if (arch == syclex::architecture::intel_gpu_bmg_g31) continue;
#ifdef CROCINFER_AOT_BMG_G21
    if (arch == syclex::architecture::intel_gpu_bmg_g21) {
      std::fprintf(stderr,
                   "warning: GPU %zu (%s) is a Battlemage G21 card (Arc Pro B60 / B580): built for it, but never "
                   "tested on one; the tuning is the B70's and its memory is smaller (check --capacity)\n",
                   i, name.c_str());
      continue;
    }
#endif
    std::fprintf(stderr,
                 "warning: GPU %zu (%s) is not an Arc Pro B70 (bmg-g31); the kernels are compiled for bmg-g31%s "
                 "only and will likely fail to load on it\n",
#ifdef CROCINFER_AOT_BMG_G21
                 i, name.c_str(), " and bmg-g21");
#else
                 i, name.c_str(), "");
#endif
  }
  ctx = sycl::context(dev);
  sycl::property_list in_order = {sycl::property::queue::in_order()};
  sycl::property_list in_order_prof = {sycl::property::queue::in_order(),
                                       sycl::property::queue::enable_profiling()};
  for (auto& d : dev) q.emplace_back(ctx, d, profiling ? in_order_prof : in_order);
}

std::string device_alloc_error(const char* who, int rank, size_t bytes, bool capacity_hint) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.2f GiB", bytes / double(1ull << 30));
  return std::string(who) + ": device allocation of " + buf + " on card " + std::to_string(rank) +
         " failed: out of device memory (is another process using the card?)" +
         (capacity_hint ? "; a smaller --capacity needs less" : "");
}

// ---------------------------------------------------------------------------------------------------
size_t Cluster::free_bytes(int r) const {
  try {
    return dev.at(r).get_info<sycl::ext::intel::info::device::free_memory>();
  } catch (const std::exception&) {
    return SIZE_MAX;
  }
}

namespace {
std::string gib(size_t b) {
  char s[32];
  std::snprintf(s, sizeof s, "%.1f GiB", b / 1073741824.0);
  return s;
}
}  // namespace

void Cluster::require_free(int r, size_t bytes, const std::string& what) const {
  constexpr size_t kMargin = size_t(1) << 30;  // the caches and workspaces that follow the weights
  const size_t f = free_bytes(r);
  if (f == SIZE_MAX || f >= bytes + kMargin) return;
  const size_t total = dev.at(r).get_info<sycl::info::device::global_mem_size>();
  throw std::runtime_error("card " + std::to_string(r) + " has " + gib(f) + " free of " + gib(total) + ", " + what +
                           " needs " + gib(bytes) + " (+ about 1 GiB): another process holds " + gib(total - f) +
                           " of it (another server? xpu-smi ps / docker ps), stop it first");
}

void Cluster::check_resident(const std::string& model) const {
  constexpr size_t kMin = size_t(128) << 20;
  for (int r = 0; r < world(); ++r) {
    const size_t f = free_bytes(r);
    if (f != SIZE_MAX && f < kMin)
      throw std::runtime_error(model + ": card " + std::to_string(r) + " has only " + std::to_string(f >> 20) +
                               " MiB free after loading, so allocations may have spilled to system memory (the xe "
                               "driver does that instead of failing; decoding then runs several times slower). Use "
                               "a smaller --capacity or stop other GPU processes");
  }
}

std::string Cluster::free_summary() const {
  std::string s;
  for (int r = 0; r < world(); ++r) {
    const size_t f = free_bytes(r);
    if (f == SIZE_MAX) return "";
    s += (r ? ", card " : "card ") + std::to_string(r) + " " + std::to_string(f >> 20) + " MiB free";
  }
  return s;
}

Weights::Weights(Cluster& cluster, const std::string& pack_path, int rank) : cl_(cluster), rank_(rank) {
  pack_ = std::make_unique<io::PackFile>(pack_path);
  const bool host = pack_->rank() == pack::kHostRank;
  if (host != (rank < 0))
    throw std::runtime_error("Weights: " + pack_path + " is a " + (host ? "host" : "device") +
                             " pack but rank " + std::to_string(rank) + " was requested");
  if (!host && pack_->rank() != rank)
    throw std::runtime_error("Weights: " + pack_path + " is rank " + std::to_string(pack_->rank()) +
                             ", requested " + std::to_string(rank));
  if (!host && pack_->world() != cl_.world())
    throw std::runtime_error("Weights: " + pack_path + " was packed for " + std::to_string(pack_->world()) +
                             " card(s), the engine runs on " + std::to_string(cl_.world()));
  const auto& h = pack_->header();
  bytes_ = h.data_bytes;
  if (pack_->tensors().empty()) return;
  if (!host) cl_.require_free(rank, bytes_, pack_path);
  const auto& t0 = pack_->tensors().front();
  const uint8_t* src = t0.data - t0.offset + h.data_offset;  // start of the data region in the map

  auto t_start = std::chrono::steady_clock::now();
  if (host) {
    // Into the page cache with parallel reads first (see io/parallel_read.h): faulting a mapping in
    // from disk goes a few pages at a time.
    {
      constexpr uint64_t kChunk = 256ull << 20;
      auto scratch = std::make_unique_for_overwrite<uint8_t[]>(std::min<uint64_t>(kChunk, bytes_));
      for (uint64_t off = 0; off < bytes_; off += kChunk)
        io::parallel_read(pack_->fd(), scratch.get(), std::min(kChunk, bytes_ - off), h.data_offset + off);
    }
    // Fault the whole mapping in now (page cache, or read from disk) so decode steps never wait on it.
    const uintptr_t pg = 4096, a0 = reinterpret_cast<uintptr_t>(src) & ~(pg - 1);
    const size_t len = reinterpret_cast<uintptr_t>(src) + bytes_ - a0;
#ifdef MADV_POPULATE_READ
    const bool populated = ::madvise(reinterpret_cast<void*>(a0), len, MADV_POPULATE_READ) == 0;
#else
    const bool populated = false;
#endif
    if (!populated) {
      ::madvise(reinterpret_cast<void*>(a0), len, MADV_WILLNEED);
      const int nthreads = 8;
      std::vector<std::thread> th;
      const uint64_t per = (bytes_ + nthreads - 1) / nthreads;
      std::vector<uint64_t> sums(nthreads);
      for (int i = 0; i < nthreads; ++i)
        th.emplace_back([&, i] {
          uint64_t b = i * per, e = std::min<uint64_t>(bytes_, b + per), acc = 0;
          for (uint64_t o = b; o < e; o += pg) acc += src[o];
          sums[i] = acc;
        });
      for (auto& t : th) t.join();
    }
    // Lock it in RAM: under memory pressure the kernel would otherwise drop these page-cache pages and
    // the per-step host gather would wait on the disk (steps of 10-30 ms seen with 80 GB of churn).
    if (::mlock(reinterpret_cast<void*>(a0), len) != 0) {
      const int err = errno;
      struct rlimit lim {};
      std::string limit = "?";
      if (::getrlimit(RLIMIT_MEMLOCK, &lim) == 0)
        limit = lim.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string(lim.rlim_cur >> 10) + " KiB";
      std::fprintf(stderr,
                   "warning: host pack (%.1f GB) not locked in RAM (%s; memlock limit %s); decode steps can wait on "
                   "the disk under memory pressure. Raise the limit: docker run --ulimit memlock=-1:-1, or ulimit -l "
                   "unlimited.\n",
                   len / 1e9, std::strerror(err), limit.c_str());
    }
  } else {
    auto& q = cl_.q[rank];
    // Segments: [begin, end) data-region offsets, tensors in file order never split.
    struct Seg {
      uint64_t begin, end;
    };
    std::vector<Seg> segs;
    std::vector<int> seg_of(pack_->tensors().size());
    for (size_t i = 0; i < pack_->tensors().size(); ++i) {
      const auto& t = pack_->tensors()[i];
      const uint64_t b = t.offset - h.data_offset, e = b + t.nbytes;
      if (segs.empty() || e - segs.back().begin > kSegmentBytes) segs.push_back({b, e});
      else segs.back().end = e;
      seg_of[i] = static_cast<int>(segs.size()) - 1;
    }
    for (const auto& sg : segs) {
      void* p = sycl::malloc_device(sg.end - sg.begin, cl_.dev[rank], cl_.ctx);
      if (!p)
        throw std::runtime_error(device_alloc_error("Weights", rank, sg.end - sg.begin, false) + " while loading " + pack_path);
      segments_.push_back(p);
    }
    // Double-buffered staging through pinned host memory: chunk i+1 is read from the file while the
    // card DMAs chunk i. Read with parallel preads, not copied out of the mapping: out of the page
    // cache a memcpy from the map faults a few pages at a time (189 s for Nano's two 28.6 GB packs,
    // see io/parallel_read.h).
    constexpr uint64_t kChunk = 256ull << 20;  // calls this large keep the drive busy (parallel_read.h)
    uint8_t* stage[2];
    for (auto& s : stage) s = static_cast<uint8_t*>(sycl::malloc_host(kChunk, cl_.ctx));
    event inflight[2];
    bool busy[2] = {false, false};
    uint64_t i = 0;
    for (size_t si = 0; si < segs.size(); ++si) {
      const uint64_t len = segs[si].end - segs[si].begin;
      for (uint64_t off = 0; off < len; off += kChunk, ++i) {
        const int b = i & 1;
        if (busy[b]) inflight[b].wait();
        const uint64_t n = std::min(kChunk, len - off);
        io::parallel_read(pack_->fd(), stage[b], n, h.data_offset + segs[si].begin + off);
        inflight[b] = q.memcpy(static_cast<uint8_t*>(segments_[si]) + off, stage[b], n);
        busy[b] = true;
      }
    }
    q.wait();
    for (auto& s : stage) sycl::free(s, cl_.ctx);
    for (size_t ti = 0; ti < pack_->tensors().size(); ++ti) {
      const auto& t = pack_->tensors()[ti];
      Tensor dt;
      dt.meta = &t;
      dt.ptr = static_cast<uint8_t*>(segments_[seg_of[ti]]) + (t.offset - h.data_offset - segs[seg_of[ti]].begin);
      by_name_.emplace(t.name, dt);
    }
  }
  upload_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  if (host) {
    for (const auto& t : pack_->tensors()) {
      Tensor dt;
      dt.meta = &t;
      dt.ptr = const_cast<uint8_t*>(src) + (t.offset - h.data_offset);  // read-only mapping
      by_name_.emplace(t.name, dt);
    }
  }
}

Weights::~Weights() {
  for (void* p : segments_) sycl::free(p, cl_.ctx);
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

constexpr int kPerLane = 4;              // elements per vector: one 16-byte fp32 access
constexpr int kChunk = 1024;             // elements per work-group, one flag each
// Small exchanges (decode) use few work-items per chunk: every work-item that stored to host memory
// issues a system release fence, and those serialise (3840 floats: 256 work-items x 1 vector 12.2 us
// per call, 64 x 4 vectors 8.2 us). Large ones (prefill) are bandwidth-bound and keep all 256
// (8 MiB: 1121 us vs 1268 us with 64).
constexpr int kSmallMax = 64 * 1024;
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
  const uint32_t zero = 0;
  using V = sycl::vec<float, kPerLane>;
  using B = sycl::vec<uint16_t, kPerLane>;
  auto launch = [&](auto lanes_c) {
   using LC = decltype(lanes_c);  // a type, not a capture (constexpr captures break the kernel layout)
   return cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(deps);
    h.parallel_for(sycl::nd_range<1>(groups * LC::value, LC::value), [=](sycl::nd_item<1> it) {
      constexpr int kLanes = LC::value, kVecs = kChunk / (kLanes * kPerLane);
      auto g = it.get_group();
      const int wg = it.get_group(0);
      const int lane = it.get_local_id(0);
      const uint32_t tag = *step + 1;  // 0 never used: flags start at 0
      V x[kVecs];
#pragma unroll
      for (int k = 0; k < kVecs; ++k) {
        const int base = wg * kChunk + (k * kLanes + lane) * kPerLane;
        x[k] = V{0.f};
        if (base >= n) continue;
        if constexpr (std::is_same_v<TIn, float>) {
          x[k] = *reinterpret_cast<const V*>(in + base);
        } else {
          const B b = *reinterpret_cast<const B*>(in + base);
          for (int i = 0; i < kPerLane; ++i) x[k][i] = sycl::bit_cast<float>(static_cast<uint32_t>(b[i]) << 16);
        }
      }
#pragma unroll
      for (int k = 0; k < kVecs; ++k) {
        const int base = wg * kChunk + (k * kLanes + lane) * kPerLane;
        if (base >= n) continue;
        // Through an XOR with a zero the compiler cannot see: a plain copy may become a memmove whose
        // lowering scatters 4-byte stores when the source is below the destination, and partial-line
        // writes to host memory cost ~40 us per 4 KiB page.
        if constexpr (std::is_same_v<TIn, float>) {
          *reinterpret_cast<sycl::vec<uint32_t, kPerLane>*>(mine + base) =
              sycl::bit_cast<sycl::vec<uint32_t, kPerLane>>(x[k]) ^ sycl::vec<uint32_t, kPerLane>{zero};
        } else {
          // bf16 partials cross the link as they are: half the bytes, the same fp32 sum
          B b;
          for (int i = 0; i < kPerLane; ++i) b[i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(x[k][i]) >> 16);
          *reinterpret_cast<B*>(reinterpret_cast<uint16_t*>(mine) + base) = b ^ B{static_cast<uint16_t>(zero)};
        }
      }
      fence_rel();
      it.barrier(sycl::access::fence_space::local_space);  // the fence above ordered the stores
      uint32_t ok = 1;
      if (lane == 0) {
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
      ok = sycl::group_broadcast(g, ok, 0);  // a work-group barrier
      if (!ok) return;
      fence_acq();
      V y[kVecs];
#pragma unroll
      for (int k = 0; k < kVecs; ++k) {
        const int base = wg * kChunk + (k * kLanes + lane) * kPerLane;
        y[k] = V{0.f};
        if (base >= n) continue;
        if constexpr (std::is_same_v<TIn, float>) {
          y[k] = *reinterpret_cast<const V*>(peer + base);
        } else {
          const B b = *reinterpret_cast<const B*>(reinterpret_cast<const uint16_t*>(peer) + base);
          for (int i = 0; i < kPerLane; ++i) y[k][i] = sycl::bit_cast<float>(static_cast<uint32_t>(b[i]) << 16);
        }
      }
#pragma unroll
      for (int k = 0; k < kVecs; ++k) {
        const int base = wg * kChunk + (k * kLanes + lane) * kPerLane;
        if (base >= n) continue;
        // Fixed summation order (rank 0's value first) so both ranks produce identical bits.
        V s;
        for (int i = 0; i < kPerLane; ++i) s[i] = rank == 0 ? x[k][i] + y[k][i] : y[k][i] + x[k][i];
        if (out_f32) *reinterpret_cast<V*>(out_f32 + base) = s;
        if (out_bf16) {
          B b;
          for (int i = 0; i < kPerLane; ++i) b[i] = f2bf(s[i]);
          *reinterpret_cast<B*>(out_bf16 + base) = b;
        }
      }
    });
   });
  };
  if (n <= kSmallMax) return launch(std::integral_constant<int, 64>{});
  return launch(std::integral_constant<int, 256>{});
}

CopyExchange::CopyExchange(Cluster& cluster, size_t max_bytes, int sites)
    : cl_(cluster), max_bytes_(max_bytes), sites_(sites) {
  if (cl_.world() != kWorld) throw std::runtime_error("CopyExchange: needs exactly 2 ranks");
  if (sites < 1 || max_bytes == 0) throw std::runtime_error("CopyExchange: bad shape");
  for (int r = 0; r < kWorld; ++r) cq_.emplace_back(cl_.ctx, cl_.dev[r], sycl::property::queue::in_order());
  host_.resize(sites), sent_.resize(sites), got_.resize(sites), cons_.resize(sites);
  posted_.assign(sites, {false, false});
  const char* e = std::getenv("CROCINFER_CX_P2P");
  p2p_ = !(e && std::string(e) == "0");
  for (int r = 0; r < kWorld; ++r)
    p2p_ = p2p_ && cl_.dev[r].ext_oneapi_can_access_peer(cl_.dev[1 - r], sycl::ext::oneapi::peer_access::access_supported);
  for (int s = 0; s < sites; ++s)
    for (int r = 0; r < kWorld; ++r) {
      if (p2p_) {
        host_[s][r] = nullptr;
        continue;
      }
      host_[s][r] = static_cast<char*>(sycl::malloc_host(max_bytes, cl_.ctx));
      if (!host_[s][r]) throw std::runtime_error("CopyExchange: malloc_host failed");
    }
  for (int r = 0; r < kWorld; ++r)
    for (int s = 0; s < sites; ++s) {
      dev_[r].push_back(static_cast<char*>(sycl::malloc_device(max_bytes, cl_.dev[r], cl_.ctx)));
      if (!dev_[r].back()) throw std::runtime_error("CopyExchange: malloc_device failed");
    }
}

CopyExchange::~CopyExchange() {
  for (auto& q : cq_) q.wait();
  for (auto& s : host_)
    for (char* p : s)
      if (p) sycl::free(p, cl_.ctx);
  for (auto& v : dev_)
    for (char* p : v) sycl::free(p, cl_.ctx);
}

void CopyExchange::send(int rank, int site, const void* part, size_t bytes, const event& dep) {
  if (site < 0 || site >= sites_ || bytes > max_bytes_) throw std::runtime_error("CopyExchange: bad send");
  if (p2p_) {  // straight into the peer's receive buffer, once the peer's last sum of it ran
    char* pdst = dev_[1 - rank][site];
    const event peer_used = cons_[site][1 - rank];
    sent_[site][rank] = cq_[rank].submit([&](sycl::handler& h) {
      h.depends_on({dep, peer_used});
      h.memcpy(pdst, part, bytes);
    });
    return;
  }
  char* dst = host_[site][rank];
  const event peer_read = got_[site][1 - rank];  // the peer's last read of this slot
  sent_[site][rank] = cq_[rank].submit([&](sycl::handler& h) {
    h.depends_on({dep, peer_read});
    h.memcpy(dst, part, bytes);
  });
}

void CopyExchange::post(int rank, int site, size_t bytes) {
  if (site < 0 || site >= sites_ || bytes > max_bytes_) throw std::runtime_error("CopyExchange: bad post");
  if (posted_[site][rank]) throw std::runtime_error("CopyExchange: posted twice");
  posted_[site][rank] = true;
  if (p2p_) {
    got_[site][rank] = sent_[site][1 - rank];
    return;
  }
  char* dst = dev_[rank][site];
  const char* src = host_[site][1 - rank];
  const event peer_sent = sent_[site][1 - rank], last_use = cons_[site][rank];
  got_[site][rank] = cq_[rank].submit([&](sycl::handler& h) {
    h.depends_on({peer_sent, last_use});
    h.memcpy(dst, src, bytes);
  });
}

std::vector<event> CopyExchange::recv(int rank, int site, size_t bytes) {
  if (!posted_[site][rank]) post(rank, site, bytes);
  posted_[site][rank] = false;
  // p2p: the peer's send wrote the receive buffer; this rank's own send must also be done before
  // the caller may change `mine` (host path: the post follows it on the same copy queue)
  if (p2p_) return {got_[site][rank], sent_[site][rank]};
  return {got_[site][rank]};
}

event CopyExchange::reduce(int rank, int site, const float* mine, uint16_t* out, int n) {
  if (n <= 0 || n % 8) throw std::runtime_error("CopyExchange: bad n");
  const std::vector<event> got = recv(rank, site, static_cast<size_t>(n) * 4);
  const float* peer = reinterpret_cast<const float*>(dev_[rank][site]);
  using V = sycl::vec<float, 8>;
  cons_[site][rank] = cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(got);
    h.parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> i) {
      const V x = reinterpret_cast<const V*>(mine)[i], y = reinterpret_cast<const V*>(peer)[i];
      sycl::vec<uint16_t, 8> b;
      for (int j = 0; j < 8; ++j) b[j] = f2bf(rank == 0 ? x[j] + y[j] : y[j] + x[j]);
      reinterpret_cast<sycl::vec<uint16_t, 8>*>(out)[i] = b;
    });
  });
  return cons_[site][rank];
}

event CopyExchange::reduce_f32(int rank, int site, const float* mine, float* out, int n) {
  if (n <= 0 || n % 8) throw std::runtime_error("CopyExchange: bad n");
  const std::vector<event> got = recv(rank, site, static_cast<size_t>(n) * 4);
  const float* peer = reinterpret_cast<const float*>(dev_[rank][site]);
  using V = sycl::vec<float, 8>;
  cons_[site][rank] = cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(got);
    h.parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> i) {
      const V x = reinterpret_cast<const V*>(mine)[i], y = reinterpret_cast<const V*>(peer)[i];
      reinterpret_cast<V*>(out)[i] = rank == 0 ? x + y : y + x;
    });
  });
  return cons_[site][rank];
}

event CopyExchange::reduce_bf16in(int rank, int site, const uint16_t* mine, uint16_t* out, int n) {
  if (n <= 0 || n % 8) throw std::runtime_error("CopyExchange: bad n");
  const std::vector<event> got = recv(rank, site, static_cast<size_t>(n) * 2);
  const uint16_t* peer = reinterpret_cast<const uint16_t*>(dev_[rank][site]);
  using U = sycl::vec<uint16_t, 8>;
  cons_[site][rank] = cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(got);
    h.parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> i) {
      const U a = reinterpret_cast<const U*>(mine)[i], c = reinterpret_cast<const U*>(peer)[i];
      U b;
      for (int j = 0; j < 8; ++j) {
        const float x = sycl::bit_cast<float>(static_cast<uint32_t>(a[j]) << 16);
        const float y = sycl::bit_cast<float>(static_cast<uint32_t>(c[j]) << 16);
        b[j] = f2bf(rank == 0 ? x + y : y + x);
      }
      reinterpret_cast<U*>(out)[i] = b;
    });
  });
  return cons_[site][rank];
}

void CopyExchange::wait() {
  for (auto& q : cq_) q.wait();
}

event AllReduce::end_step(int rank, const std::vector<event>& deps) {
  uint32_t* step = step_[rank];
  return cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(deps);
    h.single_task([=] { *step += 1; });
  });
}

event AllReduce::barrier(int rank, int site, const std::vector<event>& deps) {
  if (site < 0 || site >= max_sites_) throw std::runtime_error("AllReduce: bad site");
  const size_t slot = static_cast<size_t>(site) * kWorld;
  uint32_t* my_flag = flags_ + (slot + rank) * groups_max_ * kLine;
  const uint32_t* peer_flag = flags_ + (slot + 1 - rank) * groups_max_ * kLine;
  uint32_t* err = error_ + rank * kLine;
  const uint32_t* step = step_[rank];
  const uint32_t spin_max = max_spins_;
  return cl_.q[rank].submit([&](sycl::handler& h) {
    h.depends_on(deps);
    h.single_task([=] {
      const uint32_t tag = *step + 1;
      fence_rel();
      *reinterpret_cast<volatile uint32_t*>(my_flag) = tag;
      fence_rel();
      uint32_t spins = 0;
      for (;;) {
        fence_acq();
        const uint32_t f = *reinterpret_cast<const volatile uint32_t*>(peer_flag);
        if (static_cast<int32_t>(f - tag) >= 0) break;
        if (++spins >= spin_max) {
          volatile uint32_t* e = err;
          e[1] = tag;
          e[2] = 0xffffffffu;
          e[0] = 1;
          break;
        }
      }
      fence_acq();
    });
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

}  // namespace crocinfer::rt

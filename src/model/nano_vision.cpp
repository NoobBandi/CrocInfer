// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano vision encoder with weights streamed from host memory, see nano_vision.h.
#include "model/nano_vision.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "crocinfer/gemm.h"
#include "crocinfer/pixtral.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "vision/mistral_preprocess.h"

namespace crocinfer::model {
namespace {

using namespace crocinfer::pixtral;
constexpr int kSlots = 4;
constexpr int kGroup = 4;                      // heads per qkv GEMM / attention call
constexpr int kGroups = kHeads / kGroup;
constexpr int kQkvG = 3 * kGroup * kHeadDim;   // 1536 columns: q | k | v of the group
constexpr int kPatchK = vision::kNanoPatchK;   // 592
constexpr float kEps = 1e-5f;
constexpr size_t kAlign = 256;
size_t align_up(size_t v, size_t a = kAlign) { return (v + a - 1) / a * a; }

// dst[k * ldd + col0 + n] = src[n * C + k] for n < R, k < C (a checkpoint [out][in] block, transposed).
void put_t(uint16_t* dst, size_t ldd, size_t col0, const uint16_t* src, int64_t R, int64_t C) {
  constexpr int64_t B = 64;
  const int nt = static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u));
  std::vector<std::thread> th;
  for (int ti = 0; ti < nt; ++ti)
    th.emplace_back([=] {
      for (int64_t k0 = ti * B; k0 < C; k0 += nt * B)
        for (int64_t n0 = 0; n0 < R; n0 += B)
          for (int64_t n = n0; n < std::min(R, n0 + B); ++n)
            for (int64_t k = k0; k < std::min(C, k0 + B); ++k) dst[k * ldd + col0 + n] = src[n * C + k];
    });
  for (auto& t : th) t.join();
}

bool is_vision_tensor(const std::string& name) {
  for (const char* p : {"vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm."})
    if (name.rfind(p, 0) == 0) return true;
  return false;
}

}  // namespace

NanoVisionWeights::NanoVisionWeights() = default;
NanoVisionWeights::NanoVisionWeights(NanoVisionWeights&&) noexcept = default;
NanoVisionWeights& NanoVisionWeights::operator=(NanoVisionWeights&&) noexcept = default;
NanoVisionWeights::~NanoVisionWeights() = default;

// Read in one go rather than faulted in through the mapping while transposing (see TensorCopies):
// right after the language model's packs are read these pages are usually out of the page cache.
NanoVisionWeights NanoVisionWeights::read(const std::string& model_dir) {
  NanoVisionWeights w;
  w.ckpt = std::make_unique<io::SafetensorsModel>(model_dir);
  std::vector<const io::TensorView*> mine;
  for (const io::TensorView* t : w.ckpt->tensors())
    if (is_vision_tensor(t->name)) mine.push_back(t);
  w.copies = std::make_unique<io::TensorCopies>(*w.ckpt, mine);
  return w;
}

// The weight copies: copy j goes into slot j % 4 once use j - 4 has been released (its last reader
// submitted); acquire(i) makes the compute queue wait for copy i.
class NanoVision::Stream {
 public:
  explicit Stream(NanoVision& v) : v_(v), n_(static_cast<int>(v.uses_.size())), copied_(n_), freed_(n_), rel_(n_, 0) {}
  const uint16_t* acquire(int i) {
    pump();
    if (i >= next_) throw std::logic_error("NanoVision: weight stream holds too many matrices");
    v_.q_.ext_oneapi_submit_barrier(std::vector<sycl::event>{copied_[i]});
    return reinterpret_cast<const uint16_t*>(v_.slots_[i % kSlots]);
  }
  void release(int i, const sycl::event& e) {
    freed_[i] = e;
    rel_[i] = 1;
    pump();
  }

 private:
  void pump() {
    while (next_ < n_ && (next_ < kSlots || rel_[next_ - kSlots])) {
      const int j = next_++;
      const Use u = v_.uses_[j];
      copied_[j] = v_.qc_.submit([&](sycl::handler& h) {
        if (j >= kSlots) h.depends_on(freed_[j - kSlots]);
        h.memcpy(v_.slots_[j % kSlots], v_.host_ + u.off, u.bytes);
      });
    }
  }
  NanoVision& v_;
  int n_, next_ = 0;
  std::vector<sycl::event> copied_, freed_;
  std::vector<char> rel_;
};

NanoVision::NanoVision(sycl::queue& q, const std::string& model_dir, std::vector<Region> borrowed, int max_patches,
                       NanoVisionWeights weights)
    : q_(q), qc_(q.get_context(), q.get_device(), sycl::property::queue::in_order()), max_n_(max_patches) {
  if (!q.is_in_order()) throw std::runtime_error("NanoVision: needs an in-order queue");
  if (max_patches < 256) throw std::runtime_error("NanoVision: max_patches must be >= 256");
  {  // the encoder this code implements
    const json::Value p = json::parse(io::read_file(model_dir + "/params.json"));
    const json::Value* ve = p.find("vision_encoder");
    if (!ve) throw std::runtime_error("NanoVision: params.json has no vision_encoder");
    auto num = [&](const char* k) { return ve->at(k).as_int(); };
    if (num("hidden_size") != kHidden || num("num_attention_heads") != kHeads || num("intermediate_size") != kInter ||
        num("num_hidden_layers") != kDepth || num("patch_size") != vision::kNanoPatch || num("spatial_merge_size") != 2 ||
        num("image_size") != kMaxSide * vision::kNanoPatch || ve->at("rope_theta").as_double() != 10000.0 ||
        p.at("dim").as_int() != kOut)
      throw std::runtime_error("NanoVision: params.json vision_encoder differs from the implemented one");
  }
  if (!weights.copies) weights = NanoVisionWeights::read(model_dir);
  const io::SafetensorsModel& ckpt = *weights.ckpt;
  const io::TensorCopies& copies = *weights.copies;
  auto T = [&](const std::string& name, int64_t rows, int64_t cols) {
    const io::TensorView& t = ckpt.get(name);
    if (t.dtype != io::DType::BF16 || t.numel() != rows * cols)
      throw std::runtime_error("NanoVision: unexpected " + name + " " + t.shape_str());
    return reinterpret_cast<const uint16_t*>(copies.get(t));
  };
  const std::string ve = "vision_encoder.", lay = "vision_encoder.transformer.layers.";

  // ---- streamed matrices, [K][N] in use order ----------------------------------------------------
  auto add = [&](int64_t K, int64_t N) {
    uses_.push_back({host_bytes_, static_cast<size_t>(K * N) * 2});
    host_bytes_ = align_up(host_bytes_ + static_cast<size_t>(K * N) * 2, 4096);
    slot_bytes_ = std::max(slot_bytes_, static_cast<size_t>(K * N) * 2);
  };
  add(kPatchK, kHidden);
  for (int b = 0; b < kDepth; ++b) {
    for (int g = 0; g < kGroups; ++g) add(kHidden, kQkvG);
    add(kHidden, kHidden);                       // wo
    add(kHidden, kInter), add(kHidden, kInter);  // w1, w3
    add(kInter, kHidden);                        // w2
  }
  add(kMergeIn, kHidden / 2), add(kMergeIn, kHidden / 2);  // merging_layer, output column halves
  add(kHidden, kOut);                                      // w_in
  add(kOut, kOut);                                         // w_out
  host_ = sycl::malloc_host<uint8_t>(host_bytes_, q);
  if (!host_) throw std::runtime_error("NanoVision: pinned host allocation of " + std::to_string(host_bytes_ >> 20) + " MiB failed");
  // Every matrix is written whole below except the patch embedding, whose rows past the 588 inputs
  // pad K to 592 and must be zero (garbage there could be NaN, and 0 * NaN is NaN). Clearing all
  // 3.3 GB instead cost 0.6 s.
  std::memset(host_ + uses_[0].off, 0, uses_[0].bytes);
  int u = 0;
  auto dst = [&](int i) { return reinterpret_cast<uint16_t*>(host_ + uses_[i].off); };
  put_t(dst(u++), kHidden, 0, T(ve + "patch_conv.weight", kHidden, vision::kNanoPatchIn), kHidden, vision::kNanoPatchIn);
  for (int b = 0; b < kDepth; ++b) {
    const std::string p = lay + std::to_string(b) + ".";
    const uint16_t* wq = T(p + "attention.wq.weight", kHidden, kHidden);
    const uint16_t* wk = T(p + "attention.wk.weight", kHidden, kHidden);
    const uint16_t* wv = T(p + "attention.wv.weight", kHidden, kHidden);
    for (int g = 0; g < kGroups; ++g) {
      const size_t r0 = static_cast<size_t>(g) * kGroup * kHeadDim * kHidden;  // first row of the group's heads
      const int R = kGroup * kHeadDim;
      put_t(dst(u), kQkvG, 0, wq + r0, R, kHidden);
      put_t(dst(u), kQkvG, R, wk + r0, R, kHidden);
      put_t(dst(u), kQkvG, 2 * R, wv + r0, R, kHidden);
      ++u;
    }
    put_t(dst(u++), kHidden, 0, T(p + "attention.wo.weight", kHidden, kHidden), kHidden, kHidden);
    put_t(dst(u++), kInter, 0, T(p + "feed_forward.w1.weight", kInter, kHidden), kInter, kHidden);
    put_t(dst(u++), kInter, 0, T(p + "feed_forward.w3.weight", kInter, kHidden), kInter, kHidden);
    put_t(dst(u++), kHidden, 0, T(p + "feed_forward.w2.weight", kHidden, kInter), kHidden, kInter);
  }
  const uint16_t* mw = T("patch_merger.merging_layer.weight", kHidden, kMergeIn);
  for (int half = 0; half < 2; ++half)
    put_t(dst(u++), kHidden / 2, 0, mw + static_cast<size_t>(half) * (kHidden / 2) * kMergeIn, kHidden / 2, kMergeIn);
  put_t(dst(u++), kOut, 0, T("vision_language_adapter.w_in.weight", kOut, kHidden), kOut, kHidden);
  put_t(dst(u++), kOut, 0, T("vision_language_adapter.w_out.weight", kOut, kOut), kOut, kOut);

  // ---- device buffers ------------------------------------------------------------------------------
  ld_ = static_cast<int>(align_up(static_cast<size_t>(max_patches), 64));
  const size_t L = static_cast<size_t>(ld_);
  struct Want {
    void** at;
    size_t bytes;
  };
  void* bufs[4 + kSlots];
  std::vector<Want> want = {{&bufs[0], L * 2 * kQkvG + 3 * L * kGroup * kHeadDim * 2},  // big: L x 3072 bf16
                            {&bufs[1], L * kHidden * 2},
                            {&bufs[2], L * kHidden * 2},
                            {&bufs[3], L * kHidden * 2}};
  for (int s = 0; s < kSlots; ++s) want.push_back({&bufs[4 + s], slot_bytes_});
  std::vector<size_t> used(borrowed.size(), 0);
  size_t own_need = 0;
  std::vector<Want> own;
  for (const Want& w : want) {  // first fit, largest first (the list is in that order)
    dev_bytes_ += w.bytes;
    bool placed = false;
    for (size_t r = 0; r < borrowed.size() && !placed; ++r) {
      const uintptr_t base = reinterpret_cast<uintptr_t>(borrowed[r].p);
      const size_t start = align_up(base + used[r]) - base;
      if (start + w.bytes <= borrowed[r].bytes) {
        *w.at = static_cast<uint8_t*>(borrowed[r].p) + start;
        used[r] = start + w.bytes;
        placed = true;
      }
    }
    if (!placed) own.push_back(w), own_need += align_up(w.bytes);
  }
  const size_t small = align_up(static_cast<size_t>(2 + 2 * kDepth) * kHidden * 2) + align_up(2u * kMaxSide * kRopePairs * 4);
  own_bytes_ = own_need + small;
  own_ = sycl::malloc_device<uint8_t>(own_bytes_, q);
  if (!own_) throw std::runtime_error("NanoVision: device allocation of " + std::to_string(own_bytes_ >> 20) + " MiB failed");
  size_t off = 0;
  for (const Want& w : own) *w.at = static_cast<uint8_t*>(own_) + off, off += align_up(w.bytes);
  norms_ = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(own_) + off);
  rope_ = reinterpret_cast<float*>(static_cast<uint8_t*>(own_) + off + align_up(static_cast<size_t>(2 + 2 * kDepth) * kHidden * 2));
  big_ = static_cast<uint16_t*>(bufs[0]);
  x_ = static_cast<uint16_t*>(bufs[1]);
  h_ = static_cast<uint16_t*>(bufs[2]);
  o_ = static_cast<uint16_t*>(bufs[3]);
  for (int s = 0; s < kSlots; ++s) slots_[s] = static_cast<uint8_t*>(bufs[4 + s]);
  for (size_t r = 0; r < borrowed.size(); ++r)
    if (borrowed[r].zero_after && used[r] > 0) zero_after_.push_back(borrowed[r]);

  std::vector<uint16_t> nw;
  auto norm = [&](const std::string& n) {
    const uint16_t* p = T(n, 1, kHidden);
    nw.insert(nw.end(), p, p + kHidden);
  };
  norm(ve + "ln_pre.weight");
  for (int b = 0; b < kDepth; ++b) {
    norm(lay + std::to_string(b) + ".attention_norm.weight");
    norm(lay + std::to_string(b) + ".ffn_norm.weight");
  }
  norm("pre_mm_projector_norm.weight");
  q.memcpy(norms_, nw.data(), nw.size() * 2).wait();
  std::vector<float> tab(2 * kMaxSide * kRopePairs);
  rope_table(10000.0f, tab.data());
  q.memcpy(rope_, tab.data(), tab.size() * 4).wait();

  in_host_ = sycl::malloc_host<uint16_t>(L * kPatchK, q);
  out_host_ = sycl::malloc_host<uint16_t>(L / 4 * kOut, q);
  if (!in_host_ || !out_host_) throw std::runtime_error("NanoVision: pinned staging allocation failed");
}

NanoVision::~NanoVision() {
  q_.wait();
  qc_.wait();
  if (host_) sycl::free(host_, q_);
  if (own_) sycl::free(own_, q_);
  if (in_host_) sycl::free(in_host_, q_);
  if (out_host_) sycl::free(out_host_, q_);
}

std::string NanoVision::check(int gh, int gw) const {
  if (gh < 2 || gw < 2 || gh % 2 || gw % 2) return "patch grid sides must be even and >= 2";
  if (gh > kMaxSide || gw > kMaxSide) return "patch grid larger than " + std::to_string(kMaxSide) + " a side";
  if (gh * gw > max_n_) return "image of " + std::to_string(gh * gw) + " patches exceeds the encoder's " + std::to_string(max_n_);
  return "";
}

void NanoVision::tap(const char* name, const uint16_t* dev, int rows, int cols) {
  if (!tap_) return;
  std::vector<uint16_t> h(static_cast<size_t>(rows) * cols);
  q_.memcpy(h.data(), dev, h.size() * 2).wait();
  tap_(name, h.data(), rows, cols);
}

void NanoVision::encode(const uint16_t* patches, int gh, int gw, uint16_t* out) {
  const std::string why = check(gh, gw);
  if (!why.empty()) throw std::runtime_error("NanoVision: " + why);
  const auto t0 = std::chrono::steady_clock::now();
  const int N = gh * gw, N4 = N / 4;
  const size_t L = static_cast<size_t>(ld_);
  std::memcpy(in_host_, patches, static_cast<size_t>(N) * kPatchK * 2);
  q_.memcpy(o_, in_host_, static_cast<size_t>(N) * kPatchK * 2);
  uint16_t* qkvg = big_;
  uint16_t* qh = big_ + L * kQkvG;
  uint16_t* kh = qh + L * kGroup * kHeadDim;
  uint16_t* vh = kh + L * kGroup * kHeadDim;
  const int Rc = static_cast<int>(std::min<size_t>(2048, L / 4 / 64 * 64));  // FFN rows per pass: g and u fit `big`
  uint16_t* gb = big_;
  uint16_t* ub = big_ + static_cast<size_t>(Rc) * kInter;
  auto norm_w = [&](int i) { return norms_ + static_cast<size_t>(i) * kHidden; };
  auto gemm = [&](int M, int K, int Nc, const uint16_t* x, int ldx, const uint16_t* w, uint16_t* y, int ldo,
                  const uint16_t* res = nullptr, int act = gemm::kActNone) {
    gemm::Desc d;
    d.M = M, d.K = K, d.N = Nc, d.x = x, d.ldx = ldx, d.w = w, d.out = y, d.ldo = ldo, d.out_mode = gemm::kBf16;
    d.residual = res, d.ldr = res ? ldo : 0, d.act = act;
    const std::string err = gemm::check(d);
    if (!err.empty()) throw std::runtime_error("NanoVision: gemm " + err);
    return gemm::run(q_, d);
  };

  Stream st(*this);
  int u = 0;
  sycl::event e = gemm(N, kPatchK, kHidden, o_, kPatchK, st.acquire(u), h_, kHidden);
  st.release(u++, e);
  rmsnorm(q_, h_, N, norm_w(0), kEps, x_);
  tap("embed", x_, N, kHidden);
  for (int b = 0; b < kDepth; ++b) {
    rmsnorm(q_, x_, N, norm_w(1 + 2 * b), kEps, h_);
    for (int g = 0; g < kGroups; ++g) {
      e = gemm(N, kHidden, kQkvG, h_, kHidden, st.acquire(u), qkvg, kQkvG);
      st.release(u++, e);
      rope_split(q_, qkvg, N, gw, kGroup, rope_, qh, kh, vh, ld_);
      attention(q_, qh, kh, vh, N, ld_, kGroup, o_, kHidden, g * kGroup);
    }
    if (b == 0) tap("b00.attn", o_, N, kHidden);
    e = gemm(N, kHidden, kHidden, o_, kHidden, st.acquire(u), x_, kHidden, x_);
    st.release(u++, e);
    rmsnorm(q_, x_, N, norm_w(2 + 2 * b), kEps, h_);
    const uint16_t* w1 = st.acquire(u);
    const uint16_t* w3 = st.acquire(u + 1);
    const uint16_t* w2 = st.acquire(u + 2);
    for (int r0 = 0; r0 < N; r0 += Rc) {
      const int R = std::min(Rc, N - r0);
      const uint16_t* hn = h_ + static_cast<size_t>(r0) * kHidden;
      uint16_t* xr = x_ + static_cast<size_t>(r0) * kHidden;
      gemm(R, kHidden, kInter, hn, kHidden, w1, gb, kInter);
      gemm(R, kHidden, kInter, hn, kHidden, w3, ub, kInter);
      silu_mul(q_, gb, ub, R, kInter, kInter, gb);
      e = gemm(R, kInter, kHidden, gb, kInter, w2, xr, kHidden, xr);
    }
    for (int i = 0; i < 3; ++i) st.release(u++, e);
    char name[8];
    std::snprintf(name, sizeof name, "b%02d", b);
    tap(name, x_, N, kHidden);
  }
  rmsnorm(q_, x_, N, norm_w(1 + 2 * kDepth), kEps, h_);
  tap("norm", h_, N, kHidden);
  merge(q_, h_, gh, gw, o_);
  for (int half = 0; half < 2; ++half) {
    e = gemm(N4, kMergeIn, kHidden / 2, o_, kMergeIn, st.acquire(u), h_ + half * (kHidden / 2), kHidden);
    st.release(u++, e);
  }
  tap("merged", h_, N4, kHidden);
  uint16_t* tb = big_;
  uint16_t* fb = big_ + L / 4 * kOut;
  e = gemm(N4, kHidden, kOut, h_, kHidden, st.acquire(u), tb, kOut, nullptr, gemm::kGeluTanh);
  st.release(u++, e);
  e = gemm(N4, kOut, kOut, tb, kOut, st.acquire(u), fb, kOut);
  st.release(u++, e);
  q_.memcpy(out_host_, fb, static_cast<size_t>(N4) * kOut * 2);
  for (const Region& r : zero_after_) q_.memset(r.p, 0, r.bytes);
  q_.wait();
  qc_.wait();
  std::memcpy(out, out_host_, static_cast<size_t>(N4) * kOut * 2);
  if (tap_) tap_("features", out, N4, kOut);
  last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace crocinfer::model

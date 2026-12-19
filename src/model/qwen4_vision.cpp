// SPDX-License-Identifier: Apache-2.0
// Qwen4 vision tower, see qwen4_vision.h.
#include "model/qwen4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "crocinfer/gemm.h"
#include "io/safetensors.h"

namespace crocinfer::model {
namespace {

using namespace crocinfer::vision;

constexpr size_t kAlign = 256;
size_t align_up(size_t v, size_t a = kAlign) { return (v + a - 1) / a * a; }
constexpr int kQkv = 3 * kHidden;

// Rope inverse frequencies as HF computes them in fp32: 1 / 10000^(2i / 36).
float inv_freq(int i) {
  const float e = static_cast<float>(2 * i) / static_cast<float>(2 * kRopeFreqs);
  return 1.0f / std::pow(10000.0f, e);
}

std::vector<Segment> expand(const std::vector<std::array<int, 3>>& grid) {
  std::vector<Segment> s;
  int start = 0;
  for (const auto& g : grid)
    for (int t = 0; t < g[0]; ++t) {
      s.push_back(Segment{start, g[1], g[2], 0});
      start += g[1] * g[2];
    }
  return s;
}

}  // namespace

int64_t Qwen4Vision::merged_rows(const std::vector<std::array<int, 3>>& grid) {
  int64_t n = 0;
  for (const auto& g : grid) n += static_cast<int64_t>(g[0]) * g[1] * g[2] / 4;
  return n;
}

std::string Qwen4Vision::check(const std::vector<std::array<int, 3>>& grid) const {
  if (grid.empty()) return "no images";
  int64_t n = 0, segs = 0, wgs = 0;
  for (const auto& g : grid) {
    if (g[0] < 1 || g[1] < 2 || g[2] < 2) return "grid t >= 1, h >= 2, w >= 2 needed";
    if (g[1] % 2 || g[2] % 2) return "grid h and w must be even (2x2 merge)";
    if (g[1] > max_pos_ || g[2] > max_pos_) return "grid side larger than the rope table";
    const int64_t hw = static_cast<int64_t>(g[1]) * g[2];
    n += g[0] * hw;
    segs += g[0];
    wgs += g[0] * ((hw + kAttnQueriesPerWg - 1) / kAttnQueriesPerWg);
  }
  if (n > max_n_) return "patches (" + std::to_string(n) + ") exceed the workspace (" + std::to_string(max_n_) + ")";
  if (segs > max_seg_) return "too many images / frames per call";
  if (wgs > max_wgs_) return "too many attention work-groups";
  return "";
}

Qwen4Vision::Qwen4Vision(sycl::queue& q, const std::string& model_dir, int max_patches, int max_segments)
    : q_(q), max_n_(max_patches), max_seg_(max_segments) {
  if (max_patches < 4 || max_patches % 4) throw std::runtime_error("Qwen4Vision: max_patches must be a positive multiple of 4");
  if (max_segments < 1) throw std::runtime_error("Qwen4Vision: max_segments must be >= 1");
  if (!q.is_in_order()) throw std::runtime_error("Qwen4Vision: needs an in-order queue");
  io::SafetensorsModel ckpt(model_dir);
  const std::string pre = "model.visual.";

  // ---- weights: one device allocation; projections stored [K][N] ----------------------------------
  struct Piece {
    std::string name;
    int64_t rows, cols;  // checkpoint [rows][cols] (bf16); transposed pieces become [cols][rows]
    bool transpose;
    size_t off;
  };
  std::vector<Piece> pieces;
  size_t total = 0;
  auto add = [&](const std::string& n, int64_t rows, int64_t cols, bool tr) {
    pieces.push_back({pre + n, rows, cols, tr, total});
    total = align_up(total + 2 * static_cast<size_t>(rows * cols));
    return pieces.size() - 1;
  };
  const size_t i_pe_w = add("patch_embed.proj.weight", kHidden, kPatchIn, true);
  const size_t i_pe_b = add("patch_embed.proj.bias", 1, kHidden, false);
  const size_t i_pos = add("pos_embed.weight", kPosSide * kPosSide, kHidden, false);
  struct BI {
    size_t n1w, n1b, qkv_w, qkv_b, proj_w, proj_b, n2w, n2b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  std::vector<BI> bi(kDepth);
  for (int b = 0; b < kDepth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    bi[b].n1w = add(p + "norm1.weight", 1, kHidden, false);
    bi[b].n1b = add(p + "norm1.bias", 1, kHidden, false);
    bi[b].qkv_w = add(p + "attn.qkv.weight", kQkv, kHidden, true);
    bi[b].qkv_b = add(p + "attn.qkv.bias", 1, kQkv, false);
    bi[b].proj_w = add(p + "attn.proj.weight", kHidden, kHidden, true);
    bi[b].proj_b = add(p + "attn.proj.bias", 1, kHidden, false);
    bi[b].n2w = add(p + "norm2.weight", 1, kHidden, false);
    bi[b].n2b = add(p + "norm2.bias", 1, kHidden, false);
    bi[b].fc1_w = add(p + "mlp.linear_fc1.weight", kInter, kHidden, true);
    bi[b].fc1_b = add(p + "mlp.linear_fc1.bias", 1, kInter, false);
    bi[b].fc2_w = add(p + "mlp.linear_fc2.weight", kHidden, kInter, true);
    bi[b].fc2_b = add(p + "mlp.linear_fc2.bias", 1, kHidden, false);
  }
  const size_t i_mn_w = add("merger.norm.weight", 1, kHidden, false);
  const size_t i_mn_b = add("merger.norm.bias", 1, kHidden, false);
  const size_t i_m1_w = add("merger.linear_fc1.weight", kMergeIn, kMergeIn, true);
  const size_t i_m1_b = add("merger.linear_fc1.bias", 1, kMergeIn, false);
  const size_t i_m2_w = add("merger.linear_fc2.weight", kOutHidden, kMergeIn, true);
  const size_t i_m2_b = add("merger.linear_fc2.bias", 1, kOutHidden, false);

  w_bytes_ = total;
  wmem_ = sycl::malloc_device<uint8_t>(total, q);
  if (!wmem_) throw std::runtime_error("Qwen4Vision: weight allocation failed");
  std::vector<uint16_t> host;
  for (const Piece& pc : pieces) {
    const io::TensorView& t = ckpt.get(pc.name);
    if (t.dtype != io::DType::BF16) throw std::runtime_error("Qwen4Vision: " + pc.name + " is not BF16");
    int64_t numel = 1;
    for (auto d : t.shape) numel *= d;
    if (numel != pc.rows * pc.cols || t.dim(0) != (pc.rows == 1 ? pc.cols : pc.rows))
      throw std::runtime_error("Qwen4Vision: unexpected shape " + t.shape_str() + " of " + pc.name);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
    const size_t n = static_cast<size_t>(numel);
    if (pc.transpose) {
      host.resize(n);
      const int64_t R = pc.rows, C = pc.cols;
      constexpr int64_t B = 64;
      const int nt = static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u));
      std::vector<std::thread> th;
      for (int ti = 0; ti < nt; ++ti)
        th.emplace_back([&, ti] {
          for (int64_t r0 = ti * B; r0 < R; r0 += nt * B)
            for (int64_t c0 = 0; c0 < C; c0 += B)
              for (int64_t r = r0; r < std::min(R, r0 + B); ++r)
                for (int64_t c = c0; c < std::min(C, c0 + B); ++c) host[c * R + r] = src[r * C + c];
        });
      for (auto& t : th) t.join();
      q.memcpy(wmem_ + pc.off, host.data(), n * 2).wait();
    } else {
      q.memcpy(wmem_ + pc.off, src, n * 2).wait();
    }
  }
  auto W = [&](size_t i) { return reinterpret_cast<const uint16_t*>(wmem_ + pieces[i].off); };
  pe_w_ = W(i_pe_w), pe_b_ = W(i_pe_b), pos_ = W(i_pos);
  mn_w_ = W(i_mn_w), mn_b_ = W(i_mn_b), m1_w_ = W(i_m1_w), m1_b_ = W(i_m1_b), m2_w_ = W(i_m2_w), m2_b_ = W(i_m2_b);
  blocks_.resize(kDepth);
  for (int b = 0; b < kDepth; ++b) {
    const BI& i = bi[b];
    blocks_[b] = Block{W(i.n1w), W(i.n1b), W(i.qkv_w), W(i.qkv_b), W(i.proj_w), W(i.proj_b),
                       W(i.n2w), W(i.n2b), W(i.fc1_w), W(i.fc1_b), W(i.fc2_w), W(i.fc2_b)};
  }

  // ---- workspace ----------------------------------------------------------------------------------
  const size_t nrows = align_up(static_cast<size_t>(max_patches), 64);
  ld_ = static_cast<int>(nrows);
  max_pos_ = std::max(max_patches / 2, kPosSide);
  max_wgs_ = max_patches / kAttnQueriesPerWg + max_segments;
  gemm_ws_bytes_ = 16u << 20;
  size_t off = 0;
  auto take = [&](size_t bytes) {
    const size_t o = off;
    off = align_up(off + bytes);
    return o;
  };
  const size_t o_x = take(nrows * kHidden * 2);
  const size_t o_h = take(nrows * kHidden * 2);
  // qkv | qh | kh | vt; the MLP's [N][4304] and the merger's [N/4][4608] reuse it
  const size_t head_elems = static_cast<size_t>(kHeads) * nrows * kHeadDim;
  const size_t big_elems = nrows * kQkv + 3 * head_elems;
  const size_t o_big = take(std::max(big_elems, nrows * kInter) * 2);
  const size_t o_cos = take(nrows * 2 * kRopeFreqs * 4);
  const size_t o_sin = take(nrows * 2 * kRopeFreqs * 4);
  const size_t o_tc = take(static_cast<size_t>(max_pos_) * kRopeFreqs * 4);
  const size_t o_ts = take(static_cast<size_t>(max_pos_) * kRopeFreqs * 4);
  const size_t o_gw = take(gemm_ws_bytes_);
  const size_t desc_bytes = static_cast<size_t>(max_seg_) * sizeof(Segment) + static_cast<size_t>(max_wgs_) * sizeof(AttnWg);
  const size_t o_desc = take(desc_bytes);
  ws_bytes_ = off;
  ws_ = sycl::malloc_device<uint8_t>(ws_bytes_, q);
  staging_ = sycl::malloc_host<uint8_t>(desc_bytes, q);
  if (!ws_ || !staging_) throw std::runtime_error("Qwen4Vision: workspace allocation failed");
  // finite everywhere: attention tiles may read rows past a segment (masked, but multiplied by zero)
  q.memset(ws_, 0, ws_bytes_).wait();
  x_ = reinterpret_cast<uint16_t*>(ws_ + o_x);
  h_ = reinterpret_cast<uint16_t*>(ws_ + o_h);
  big_ = reinterpret_cast<uint16_t*>(ws_ + o_big);
  qkv_ = big_;
  qh_ = big_ + nrows * kQkv;
  kh_ = qh_ + head_elems;
  vt_ = kh_ + head_elems;
  cos_ = reinterpret_cast<float*>(ws_ + o_cos);
  sin_ = reinterpret_cast<float*>(ws_ + o_sin);
  tab_cos_ = reinterpret_cast<float*>(ws_ + o_tc);
  tab_sin_ = reinterpret_cast<float*>(ws_ + o_ts);
  gemm_ws_ = ws_ + o_gw;
  segs_dev_ = reinterpret_cast<Segment*>(ws_ + o_desc);
  wgs_dev_ = reinterpret_cast<AttnWg*>(ws_ + o_desc + static_cast<size_t>(max_seg_) * sizeof(Segment));

  // rope tables: cos / sin of (fp32 pos * fp32 inv_freq), as HF's fp32 cos / sin
  std::vector<float> tc(static_cast<size_t>(max_pos_) * kRopeFreqs), ts(tc.size());
  for (int p = 0; p < max_pos_; ++p)
    for (int f = 0; f < kRopeFreqs; ++f) {
      const float a = static_cast<float>(p) * inv_freq(f);
      tc[p * kRopeFreqs + f] = static_cast<float>(std::cos(static_cast<double>(a)));
      ts[p * kRopeFreqs + f] = static_cast<float>(std::sin(static_cast<double>(a)));
    }
  q.memcpy(tab_cos_, tc.data(), tc.size() * 4).wait();
  q.memcpy(tab_sin_, ts.data(), ts.size() * 4).wait();
}

Qwen4Vision::~Qwen4Vision() {
  try {
    q_.wait();
  } catch (...) {
  }
  if (wmem_) sycl::free(wmem_, q_);
  if (ws_) sycl::free(ws_, q_);
  if (staging_) sycl::free(staging_, q_);
}

void Qwen4Vision::tap(sycl::queue& q, const std::string& name, const uint16_t* src, int rows) {
  for (const auto& [n, dst] : taps_)
    if (n == name) q.memcpy(dst, src, static_cast<size_t>(rows) * kHidden * 2);
}

sycl::event Qwen4Vision::encode(sycl::queue& q, const uint16_t* patches,
                                const std::vector<std::array<int, 3>>& grid_thw, uint16_t* out) {
  const std::string err = check(grid_thw);
  if (!err.empty()) throw std::runtime_error("Qwen4Vision::encode: " + err);
  if (reinterpret_cast<uintptr_t>(patches) % 64) throw std::runtime_error("Qwen4Vision::encode: patches must be 64-byte aligned");
  if (reinterpret_cast<uintptr_t>(out) % 16) throw std::runtime_error("Qwen4Vision::encode: out must be 16-byte aligned");
  const std::vector<Segment> segs = expand(grid_thw);
  const int nseg = static_cast<int>(segs.size());
  const int N = segs.back().start + segs.back().h * segs.back().w;

  // descriptors through host USM (the previous copy out of it has finished before it is rewritten)
  staged_.wait();
  std::memcpy(staging_, segs.data(), nseg * sizeof(Segment));
  AttnWg* wgs_host = reinterpret_cast<AttnWg*>(staging_ + static_cast<size_t>(max_seg_) * sizeof(Segment));
  const int nwgs = make_attn_wgs(segs.data(), nseg, wgs_host, max_wgs_);
  if (nwgs < 0) throw std::runtime_error("Qwen4Vision::encode: too many attention work-groups");
  staged_ = q.memcpy(segs_dev_, staging_, static_cast<size_t>(max_seg_) * sizeof(Segment) + nwgs * sizeof(AttnWg));

  std::vector<std::pair<const char*, sycl::event>> evs;  // timing only
  sycl::event first, last;
  auto rec = [&](const char* what, sycl::event e) {
    if (timing_) evs.push_back({what, e});
    return last = e;
  };
  auto gemm = [&](const uint16_t* x, int M, int K, int ldx, const uint16_t* w, int Nn, const uint16_t* bias, int act,
                  const uint16_t* res, uint16_t* o, int ldo) {
    gemm::Desc d;
    d.M = M, d.K = K, d.N = Nn, d.x = x, d.ldx = ldx, d.w = w, d.out = o, d.ldo = ldo, d.out_mode = gemm::kBf16;
    d.ws = gemm_ws_, d.ws_bytes = gemm_ws_bytes_, d.bias = bias, d.act = act, d.residual = res, d.ldr = ldo;
    // large M: bands of ~2.5 MB of x (64 rows per group), so x is read about once and W stays in L2
    d.m_band = M > 2048 ? std::max(1, (5 << 19) / (64 * K * 2)) : 0;
    return gemm::run(q, d);
  };

  // x = patch_embed(patches) + pos (the position embedding goes through h as the GEMM's residual)
  first = rec("pos_embed", pos_embed(q, segs_dev_, nseg, N, pos_, h_));
  rec("patch_embed", gemm(patches, N, kPatchIn, kPatchIn, pe_w_, kHidden, pe_b_, gemm::kActNone, h_, x_, kHidden));
  rec("rope_table", rope_table(q, segs_dev_, nseg, N, tab_cos_, tab_sin_, max_pos_, cos_, sin_));
  tap(q, "embed", x_, N);

  for (int b = 0; b < kDepth; ++b) {
    const Block& w = blocks_[b];
    rec("layernorm", layernorm(q, x_, N, w.n1w, w.n1b, 1e-6f, h_));
    rec("qkv", gemm(h_, N, kHidden, kHidden, w.qkv_w, kQkv, w.qkv_b, gemm::kActNone, nullptr, qkv_, kQkv));
    rec("rope_split", rope_split(q, qkv_, N, cos_, sin_, qh_, kh_, vt_, ld_));
    rec("attention", attention(q, wgs_dev_, nwgs, qh_, kh_, vt_, ld_, h_));
    rec("proj", gemm(h_, N, kHidden, kHidden, w.proj_w, kHidden, w.proj_b, gemm::kActNone, x_, x_, kHidden));
    rec("layernorm", layernorm(q, x_, N, w.n2w, w.n2b, 1e-6f, h_));
    rec("fc1", gemm(h_, N, kHidden, kHidden, w.fc1_w, kInter, w.fc1_b, gemm::kGeluTanh, nullptr, big_, kInter));
    rec("fc2", gemm(big_, N, kInter, kInter, w.fc2_w, kHidden, w.fc2_b, gemm::kActNone, x_, x_, kHidden));
    if (!taps_.empty()) {
      char name[8];
      std::snprintf(name, sizeof(name), "b%02d", b);
      tap(q, name, x_, N);
    }
  }

  rec("layernorm", layernorm(q, x_, N, mn_w_, mn_b_, 1e-6f, h_));
  tap(q, "merger.norm", h_, N);
  rec("merger", gemm(h_, N / 4, kMergeIn, kMergeIn, m1_w_, kMergeIn, m1_b_, gemm::kGeluErf, nullptr, big_, kMergeIn));
  rec("merger", gemm(big_, N / 4, kMergeIn, kMergeIn, m2_w_, kOutHidden, m2_b_, gemm::kActNone, nullptr, out, kOutHidden));

  if (timing_) {
    last.wait();
    auto ms = [](const sycl::event& e) {
      return (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
              e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
    };
    timing_->stages.clear();
    timing_->attention_ms = 0;
    for (auto& [what, e] : evs) {
      const double t = ms(e);
      if (std::strcmp(what, "attention") == 0) timing_->attention_ms += t;
      auto it = std::find_if(timing_->stages.begin(), timing_->stages.end(), [&](auto& s) { return s.first == what; });
      if (it == timing_->stages.end()) timing_->stages.push_back({what, t});
      else it->second += t;
    }
    timing_->total_ms = (last.get_profiling_info<sycl::info::event_profiling::command_end>() -
                         first.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
  }
  return last;
}

}  // namespace crocinfer::model

// SPDX-License-Identifier: Apache-2.0
#include "tools/pack_plan.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <regex>
#include <set>
#include <stdexcept>
#include <thread>

#include "io/fp8.h"
#include "io/mxfp4.h"

namespace crocinfer::pack {
namespace {

using io::DType;
using io::TensorView;

constexpr const char* kSrcPrefix = "model.language_model.";

void parallel_for(int64_t n, int threads, const std::function<void(int64_t)>& fn) {
  if (threads <= 1 || n <= 1) {
    for (int64_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<int64_t> next{0};
  std::vector<std::thread> pool;
  const int t = static_cast<int>(std::min<int64_t>(threads, n));
  for (int w = 0; w < t; ++w)
    pool.emplace_back([&] {
      for (int64_t i = next++; i < n; i = next++) fn(i);
    });
  for (auto& th : pool) th.join();
}

// A run of consecutive rows (output features) of a [N_total, K_total] nn.Linear weight or of its
// [N_total/128, K_total/128] block-scale matrix.
struct Piece {
  const uint8_t* src;
  int64_t row_begin, rows;
};

// dst[k, noff(piece) + j] = piece.src[row_begin + j, k0 + k] for k < kc: the selected rows of every
// piece, transposed and concatenated along N. dst is [kc, sum(rows)] row major.
template <typename T>
void kn_pack_t(T* dst, const std::vector<Piece>& pieces, int64_t K_total, int64_t k0, int64_t kc, int64_t kb, int64_t ke) {
  int64_t n_out = 0;
  for (const auto& p : pieces) n_out += p.rows;
  constexpr int64_t TB = 32;
  int64_t noff = 0;
  for (const auto& p : pieces) {
    const T* s = reinterpret_cast<const T*>(p.src);
    for (int64_t k1 = kb; k1 < ke; k1 += TB) {
      const int64_t k2 = std::min(ke, k1 + TB);
      for (int64_t j1 = 0; j1 < p.rows; j1 += TB) {
        const int64_t j2 = std::min(p.rows, j1 + TB);
        for (int64_t k = k1; k < k2; ++k) {
          T* d = dst + k * n_out + noff;
          for (int64_t j = j1; j < j2; ++j) d[j] = s[(p.row_begin + j) * K_total + k0 + k];
        }
      }
    }
    noff += p.rows;
  }
  (void)kc;
}

void kn_pack(uint8_t* dst, const std::vector<Piece>& pieces, int64_t K_total, int64_t k0, int64_t kc, size_t es,
             int threads) {
  int64_t n_out = 0;
  for (const auto& p : pieces) n_out += p.rows;
  const int64_t bytes = kc * n_out * static_cast<int64_t>(es);
  const int64_t chunks = (threads > 1 && bytes > (int64_t(4) << 20)) ? std::min<int64_t>(threads * 4, (kc + 31) / 32) : 1;
  const int64_t per = (kc + chunks - 1) / chunks;
  parallel_for(chunks, threads, [&](int64_t c) {
    const int64_t kb = c * per, ke = std::min(kc, kb + per);
    if (kb >= ke) return;
    switch (es) {
      case 1: kn_pack_t(dst, pieces, K_total, k0, kc, kb, ke); break;
      case 2: kn_pack_t(reinterpret_cast<uint16_t*>(dst), pieces, K_total, k0, kc, kb, ke); break;
      case 4: kn_pack_t(reinterpret_cast<uint32_t*>(dst), pieces, K_total, k0, kc, kb, ke); break;
      default: throw std::runtime_error("kn_pack: element size");
    }
  });
}

// ---- dense FP8 (--dense-fp8) ----------------------------------------------------------------

inline float bf16_bits_to_float(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Per-output-column scales of the KN [kc, sum(rows)] matrix the pieces form: amax over the rank's K
// slice of the BF16 source row / 448, clamped at 1e-12 (fp32 arithmetic, as torch does it).
std::vector<float> fp8_col_scales(const std::vector<Piece>& pieces, int64_t K_total, int64_t k0, int64_t kc, int threads) {
  int64_t n_out = 0;
  for (const auto& p : pieces) n_out += p.rows;
  std::vector<float> sc(static_cast<size_t>(n_out));
  std::vector<std::pair<const Piece*, int64_t>> rows;  // (piece, row in piece) per output column
  for (const auto& p : pieces)
    for (int64_t j = 0; j < p.rows; ++j) rows.push_back({&p, j});
  parallel_for((n_out + 255) / 256, threads, [&](int64_t blk) {
    for (int64_t n = blk * 256; n < std::min(n_out, blk * 256 + 256); ++n) {
      const Piece& p = *rows[n].first;
      const uint16_t* r = reinterpret_cast<const uint16_t*>(p.src) + (p.row_begin + rows[n].second) * K_total + k0;
      float amax = 0.f;
      for (int64_t k = 0; k < kc; ++k) amax = std::max(amax, std::fabs(bf16_bits_to_float(r[k])));
      sc[n] = std::max(amax, 1e-12f) / fp8::kE4M3Max;
    }
  });
  return sc;
}

// dst[k, n] = e4m3(clamp(w[n, k0 + k] / scale[n], +-448)), KN [kc, n_out] row major.
void fp8_kn_pack(uint8_t* dst, const std::vector<Piece>& pieces, int64_t K_total, int64_t k0, int64_t kc, int threads) {
  const std::vector<float> sc = fp8_col_scales(pieces, K_total, k0, kc, threads);
  int64_t n_out = 0;
  for (const auto& p : pieces) n_out += p.rows;
  const int64_t chunks = threads > 1 ? std::min<int64_t>(threads * 4, (kc + 31) / 32) : 1;
  const int64_t per = (kc + chunks - 1) / chunks;
  parallel_for(chunks, threads, [&](int64_t c) {
    const int64_t kb = c * per, ke = std::min(kc, kb + per);
    constexpr int64_t TB = 32;
    int64_t noff = 0;
    for (const auto& p : pieces) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(p.src);
      for (int64_t k1 = kb; k1 < ke; k1 += TB) {
        const int64_t k2 = std::min(ke, k1 + TB);
        for (int64_t j1 = 0; j1 < p.rows; j1 += TB) {
          const int64_t j2 = std::min(p.rows, j1 + TB);
          for (int64_t k = k1; k < k2; ++k) {
            uint8_t* d = dst + k * n_out + noff;
            for (int64_t j = j1; j < j2; ++j) {
              float v = bf16_bits_to_float(s[(p.row_begin + j) * K_total + k0 + k]) / sc[noff + j];
              v = std::min(fp8::kE4M3Max, std::max(-fp8::kE4M3Max, v));
              d[j] = fp8::e4m3_from_float(v);
            }
          }
        }
      }
      noff += p.rows;
    }
  });
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string o = "[";
  for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
  return o + "]";
}

class Planner {
 public:
  Planner(const io::SafetensorsModel& m, const ModelDims& d, int rank, int world, int threads, const PlanOptions& opt)
      : m_(m), d_(d), r_(rank), w_(world), threads_(threads), opt_(opt), skip_(opt.dense_fp8_skip) {}

  std::vector<PlanEntry> out;

  const TensorView& src(const std::string& name, DType dt, const std::vector<int64_t>& shape) const {
    const TensorView& t = m_.get(name);
    if (t.dtype != dt || t.shape != shape)
      throw std::runtime_error("unexpected source tensor " + name + ": " + t.dtype_str + " " + t.shape_str() +
                               ", expected " + io::dtype_name(dt) + " " + shape_str(shape));
    return t;
  }

  PlanEntry& add(std::string name, DType dt, Layout layout, Split split, std::vector<int64_t> shape, std::string cat) {
    PlanEntry e;
    e.name = std::move(name);
    e.dtype = dt;
    e.layout = layout;
    e.split = split;
    e.shape = std::move(shape);
    e.nbytes = io::dtype_size(dt);
    for (int64_t s : e.shape) e.nbytes *= static_cast<uint64_t>(s);
    e.category = std::move(cat);
    if (e.name.size() >= kNameBytes) throw std::runtime_error("pack name too long: " + e.name);
    out.push_back(std::move(e));
    return out.back();
  }

  // Verbatim copy (optionally reshaped, e.g. conv [C, 1, k] -> [C, k]).
  void copy(const std::string& s, const std::string& dst, Split split, const std::string& cat,
            std::vector<int64_t> reshape = {}) {
    const TensorView& t = m_.get(s);
    if (t.dtype == DType::Unknown) throw std::runtime_error("unsupported dtype " + t.dtype_str + " for " + s);
    auto& e = add(dst, t.dtype, Layout::RowMajor, split, reshape.empty() ? t.shape : reshape, cat);
    if (e.nbytes != t.nbytes) throw std::runtime_error("reshape changes size of " + s);
    e.sources = {s};
    e.spans = {{t.data, t.nbytes}};
  }

  // Leading-dim row ranges [begin, begin + count) of a row-major tensor, concatenated (column split of a
  // per-channel vector or conv weight). The result shape is {sum(count), rest...}.
  void rows(const std::string& s, const std::string& dst, const std::vector<std::pair<int64_t, int64_t>>& ranges,
            const std::string& cat, std::vector<int64_t> rest = {}) {
    const TensorView& t = m_.get(s);
    const int64_t row_elems = t.numel() / t.shape[0];
    const size_t row_bytes = static_cast<size_t>(row_elems) * io::dtype_size(t.dtype);
    int64_t total = 0;
    for (const auto& [b, c] : ranges) {
      if (b < 0 || b + c > t.shape[0]) throw std::runtime_error("row range out of bounds for " + s);
      total += c;
    }
    std::vector<int64_t> shape{total};
    if (rest.empty()) rest.assign(t.shape.begin() + 1, t.shape.end());
    int64_t rest_elems = 1;
    for (int64_t x : rest) rest_elems *= x;
    if (rest_elems != row_elems) throw std::runtime_error("bad row reshape for " + s);
    shape.insert(shape.end(), rest.begin(), rest.end());
    auto& e = add(dst, t.dtype, Layout::RowMajor, Split::Column, shape, cat);
    e.sources = {s};
    for (const auto& [b, c] : ranges) e.spans.push_back({t.data + b * row_bytes, c * row_bytes});
  }

  // nn.Linear weight [N, K] (or FP8 [N, K] + its block scales) -> KN [kc, sum(rows)].
  void kn(const std::string& s, const std::string& dst, Split split, const std::vector<std::pair<int64_t, int64_t>>& out_rows,
          std::pair<int64_t, int64_t> in_cols, const std::string& cat) {
    const TensorView& t = m_.get(s);
    if (t.shape.size() != 2) throw std::runtime_error("kn: not a matrix: " + s);
    const int64_t N = t.shape[0], K = t.shape[1];
    if (t.dtype == DType::F8_E4M3) throw std::runtime_error("kn: FP8 dense projection not handled yet: " + s);
    if (t.dtype != DType::BF16 && t.dtype != DType::F32) throw std::runtime_error("kn: dtype " + t.dtype_str + " for " + s);
    std::vector<Piece> pieces;
    int64_t n_out = 0;
    for (const auto& [b, c] : out_rows) {
      if (b < 0 || b + c > N) throw std::runtime_error("kn: row range out of bounds for " + s);
      pieces.push_back({t.data, b, c});
      n_out += c;
    }
    const int64_t k0 = in_cols.first, kc = in_cols.second;
    if (k0 < 0 || k0 + kc > K) throw std::runtime_error("kn: column range out of bounds for " + s);
    const int th = threads_;
    if (dense_fp8(dst, t.dtype, kc, n_out)) {
      // FP8 KN weight under the same name, per-column scales next to it (gemv_small scale_per_col)
      auto& e = add(dst, DType::F8_E4M3, Layout::KN, split, {kc, n_out}, cat);
      e.sources = {s};
      e.fill = [pieces, K, k0, kc, th](uint8_t* d) { fp8_kn_pack(d, pieces, K, k0, kc, th); };
      auto& sc = add(dst + "_scale", DType::F32, Layout::KNColScale, split, {n_out}, cat);
      sc.sources = {s};
      sc.fill = [pieces, K, k0, kc, th](uint8_t* d) {
        const std::vector<float> v = fp8_col_scales(pieces, K, k0, kc, th);
        std::memcpy(d, v.data(), v.size() * 4);
      };
      return;
    }
    auto& e = add(dst, t.dtype, Layout::KN, split, {kc, n_out}, cat);
    e.sources = {s};
    const size_t es = io::dtype_size(t.dtype);
    e.fill = [pieces, K, k0, kc, es, th](uint8_t* d) { kn_pack(d, pieces, K, k0, kc, es, th); };
  }

  // --dense-fp8 filter for a KN projection of this rank: BF16, a shape gemv_small runs with
  // per-column scales, at least the minimum size, not on the skip list.
  bool dense_fp8(const std::string& dst, DType dt, int64_t K, int64_t N) const {
    if (!opt_.dense_fp8 || dt != DType::BF16) return false;
    if (!dense_fp8_shape_ok(K, N) || K * N < opt_.dense_fp8_min_numel) return false;
    return !std::regex_search(dst, skip_);
  }

  // Whole-matrix helpers.
  void kn_rep(const std::string& s, const std::string& dst, const std::string& cat) {
    const TensorView& t = m_.get(s);
    kn(s, dst, Split::Replicated, {{0, t.shape[0]}}, {0, t.shape[1]}, cat);
  }
  void kn_col(const std::string& s, const std::string& dst, const std::vector<std::pair<int64_t, int64_t>>& out_rows,
              const std::string& cat) {
    kn(s, dst, Split::Column, out_rows, {0, m_.get(s).shape[1]}, cat);
  }
  void kn_row(const std::string& s, const std::string& dst, std::pair<int64_t, int64_t> in_cols, const std::string& cat) {
    kn(s, dst, Split::Row, {{0, m_.get(s).shape[0]}}, in_cols, cat);
  }

  // Equal share of n for this rank.
  std::pair<int64_t, int64_t> share(int64_t n) const {
    if (n % w_ != 0) throw std::runtime_error("dimension " + std::to_string(n) + " does not split over " + std::to_string(w_));
    return {n / w_ * r_, n / w_};
  }

  void hyper(const std::string& sp, const std::string& dp, bool combine, const std::string& cat) {
    const int64_t hc = static_cast<int64_t>(d_.hc_count) * d_.hidden;
    src(sp + "hc_norm.weight", DType::BF16, {hc});
    src(sp + "input_mix_weight_down.weight", DType::BF16, {d_.hc_lowrank, hc});
    src(sp + "input_mix_weight_up.weight", DType::BF16, {hc, d_.hc_lowrank});
    copy(sp + "hc_norm.weight", dp + "hc_norm.weight", Split::Replicated, cat);
    kn_rep(sp + "input_mix_weight_down.weight", dp + "input_mix_weight_down.weight", cat);
    kn_rep(sp + "input_mix_weight_up.weight", dp + "input_mix_weight_up.weight", cat);
    if (combine) {
      src(sp + "block_inject_weight.weight", DType::BF16, {d_.hc_count, hc});
      kn_rep(sp + "block_inject_weight.weight", dp + "block_inject_weight.weight", cat);
    }
  }

  void full_attention(const std::string& sp, const std::string& dp) {
    const int64_t H = d_.hidden, hd = d_.head_dim;
    const std::string cat = "attention";
    src(sp + "q_proj.weight", DType::BF16, {2 * d_.heads * hd, H});
    src(sp + "k_proj.weight", DType::BF16, {d_.kv_heads * hd, H});
    src(sp + "v_proj.weight", DType::BF16, {d_.kv_heads * hd, H});
    src(sp + "o_proj.weight", DType::BF16, {H, d_.heads * hd});
    // q_proj rows are per head [q (head_dim) | gate (head_dim)]; heads are contiguous.
    const auto [h0, hn] = share(d_.heads);
    const auto [kv0, kvn] = share(d_.kv_heads);
    // q head h reads kv head h / (heads / kv_heads): equal contiguous shares of both line up.
    if (d_.heads % d_.kv_heads != 0) throw std::runtime_error("q heads not a multiple of kv heads");
    kn_col(sp + "q_proj.weight", dp + "q_proj.weight", {{h0 * 2 * hd, hn * 2 * hd}}, cat);
    kn_col(sp + "k_proj.weight", dp + "k_proj.weight", {{kv0 * hd, kvn * hd}}, cat);
    kn_col(sp + "v_proj.weight", dp + "v_proj.weight", {{kv0 * hd, kvn * hd}}, cat);
    kn_row(sp + "o_proj.weight", dp + "o_proj.weight", {h0 * hd, hn * hd}, cat);
    copy(sp + "q_norm.weight", dp + "q_norm.weight", Split::Replicated, cat);
    copy(sp + "k_norm.weight", dp + "k_norm.weight", Split::Replicated, cat);
    // QSA indexer: replicated (every rank selects the same blocks).
    kn_rep(sp + "indexer.index_qk_proj.weight", dp + "indexer.index_qk_proj.weight", "indexer");
    copy(sp + "indexer.q_layernorm.weight", dp + "indexer.q_layernorm.weight", Split::Replicated, "indexer");
    copy(sp + "indexer.k_layernorm.weight", dp + "indexer.k_layernorm.weight", Split::Replicated, "indexer");
  }

  void linear_attention(const std::string& sp, const std::string& dp) {
    const int64_t H = d_.hidden;
    const int64_t kd = static_cast<int64_t>(d_.lin_k_heads) * d_.lin_k_dim;
    const int64_t vd = static_cast<int64_t>(d_.lin_v_heads) * d_.lin_v_dim;
    const std::string cat = "linear_attn";
    src(sp + "in_proj_qkv.weight", DType::BF16, {2 * kd + vd, H});
    src(sp + "in_proj_z.weight", DType::BF16, {vd, H});
    src(sp + "in_proj_a.weight", DType::BF16, {d_.lin_v_heads, H});
    src(sp + "in_proj_b.weight", DType::BF16, {d_.lin_v_heads, H});
    src(sp + "conv1d.weight", DType::BF16, {2 * kd + vd, 1, d_.conv_k});
    src(sp + "A_log", DType::BF16, {d_.lin_v_heads});
    src(sp + "dt_bias", DType::BF16, {d_.lin_v_heads});
    src(sp + "norm.weight", DType::BF16, {d_.lin_v_dim});
    src(sp + "out_proj.weight", DType::BF16, {H, vd});
    // Value head j uses key head j / (v_heads / k_heads) (repeat_interleave), so contiguous halves of
    // both keep every pair on one rank.
    if (d_.lin_v_heads % d_.lin_k_heads != 0) throw std::runtime_error("value heads not a multiple of key heads");
    const auto [kh0, khn] = share(d_.lin_k_heads);
    const auto [vh0, vhn] = share(d_.lin_v_heads);
    const int64_t kdim = d_.lin_k_dim, vdim = d_.lin_v_dim;
    const std::vector<std::pair<int64_t, int64_t>> qkv = {
        {kh0 * kdim, khn * kdim}, {kd + kh0 * kdim, khn * kdim}, {2 * kd + vh0 * vdim, vhn * vdim}};
    kn_col(sp + "in_proj_qkv.weight", dp + "in_proj_qkv.weight", qkv, cat);
    rows(sp + "conv1d.weight", dp + "conv1d.weight", qkv, cat, {d_.conv_k});
    kn_col(sp + "in_proj_z.weight", dp + "in_proj_z.weight", {{vh0 * vdim, vhn * vdim}}, cat);
    kn_col(sp + "in_proj_a.weight", dp + "in_proj_a.weight", {{vh0, vhn}}, cat);
    kn_col(sp + "in_proj_b.weight", dp + "in_proj_b.weight", {{vh0, vhn}}, cat);
    rows(sp + "A_log", dp + "A_log", {{vh0, vhn}}, cat);
    rows(sp + "dt_bias", dp + "dt_bias", {{vh0, vhn}}, cat);
    copy(sp + "norm.weight", dp + "norm.weight", Split::Replicated, cat);  // shared over heads
    kn_row(sp + "out_proj.weight", dp + "out_proj.weight", {vh0 * vdim, vhn * vdim}, cat);
  }

  void moe(const std::string& sp, const std::string& dp) {
    const int64_t H = d_.hidden, I = d_.moe_inter, E = d_.experts, SI = d_.shared_inter, B = d_.block;
    src(sp + "gate.weight", DType::BF16, {E, H});
    src(sp + "shared_expert_gate.weight", DType::BF16, {1, H});
    kn_rep(sp + "gate.weight", dp + "gate.weight", "router");
    kn_rep(sp + "shared_expert_gate.weight", dp + "shared_expert_gate.weight", "router");

    src(sp + "shared_expert.gate_proj.weight", DType::BF16, {SI, H});
    src(sp + "shared_expert.up_proj.weight", DType::BF16, {SI, H});
    src(sp + "shared_expert.down_proj.weight", DType::BF16, {H, SI});
    const auto [s0, sn] = share(SI);
    kn_col(sp + "shared_expert.gate_proj.weight", dp + "shared_expert.gate_proj.weight", {{s0, sn}}, "shared_expert");
    kn_col(sp + "shared_expert.up_proj.weight", dp + "shared_expert.up_proj.weight", {{s0, sn}}, "shared_expert");
    kn_row(sp + "shared_expert.down_proj.weight", dp + "shared_expert.down_proj.weight", {s0, sn}, "shared_expert");

    // Routed experts, FP8 with 128x128 block scales, stacked for moe_decode:
    //   w13 [E, H, 2*Ir] = [gate | up] columns of this rank, s13 [E, H/128, 2*Ir/128]
    //   w2  [E, Ir, H] (input rows of this rank),           s2  [E, Ir/128, H/128]
    const int64_t i0 = share(I).first, in = share(I).second;
    if (i0 % B != 0 || in % B != 0 || H % B != 0) throw std::runtime_error("expert split not aligned to the FP8 block");
    if (opt_.experts_mxfp4) {
      experts_mxfp4(sp, dp, i0, in);
      return;
    }
    std::vector<const uint8_t*> g(E), u(E), dn(E), gs(E), us(E), ds(E);
    std::vector<std::string> names;
    for (int64_t e = 0; e < E; ++e) {
      const std::string ep = sp + "experts." + std::to_string(e) + ".";
      g[e] = src(ep + "gate_proj.weight", DType::F8_E4M3, {I, H}).data;
      u[e] = src(ep + "up_proj.weight", DType::F8_E4M3, {I, H}).data;
      dn[e] = src(ep + "down_proj.weight", DType::F8_E4M3, {H, I}).data;
      gs[e] = src(ep + "gate_proj.weight_scale_inv", DType::F32, {I / B, H / B}).data;
      us[e] = src(ep + "up_proj.weight_scale_inv", DType::F32, {I / B, H / B}).data;
      ds[e] = src(ep + "down_proj.weight_scale_inv", DType::F32, {H / B, I / B}).data;
      for (const char* p : {"gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv",
                            "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"})
        names.push_back(ep + p);
    }
    const int th = threads_;
    {
      auto& e = add(dp + "experts.w13", DType::F8_E4M3, Layout::EKN, Split::Column, {E, H, 2 * in}, "experts");
      e.sources = names;
      e.fill = [=](uint8_t* d) {
        const size_t per = static_cast<size_t>(H) * 2 * in;
        parallel_for(E, th, [&](int64_t x) {
          kn_pack(d + x * per, {{g[x], i0, in}, {u[x], i0, in}}, H, 0, H, 1, 1);
        });
      };
    }
    {
      auto& e = add(dp + "experts.s13", DType::F32, Layout::EKNBlockScale, Split::Column, {E, H / B, 2 * in / B}, "experts");
      e.fill = [=](uint8_t* d) {
        const size_t per = static_cast<size_t>(H / B) * (2 * in / B) * 4;
        for (int64_t x = 0; x < E; ++x)
          kn_pack(d + x * per, {{gs[x], i0 / B, in / B}, {us[x], i0 / B, in / B}}, H / B, 0, H / B, 4, 1);
      };
    }
    {
      auto& e = add(dp + "experts.w2", DType::F8_E4M3, Layout::EKN, Split::Row, {E, in, H}, "experts");
      e.fill = [=](uint8_t* d) {
        const size_t per = static_cast<size_t>(in) * H;
        parallel_for(E, th, [&](int64_t x) { kn_pack(d + x * per, {{dn[x], 0, H}}, I, i0, in, 1, 1); });
      };
    }
    {
      auto& e = add(dp + "experts.s2", DType::F32, Layout::EKNBlockScale, Split::Row, {E, in / B, H / B}, "experts");
      e.fill = [=](uint8_t* d) {
        const size_t per = static_cast<size_t>(in / B) * (H / B) * 4;
        for (int64_t x = 0; x < E; ++x) kn_pack(d + x * per, {{ds[x], 0, H / B}}, I / B, i0 / B, in / B, 4, 1);
      };
    }
  }

  // --experts-mxfp4: the FP8 experts dequantized (fp8 * block scale) and requantized to MXFP4 along
  // their input dimension (io/mxfp4.h), NK rows as moe_mxfp4 reads them:
  //   w1 [E, 2*in, H/2] = gate rows [i0, i0 + in) then up rows, w1_scale [E, 2*in, H/32] E8M0
  //   w2 [E, H, in/2]   = down_proj columns [i0, i0 + in),        w2_scale [E, H, in/32]
  void experts_mxfp4(const std::string& sp, const std::string& dp, int64_t i0, int64_t in) {
    const int64_t H = d_.hidden, I = d_.moe_inter, E = d_.experts, B = d_.block;
    if (H % 32 != 0 || in % 32 != 0) throw std::runtime_error("MXFP4 experts need 32-aligned dimensions");
    std::vector<const uint8_t*> g(E), u(E), dn(E);
    std::vector<const float*> gs(E), us(E), ds(E);
    std::vector<std::string> names;
    for (int64_t e = 0; e < E; ++e) {
      const std::string ep = sp + "experts." + std::to_string(e) + ".";
      g[e] = src(ep + "gate_proj.weight", DType::F8_E4M3, {I, H}).data;
      u[e] = src(ep + "up_proj.weight", DType::F8_E4M3, {I, H}).data;
      dn[e] = src(ep + "down_proj.weight", DType::F8_E4M3, {H, I}).data;
      gs[e] = reinterpret_cast<const float*>(src(ep + "gate_proj.weight_scale_inv", DType::F32, {I / B, H / B}).data);
      us[e] = reinterpret_cast<const float*>(src(ep + "up_proj.weight_scale_inv", DType::F32, {I / B, H / B}).data);
      ds[e] = reinterpret_cast<const float*>(src(ep + "down_proj.weight_scale_inv", DType::F32, {H / B, I / B}).data);
      for (const char* p : {"gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv",
                            "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"})
        names.push_back(ep + p);
    }
    // One output row: n source columns from column c0 of row `row` (row length ld, scale row length
    // ld / B), quantized into nib (n / 2 bytes) and sc (n / 32 bytes).
    auto quant_row = [B](const uint8_t* w, const float* s, int64_t ld, int64_t row, int64_t c0, int64_t n, uint8_t* nib,
                         uint8_t* sc) {
      float v[32];
      for (int64_t b = 0; b < n / 32; ++b) {
        for (int i = 0; i < 32; ++i) {
          const int64_t c = c0 + b * 32 + i;
          v[i] = fp8::e4m3_to_float(w[row * ld + c]) * s[(row / B) * (ld / B) + c / B];
        }
        mxfp4::quantize_block(v, nib + b * 16, sc + b);
      }
    };
    const int th = threads_;
    // w1 and its scales come from the same quantization: each entry recomputes it (cheap next to the
    // read) and keeps its own half.
    auto w1 = [=](uint8_t* d, bool scales) {
      const size_t per = static_cast<size_t>(2 * in) * (scales ? H / 32 : H / 2);
      parallel_for(E, th, [&](int64_t x) {
        std::vector<uint8_t> nib(H / 2), sc(H / 32);
        for (int64_t r = 0; r < 2 * in; ++r) {
          const bool up = r >= in;
          quant_row(up ? u[x] : g[x], up ? us[x] : gs[x], H, i0 + (up ? r - in : r), 0, H, nib.data(), sc.data());
          if (scales) std::memcpy(d + x * per + r * (H / 32), sc.data(), H / 32);
          else std::memcpy(d + x * per + r * (H / 2), nib.data(), H / 2);
        }
      });
    };
    auto w2 = [=](uint8_t* d, bool scales) {
      const size_t per = static_cast<size_t>(H) * (scales ? in / 32 : in / 2);
      parallel_for(E, th, [&](int64_t x) {
        std::vector<uint8_t> nib(in / 2), sc(in / 32);
        for (int64_t r = 0; r < H; ++r) {
          quant_row(dn[x], ds[x], I, r, i0, in, nib.data(), sc.data());
          if (scales) std::memcpy(d + x * per + r * (in / 32), sc.data(), in / 32);
          else std::memcpy(d + x * per + r * (in / 2), nib.data(), in / 2);
        }
      });
    };
    {
      auto& e = add(dp + "experts.w1", DType::U8, Layout::RowMajor, Split::Column, {E, 2 * in, H / 2}, "experts");
      e.sources = names;
      e.fill = [w1](uint8_t* d) { w1(d, false); };
    }
    add(dp + "experts.w1_scale", DType::U8, Layout::RowMajor, Split::Column, {E, 2 * in, H / 32}, "experts").fill =
        [w1](uint8_t* d) { w1(d, true); };
    add(dp + "experts.w2", DType::U8, Layout::RowMajor, Split::Row, {E, H, in / 2}, "experts").fill =
        [w2](uint8_t* d) { w2(d, false); };
    add(dp + "experts.w2_scale", DType::U8, Layout::RowMajor, Split::Row, {E, H, in / 32}, "experts").fill =
        [w2](uint8_t* d) { w2(d, true); };
  }

  void ple(const std::string& sp, const std::string& dp) {
    const std::string cat = "ple";
    copy(sp + "norm_query.weight", dp + "norm_query.weight", Split::Replicated, cat);
    copy(sp + "norm_key.weight", dp + "norm_key.weight", Split::Replicated, cat);
    copy(sp + "norm_conv.weight", dp + "norm_conv.weight", Split::Replicated, cat);
    const TensorView& conv = m_.get(sp + "conv1d.weight");
    copy(sp + "conv1d.weight", dp + "conv1d.weight", Split::Replicated, cat, {conv.shape[0], conv.shape[2]});
    kn_rep(sp + "key_proj.weight", dp + "key_proj.weight", cat);
    kn_rep(sp + "value_proj.weight", dp + "value_proj.weight", cat);
    ple_buffers(sp, dp, Split::Replicated);
  }

  void ple_buffers(const std::string& sp, const std::string& dp, Split split) {
    for (const char* b : {"ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets",
                          "ple_embedding.ngram_heads_vocab_sizes", "ple_embedding.ngram_embedding.weight_scale"})
      copy(sp + b, dp + b, split, "ple");
  }

  void ple_host(const std::string& sp, const std::string& dp) {
    // The checkpoint splits the n-gram table by rows into shard_0 .. shard_{P-1}; concatenated in shard
    // order they form the [rows, dim] table indexed by the hashed n-gram id.
    const std::string base = sp + "ple_embedding.ngram_embedding.shard_";
    std::vector<std::pair<const uint8_t*, size_t>> spans;
    std::vector<std::string> names;
    int64_t rows = 0, dim = -1;
    DType dt = DType::Unknown;
    for (int p = 0;; ++p) {
      const TensorView* t = m_.find(base + std::to_string(p) + ".weight");
      if (!t) break;
      if (t->shape.size() != 2 || (dim >= 0 && (t->shape[1] != dim || t->dtype != dt)))
        throw std::runtime_error("inconsistent n-gram shard " + t->name);
      dim = t->shape[1];
      dt = t->dtype;
      rows += t->shape[0];
      spans.push_back({t->data, t->nbytes});
      names.push_back(t->name);
    }
    if (spans.empty()) throw std::runtime_error("no n-gram table shards under " + base);
    auto& e = add(dp + "ple_embedding.ngram_embedding.weight", dt, Layout::RowMajor, Split::Host, {rows, dim}, "ple_table");
    e.sources = names;
    e.spans = std::move(spans);
    ple_buffers(sp, dp, Split::Host);
  }

  void decoder_layer(const std::string& sp, const std::string& dp, const std::string& type) {
    hyper(sp + "attn_hyper_connection.", dp + "attn_hyper_connection.", true, "hyper_connection");
    hyper(sp + "mlp_hyper_connection.", dp + "mlp_hyper_connection.", true, "hyper_connection");
    if (type == "linear_attention") linear_attention(sp + "linear_attn.", dp + "linear_attn.");
    else if (type == "full_attention") full_attention(sp + "self_attn.", dp + "self_attn.");
    else throw std::runtime_error("unknown layer type " + type);
    moe(sp + "mlp.", dp + "mlp.");
  }

  void run() {
    if (r_ == kHostRank) {
      for (int l : d_.ple_layers) {
        const std::string sp = std::string(kSrcPrefix) + "layers." + std::to_string(l) + ".ple.";
        ple_host(sp, "layers." + std::to_string(l) + ".ple.");
      }
      return;
    }
    const int64_t V = d_.vocab, H = d_.hidden;
    src(std::string(kSrcPrefix) + "embed_tokens.weight", DType::BF16, {V, H});
    copy(std::string(kSrcPrefix) + "embed_tokens.weight", "embed_tokens.weight", Split::Replicated, "embed");
    for (int l = 0; l < d_.layers; ++l) {
      const std::string sp = std::string(kSrcPrefix) + "layers." + std::to_string(l) + ".";
      const std::string dp = "layers." + std::to_string(l) + ".";
      decoder_layer(sp, dp, d_.layer_types.at(l));
      if (std::find(d_.ple_layers.begin(), d_.ple_layers.end(), l) != d_.ple_layers.end()) ple(sp + "ple.", dp + "ple.");
    }
    hyper(std::string(kSrcPrefix) + "hyper_connection_mixer.", "hyper_connection_mixer.", false, "hyper_connection");
    src("lm_head.weight", DType::BF16, {V, H});
    const auto [v0, vn] = share(V);
    kn_col("lm_head.weight", "lm_head.weight", {{v0, vn}}, "lm_head");

    // MTP: same rules. fc_embedding / fc_hidden are dense 2048 x 2048 and replicated.
    if (!d_.mtp_layer_types.empty()) {
      const std::string cat = "mtp";
      copy("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", Split::Replicated, cat);
      copy("mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", Split::Replicated, cat);
      kn_rep("mtp.fc_embedding.weight", "mtp.fc_embedding.weight", cat);
      kn_rep("mtp.fc_hidden.weight", "mtp.fc_hidden.weight", cat);
      hyper("mtp.hyper_connection_mixer.", "mtp.hyper_connection_mixer.", false, cat);
      const size_t first = out.size();
      for (size_t j = 0; j < d_.mtp_layer_types.size(); ++j) {
        const std::string p = "mtp.layers." + std::to_string(j) + ".";
        decoder_layer(p, p, d_.mtp_layer_types[j]);
      }
      for (size_t i = first; i < out.size(); ++i) out[i].category = "mtp";
    }
  }

 private:
  const io::SafetensorsModel& m_;
  const ModelDims& d_;
  int r_, w_, threads_;
  PlanOptions opt_;
  std::regex skip_;
};

int geti(const json::Value& c, const char* k) { return static_cast<int>(c.at(k).as_int()); }

}  // namespace

bool ignored_source(const std::string& name) { return name.rfind("model.visual.", 0) == 0; }

ModelDims read_dims(const json::Value& config, const io::SafetensorsModel& model) {
  const json::Value* tc = config.find("text_config");
  const json::Value& c = tc ? *tc : config;
  ModelDims d;
  d.hidden = geti(c, "hidden_size");
  d.hc_count = geti(c, "hc_count");
  d.hc_lowrank = geti(c, "hc_lowrank");
  d.layers = geti(c, "num_hidden_layers");
  d.vocab = geti(c, "vocab_size");
  d.heads = geti(c, "num_attention_heads");
  d.kv_heads = geti(c, "num_key_value_heads");
  d.head_dim = geti(c, "head_dim");
  d.lin_k_heads = geti(c, "linear_num_key_heads");
  d.lin_v_heads = geti(c, "linear_num_value_heads");
  d.lin_k_dim = geti(c, "linear_key_head_dim");
  d.lin_v_dim = geti(c, "linear_value_head_dim");
  d.conv_k = geti(c, "linear_conv_kernel_dim");
  d.experts = geti(c, "num_experts");
  d.moe_inter = geti(c, "moe_intermediate_size");
  d.shared_inter = geti(c, "shared_expert_intermediate_size");
  for (const auto& t : c.at("layer_types").as_array()) d.layer_types.push_back(t.as_string());
  if (static_cast<int>(d.layer_types.size()) != d.layers) throw std::runtime_error("layer_types length != num_hidden_layers");
  if (const json::Value* mtp = c.find("mtp")) {
    if (const json::Value* lt = mtp->find("layer_types"))
      for (const auto& t : lt->as_array()) d.mtp_layer_types.push_back(t.as_string());
  }
  if (const json::Value* q = config.find("quantization_config")) {
    if (const json::Value* bs = q->find("weight_block_size")) {
      if (bs->size() != 2 || (*bs)[0].as_int() != (*bs)[1].as_int()) throw std::runtime_error("non-square FP8 blocks");
      d.block = static_cast<int>((*bs)[0].as_int());
    }
  }
  // config.json's ple_layer_ids does not match the checkpoint's layer numbering, so take the layers
  // from the tensors that exist.
  std::set<int> ple;
  const std::string pre = std::string(kSrcPrefix) + "layers.";
  for (const auto* t : model.tensors()) {
    if (t->name.rfind(pre, 0) != 0) continue;
    const size_t dot = t->name.find('.', pre.size());
    if (t->name.compare(dot, 5, ".ple.") == 0) ple.insert(std::stoi(t->name.substr(pre.size(), dot - pre.size())));
  }
  d.ple_layers.assign(ple.begin(), ple.end());
  // MTP layers present in the checkpoint must match the config.
  for (size_t j = 0; j < d.mtp_layer_types.size(); ++j)
    if (!model.has("mtp.layers." + std::to_string(j) + ".mlp.gate.weight"))
      throw std::runtime_error("config lists MTP layer " + std::to_string(j) + " but the checkpoint has none");
  return d;
}

std::vector<PlanEntry> build_plan(const io::SafetensorsModel& model, const ModelDims& dims, int rank, int world,
                                  int threads, const PlanOptions& opt) {
  if (world < 1 || (rank != kHostRank && (rank < 0 || rank >= world))) throw std::runtime_error("bad rank/world");
  Planner p(model, dims, rank, world, threads, opt);
  p.run();
  std::set<std::string> names;
  for (const auto& e : p.out)
    if (!names.insert(e.name).second) throw std::runtime_error("duplicate pack name " + e.name);
  return std::move(p.out);
}

}  // namespace crocinfer::pack

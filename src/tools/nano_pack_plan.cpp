// SPDX-License-Identifier: Apache-2.0
#include "tools/nano_pack_plan.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "io/fp8.h"

namespace crocinfer::pack {
namespace {

using io::DType;
using io::TensorView;

constexpr int64_t D = 3072;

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

// Rows [row_begin, row_begin + rows) of a [N_total, K_total] source (nn.Linear weight, or a scale
// matrix with the same row count). src null: zero rows (padding).
struct Rows {
  const TensorView* t = nullptr;
  int64_t row_begin = 0, rows = 0;
};

class Planner {
 public:
  Planner(const io::SafetensorsModel& m, int rank, int world, int threads)
      : m_(m), rank_(rank), world_(world), threads_(threads) {}

  const TensorView& src(const std::string& name) {
    const TensorView* t = m_.find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return *t;
  }
  bool has(const std::string& name) const { return m_.find(name) != nullptr; }

  // A [begin, end) slice of n split over the ranks.
  std::pair<int64_t, int64_t> part(int64_t n) const {
    if (n % world_) throw std::runtime_error("split of " + std::to_string(n) + " over " + std::to_string(world_));
    return {n / world_ * rank_, n / world_};
  }

  // Verbatim copy of a whole tensor (RowMajor, replicated) or of the host-file tensors.
  void copy(const std::string& out, const std::string& name, Split split = Split::Replicated, const char* cat = "other") {
    const TensorView& t = src(name);
    PlanEntry e;
    e.name = out;
    e.dtype = t.dtype;
    e.split = split;
    e.shape = t.shape;
    e.nbytes = t.nbytes;
    e.sources = {name};
    e.spans = {{t.data, t.nbytes}};
    e.category = cat;
    plan_.push_back(std::move(e));
  }

  // Concatenated row ranges of RowMajor tensors with the same row width (e.g. conv taps, norm
  // slices, expert-free 1-D slices: a 1-D tensor is one element per row).
  void rows(const std::string& out, const std::vector<Rows>& rs, Split split, const char* cat) {
    PlanEntry e;
    e.name = out;
    e.split = split;
    e.category = cat;
    int64_t total = 0, width = -1;
    for (const auto& r : rs) {
      const TensorView& t = *r.t;
      const int64_t w = t.shape.size() == 1 ? 1 : t.numel() / t.shape[0];
      if (width >= 0 && w != width) throw std::runtime_error(out + ": row widths differ");
      width = w;
      if (e.dtype == DType::Unknown) e.dtype = t.dtype;
      const size_t es = io::dtype_size(t.dtype);
      e.spans.push_back({t.data + static_cast<size_t>(r.row_begin * w) * es, static_cast<size_t>(r.rows * w) * es});
      e.nbytes += static_cast<uint64_t>(r.rows * w) * es;
      e.sources.push_back(t.name);
      total += r.rows;
    }
    e.shape = rs[0].t->shape.size() == 1 ? std::vector<int64_t>{total} : std::vector<int64_t>{total, width};
    plan_.push_back(std::move(e));
  }

  // BF16 KN [kc, sum(rows) + pad]: the rows of the pieces (columns k0 .. k0 + kc of each), transposed
  // and concatenated along N; pad zero columns at the end.
  void kn_bf16(const std::string& out, const std::vector<Rows>& rs, int64_t k0, int64_t kc, Split split, const char* cat,
               int64_t pad = 0) {
    int64_t n = pad;
    for (const auto& r : rs) n += r.rows;
    PlanEntry e;
    e.name = out;
    e.dtype = DType::BF16;
    e.layout = Layout::KN;
    e.split = split;
    e.shape = {kc, n};
    e.nbytes = static_cast<uint64_t>(kc * n) * 2;
    e.category = cat;
    for (const auto& r : rs) {
      if (r.t->dtype != DType::BF16) throw std::runtime_error(out + ": source " + r.t->name + " is not BF16");
      e.sources.push_back(r.t->name);
    }
    const int threads = threads_;
    e.fill = [rs, k0, kc, n, threads](uint8_t* dst) {
      auto* d = reinterpret_cast<uint16_t*>(dst);
      const int64_t chunks = std::min<int64_t>(std::max(1, threads) * 4, (kc + 31) / 32);
      const int64_t per = (kc + chunks - 1) / chunks;
      parallel_for(chunks, threads, [&](int64_t c) {
        const int64_t kb = c * per, ke = std::min(kc, kb + per);
        for (int64_t k = kb; k < ke; ++k) {
          uint16_t* row = d + k * n;
          int64_t noff = 0;
          for (const auto& r : rs) {
            const auto* s = reinterpret_cast<const uint16_t*>(r.t->data);
            const int64_t K = r.t->shape[1];
            for (int64_t j = 0; j < r.rows; ++j) row[noff + j] = s[(r.row_begin + j) * K + k0 + k];
            noff += r.rows;
          }
          for (int64_t j = noff; j < n; ++j) row[j] = 0;
        }
      });
    };
    plan_.push_back(std::move(e));
  }

  // MXFP8 [sum(rows), kc] e4m3 + _scale U8 [sum(rows), kc / 32] from BF16 weights and their F32
  // qscale_weight (a power of two per 32 inputs).
  void mx8(const std::string& out, const std::vector<std::string>& names, const std::vector<std::pair<int64_t, int64_t>>& row_ranges,
           int64_t k0, int64_t kc, Split split, const char* cat) {
    std::vector<Rows> w, s;
    for (size_t i = 0; i < names.size(); ++i) {
      const TensorView& wt = src(names[i] + ".weight");
      const TensorView& st = src(names[i] + ".qscale_weight");
      if (wt.dtype != DType::BF16 || st.dtype != DType::F32 || st.shape[0] != wt.shape[0] || st.shape[1] * 32 != wt.shape[1])
        throw std::runtime_error(out + ": unexpected MXFP8 source " + names[i]);
      const auto [b, r] = row_ranges[i].second < 0 ? std::pair<int64_t, int64_t>{0, wt.shape[0]} : row_ranges[i];
      w.push_back({&wt, b, r});
      s.push_back({&st, b, r});
    }
    if (k0 % 32 || kc % 32) throw std::runtime_error(out + ": K slice not on 32-blocks");
    int64_t n = 0;
    for (const auto& r : w) n += r.rows;
    const int threads = threads_;
    PlanEntry e;
    e.name = out;
    e.dtype = DType::F8_E4M3;
    e.split = split;
    e.shape = {n, kc};
    e.nbytes = static_cast<uint64_t>(n * kc);
    e.category = cat;
    for (const auto& r : w) e.sources.push_back(r.t->name);
    for (const auto& r : s) e.sources.push_back(r.t->name);
    e.fill = [w, s, k0, kc, n, threads](uint8_t* dst) {
      std::vector<std::pair<int, int64_t>> idx;  // (piece, row) per output row
      for (int p = 0; p < static_cast<int>(w.size()); ++p)
        for (int64_t j = 0; j < w[p].rows; ++j) idx.push_back({p, j});
      parallel_for((n + 63) / 64, threads, [&](int64_t blk) {
        for (int64_t o = blk * 64; o < std::min(n, blk * 64 + 64); ++o) {
          const auto [p, j] = idx[o];
          const int64_t K = w[p].t->shape[1];
          const auto* wr = reinterpret_cast<const uint16_t*>(w[p].t->data) + (w[p].row_begin + j) * K + k0;
          const auto* sr = reinterpret_cast<const float*>(s[p].t->data) + (s[p].row_begin + j) * (K / 32) + k0 / 32;
          uint8_t* d = dst + o * kc;
          for (int64_t k = 0; k < kc; ++k) {
            uint32_t u = static_cast<uint32_t>(wr[k]) << 16;
            float v;
            std::memcpy(&v, &u, 4);
            v /= sr[k / 32];
            v = std::min(fp8::kE4M3Max, std::max(-fp8::kE4M3Max, v));
            d[k] = fp8::e4m3_from_float(v);
          }
        }
      });
    };
    plan_.push_back(std::move(e));
    PlanEntry es;
    es.name = out + "_scale";
    es.dtype = DType::U8;
    es.split = split;
    es.shape = {n, kc / 32};
    es.nbytes = static_cast<uint64_t>(n * (kc / 32));
    es.category = cat;
    for (const auto& r : s) es.sources.push_back(r.t->name);
    es.fill = [s, k0, kc](uint8_t* dst) {
      int64_t o = 0;
      for (const auto& r : s) {
        const int64_t KB = r.t->shape[1];
        for (int64_t j = 0; j < r.rows; ++j, ++o)
          for (int64_t b = 0; b < kc / 32; ++b) {
            const float sc = reinterpret_cast<const float*>(r.t->data)[(r.row_begin + j) * KB + k0 / 32 + b];
            int ex = 0;
            const float m = std::frexp(sc, &ex);  // sc = m * 2^ex, m = 0.5 for a power of two
            if (m != 0.5f) throw std::runtime_error("qscale_weight is not a power of two");
            const int code = ex - 1 + 127;
            if (code < 1 || code > 254) throw std::runtime_error("qscale_weight out of E8M0 range");
            dst[o * (kc / 32) + b] = static_cast<uint8_t>(code);
          }
      }
    };
    plan_.push_back(std::move(es));
  }

  // MXFP4 routed experts of one layer, stacked: w1 rows [i0, i0 + ic), w2 columns [i0, i0 + ic).
  void experts(const std::string& out, const std::string& pre, int E, const char* cat) {
    const TensorView& w1 = src(pre + "experts.0.w1.weight");
    const int64_t I = w1.shape[0], K2 = w1.shape[1];  // 4096, 384
    const auto [i0, ic] = part(I);
    std::vector<const TensorView*> t1, s1, t2, s2;
    for (int e = 0; e < E; ++e) {
      const std::string p = pre + "experts." + std::to_string(e) + ".";
      t1.push_back(&src(p + "w1.weight"));
      s1.push_back(&src(p + "w1.weight_scale"));
      t2.push_back(&src(p + "w2.weight"));
      s2.push_back(&src(p + "w2.weight_scale"));
    }
    const int64_t K = K2 * 2;  // 768
    auto add = [&](const std::string& name, std::vector<int64_t> shape, std::vector<const TensorView*> ts,
                   std::function<void(const TensorView*, uint8_t*)> one, Split split) {
      PlanEntry e;
      e.name = name;
      e.dtype = DType::U8;
      e.split = split;
      e.shape = shape;
      uint64_t per = 1;
      for (size_t k = 1; k < shape.size(); ++k) per *= static_cast<uint64_t>(shape[k]);
      e.nbytes = per * static_cast<uint64_t>(shape[0]);
      e.category = cat;
      for (auto* t : ts) e.sources.push_back(t->name);
      const int threads = threads_;
      e.fill = [ts, one, per, threads](uint8_t* dst) {
        parallel_for(static_cast<int64_t>(ts.size()), threads, [&](int64_t x) { one(ts[x], dst + x * per); });
      };
      plan_.push_back(std::move(e));
    };
    const int64_t a = i0, n = ic;
    add(out + "w1", {E, n, K / 2}, t1, [a, n, K](const TensorView* t, uint8_t* d) { std::memcpy(d, t->data + a * (K / 2), n * (K / 2)); },
        Split::Column);
    add(out + "w1_scale", {E, n, K / 32}, s1,
        [a, n, K](const TensorView* t, uint8_t* d) { std::memcpy(d, t->data + a * (K / 32), n * (K / 32)); }, Split::Column);
    const int64_t Ib = I / 2, Is = I / 32;  // bytes / scales per w2 row
    add(out + "w2", {E, K, n / 2}, t2,
        [a, n, K, Ib](const TensorView* t, uint8_t* d) {
          for (int64_t j = 0; j < K; ++j) std::memcpy(d + j * (n / 2), t->data + j * Ib + a / 2, n / 2);
        },
        Split::Row);
    add(out + "w2_scale", {E, K, n / 32}, s2,
        [a, n, K, Is](const TensorView* t, uint8_t* d) {
          for (int64_t j = 0; j < K; ++j) std::memcpy(d + j * (n / 32), t->data + j * Is + a / 32, n / 32);
        },
        Split::Row);
  }

  // Sparse MQA mixer + indexer under prefix `pre` (e.g. "layers.5.attention.").
  void mqa(const std::string& out, const std::string& pre) {
    const auto [q0, qn] = part(4096);
    mx8(out + "qkv", {pre + "wq", pre + "wk", pre + "wv"}, {{q0, qn}, {0, -1}, {0, -1}}, 0, D, Split::Column, "attention");
    const auto [o0, on] = part(4096);
    mx8(out + "wo", {pre + "wo"}, {{0, -1}}, o0, on, Split::Row, "attention");
    copy(out + "idx_q_norm_w", pre + "indexer.q_input_norm.weight", Split::Replicated, "indexer");
    copy(out + "idx_q_norm_b", pre + "indexer.q_input_norm.bias", Split::Replicated, "indexer");
    mx8(out + "idx_wq", {pre + "indexer.wq_b"}, {{0, -1}}, 0, D, Split::Replicated, "indexer");
    // indexer wk (128) | weights_proj (4), padded to 144 columns for gemv_kn
    kn_bf16(out + "idx_kw", {{&src(pre + "indexer.wk.weight"), 0, 128}, {&src(pre + "indexer.weights_proj.weight"), 0, 4}}, 0, D,
            Split::Replicated, "indexer", 12);
    copy(out + "idx_k_norm_w", pre + "indexer.k_norm.weight", Split::Replicated, "indexer");
    copy(out + "idx_k_norm_b", pre + "indexer.k_norm.bias", Split::Replicated, "indexer");
  }

  // Latent MoE + shared expert under prefix `pre` (e.g. "layers.5." or "mtp_layers.0.").
  void moe(const std::string& out, const std::string& pre) {
    kn_bf16(out + "router", {{&src(pre + "gate.weight"), 0, 512}, {&src(pre + "routed_expert_down_proj.weight"), 0, 768}}, 0, D,
            Split::Replicated, "router");
    copy(out + "router_bias", pre + "router_biases", Split::Replicated, "router");
    experts(out, pre, 512, "experts");
    copy(out + "lat_norm", pre + "routed_expert_norm.weight", Split::Replicated, "router");
    const auto [u0, un] = part(768);
    kn_bf16(out + "up_proj", {{&src(pre + "routed_expert_up_proj.weight"), 0, D}}, u0, un, Split::Row, "router");
    const auto [h0, hn] = part(4096);
    mx8(out + "sh_w1", {pre + "shared_experts.w1"}, {{h0, hn}}, 0, D, Split::Column, "shared_expert");
    mx8(out + "sh_w2", {pre + "shared_experts.w2"}, {{0, -1}}, h0, hn, Split::Row, "shared_expert");
    copy(out + "sc_norm", pre + "shortcut_moe_pre_norm.weight", Split::Replicated, "norms");
  }

  void gdp(const std::string& out, const std::string& pre) {
    const int H = 24;
    const auto [h0, hn] = part(H);
    auto r = [&](const char* name, int64_t per_head) { return Rows{&src(pre + name), h0 * per_head, hn * per_head}; };
    kn_bf16(out + "in_proj",
            {r("wq.weight", 128), r("wk.weight", 384), r("wv.weight", 192), r("wo_gate.weight", 64), r("w_decay.weight", 1),
             r("w_beta.weight", 3)},
            0, D, Split::Column, "gdp");
    rows(out + "conv", {r("q_conv1d.weight", 128), r("k_conv1d.weight", 384), r("v_conv1d.weight", 192)}, Split::Column, "gdp");
    rows(out + "A_log", {r("decay.A_log", 1)}, Split::Column, "gdp");
    rows(out + "dt_bias", {r("decay.dt_bias", 1)}, Split::Column, "gdp");
    rows(out + "o_norm", {r("o_norm.weight", 64)}, Split::Column, "gdp");
    kn_bf16(out + "wo", {{&src(pre + "wo.weight"), 0, D}}, h0 * 64, hn * 64, Split::Row, "gdp");
  }

  std::vector<PlanEntry> take() { return std::move(plan_); }

 private:
  const io::SafetensorsModel& m_;
  int rank_, world_, threads_;
  std::vector<PlanEntry> plan_;
};

}  // namespace

std::vector<NanoBlock> nano_blocks(const json::Value& params) {
  const std::string pat = params.at("hybrid_layer_pattern").as_string();
  std::vector<NanoBlock> out;
  for (int i = 0; i < static_cast<int>(pat.size()); ++i) {
    const char c = pat[i];
    if (c == 'M' || c == '*') {
      NanoBlock b;
      b.gdp = c == 'M';
      b.mixer_sub = i;
      out.push_back(b);
    } else if ((c == '-' || c == 'E') && !out.empty() && out.back().ffn == '.') {
      out.back().ffn = c;
      out.back().ffn_sub = i;
    } else {
      throw std::runtime_error(std::string("hybrid_layer_pattern: unexpected '") + c + "' at " + std::to_string(i));
    }
  }
  return out;
}

bool nano_ignored_source(const std::string& name) {
  return name.rfind("vision_encoder.", 0) == 0 || name.rfind("vision_language_adapter.", 0) == 0 ||
         name.rfind("patch_merger.", 0) == 0 || name.rfind("pre_mm_projector_norm.", 0) == 0;
}

std::vector<PlanEntry> build_nano_plan(const io::SafetensorsModel& model, const json::Value& params, int rank, int world,
                                       int threads) {
  if (world != 2) throw std::runtime_error("the Nano plan is written for world 2");
  Planner p(model, rank, world, threads);
  if (rank == kHostRank) {
    p.copy("tok_embeddings", "tok_embeddings.weight", Split::Host, "embed");
    return p.take();
  }
  const auto blocks = nano_blocks(params);
  for (size_t bi = 0; bi < blocks.size(); ++bi) {
    const NanoBlock& b = blocks[bi];
    const std::string out = "b" + std::to_string(bi) + ".";
    const std::string L = "layers." + std::to_string(b.mixer_sub) + ".";
    p.copy(out + "attn_read", L + "attention_connection.reader.read_logit", Split::Replicated, "connections");
    p.copy(out + "attn_write", L + "attention_connection.writer.write_logit", Split::Replicated, "connections");
    p.copy(out + "attn_retain", L + "attention_connection.writer.discount.retention_logit", Split::Replicated, "connections");
    p.copy(out + "attn_norm", L + "attention_norm.weight", Split::Replicated, "norms");
    if (b.gdp) p.gdp(out, L + "attention.");
    else p.mqa(out, L + "attention.");
    if (b.ffn == '.') continue;
    // MoE tensors live under the mixer sublayer, dense FFN tensors under the FFN sublayer
    const std::string F = b.ffn == 'E' ? L : "layers." + std::to_string(b.ffn_sub) + ".";
    p.copy(out + "ffn_read", F + "ffn_connection.reader.read_logit", Split::Replicated, "connections");
    p.copy(out + "ffn_write", F + "ffn_connection.writer.write_logit", Split::Replicated, "connections");
    p.copy(out + "ffn_retain", F + "ffn_connection.writer.discount.retention_logit", Split::Replicated, "connections");
    p.copy(out + "ffn_norm", F + "ffn_norm.weight", Split::Replicated, "norms");
    if (b.ffn == 'E') {
      p.copy(out + "sc_read", L + "shortcut_moe_reader.read_logit", Split::Replicated, "connections");
      p.moe(out, L);
    } else {
      const auto [h0, hn] = p.part(12288);
      p.mx8(out + "ff_w1", {F + "ffn.ffn.w1"}, {{h0, hn}}, 0, D, Split::Column, "dense_ffn");
      p.mx8(out + "ff_w2", {F + "ffn.ffn.w2"}, {{0, -1}}, h0, hn, Split::Row, "dense_ffn");
    }
  }
  p.copy("norm", "norm.weight", Split::Replicated, "norms");
  p.copy("readout", "wide_residual_readout.read_logit", Split::Replicated, "connections");
  {
    const auto [v0, vn] = p.part(262144);
    p.rows("output", {{&p.src("output.weight"), v0, vn}}, Split::Column, "lm_head");
  }
  // MTP head
  p.copy("mtp.norm_e", "mtp_norm_e.weight", Split::Replicated, "mtp");
  p.copy("mtp.norm_h", "mtp_norm_h.weight", Split::Replicated, "mtp");
  {
    const auto [k0, kn] = p.part(2 * D);
    p.mx8("mtp.linear", {"mtp_linear"}, {{0, -1}}, k0, kn, Split::Row, "mtp");
  }
  p.copy("mtp.attn_norm", "mtp_layers.0.attention_norm.weight", Split::Replicated, "mtp");
  p.mqa("mtp.", "mtp_layers.0.attention.");
  p.copy("mtp.ffn_norm", "mtp_layers.0.ffn_norm.weight", Split::Replicated, "mtp");
  p.moe("mtp.", "mtp_layers.0.");
  p.copy("mtp.out_norm", "mtp_norm.weight", Split::Replicated, "mtp");
  return p.take();
}

}  // namespace crocinfer::pack

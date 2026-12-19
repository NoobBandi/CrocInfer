// SPDX-License-Identifier: Apache-2.0
// Per-Layer Embedding, see include/crocinfer/ple.h.
//
// Kernels: ple_embed (one 128-lane work-group per token: 16 heads x 8 lanes; each lane hashes its
// head and reads 16 bytes of the FP8 row straight from host USM), row_gemv for key | value in one
// launch, ple_gate (one 1024-lane work-group per token: the three grouped norms and the gate, SLM
// segmented sums), ple_conv (8 channels per lane, all M tokens, then the new conv state and the
// n-gram context). Prefill (ple_apply_prefill): key | value on the bf16 DPAS GEMM, the same gate
// kernel, the conv with one work-item per (token, 8 channels) and a separate state write.
#include "crocinfer/ple.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "crocinfer/gemm.h"
#include "crocinfer/gemv_bf16.h"
#include "dev_util.h"

namespace crocinfer {
namespace {

constexpr int kW = 4 * kPleDim;  // 8192, hc_count * hidden
constexpr int kKv = kW + kPleDim;

uint64_t splitmix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}

bool is_prime(int64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (int64_t d = 3; d * d <= v; d += 2)
    if (v % d == 0) return false;
  return true;
}

// shifted token s of history position p (p >= 2), HF _shift_right_ignore_eos
inline int64_t shifted(const int32_t* hist, int p, int s, int32_t eos) {
  for (int k = p - s + 1; k <= p - 1; ++k)
    if (hist[k] == eos) return eos;
  return hist[p - s];
}

inline uint64_t ngram_mix(const int64_t* sh, const uint64_t* mult, int order) {
  uint64_t x = static_cast<uint64_t>(sh[0]) * mult[0];
  for (int s = 1; s < order; ++s) x ^= static_cast<uint64_t>(sh[s]) * mult[s];
  return x;
}

// Norms + gate: one 1024-lane work-group per token, 8 elements per lane, 256 lanes per stream;
// kv [M][8192 + 2048] key | value in, gv / gvn [M][8192] out.
sycl::event submit_gate(sycl::queue& q, int M, const uint16_t* kv, const uint16_t* h, const PleWeights& w,
                        uint16_t* gv, uint16_t* gvn, float eps) {
  const uint16_t* nk = w.norm_key;
  const uint16_t* nq = w.norm_query;
  const uint16_t* nc = w.norm_conv;
  const uint16_t* hin = h;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(1024), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 1024, 1024),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int m = static_cast<int>(it.get_group(0));
                      const int lid = static_cast<int>(it.get_local_id(0));
                      const int c = lid * 8;            // channel in [0, 8192)
                      const int j0 = c % kPleDim;       // position inside the stream
                      float kx[8], hx[8], wk[8], wq[8], wc[8], vv[8];
                      dev::unpack8(dev::ld16(kv + static_cast<size_t>(m) * kKv + c), kx);
                      dev::unpack8(dev::ld16(hin + static_cast<size_t>(m) * kW + c), hx);
                      dev::unpack8(dev::ld16(kv + static_cast<size_t>(m) * kKv + kW + j0), vv);
                      dev::unpack8(dev::ld16(nk + c), wk);
                      dev::unpack8(dev::ld16(nq + c), wq);
                      dev::unpack8(dev::ld16(nc + c), wc);
                      float sk = 0.f, sq = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        sk += kx[j] * kx[j];
                        sq += hx[j] * hx[j];
                      }
                      sk = dev::seg_sum(it, &slm[0], sk, 256);
                      sq = dev::seg_sum(it, &slm[0], sq, 256);
                      const float rk = sycl::rsqrt(sk * (1.0f / kPleDim) + eps);
                      const float rq = sycl::rsqrt(sq * (1.0f / kPleDim) + eps);
                      float dot = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        const float kn = dev::rbf((kx[j] * rk) * (1.0f + wk[j]));
                        const float qn = dev::rbf((hx[j] * rq) * (1.0f + wq[j]));
                        dot += dev::rbf(kn * qn);
                      }
                      dot = dev::seg_sum(it, &slm[0], dot, 256);
                      float g = dev::rbf(dev::rbf(dot) / 45.254833995939045f);  // sqrt(2048)
                      const float ga = dev::rbf(sycl::sqrt(sycl::fmax(sycl::fabs(g), 9.98377799987793e-07f)));
                      g = g > 0.f ? ga : (g < 0.f ? -ga : 0.f);
                      const float sg = dev::rbf(dev::sigmoidf(g));
                      float o[8];
                      float sc = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        o[j] = dev::rbf(sg * vv[j]);
                        sc += o[j] * o[j];
                      }
                      dev::st16(gv + static_cast<size_t>(m) * kW + c, dev::pack8(o));
                      sc = dev::seg_sum(it, &slm[0], sc, 256);
                      const float rc = sycl::rsqrt(sc * (1.0f / kPleDim) + eps);
#pragma unroll
                      for (int j = 0; j < 8; ++j) o[j] = (o[j] * rc) * (1.0f + wc[j]);
                      dev::st16(gvn + static_cast<size_t>(m) * kW + c, dev::pack8(o));
                    });
  });
}

}  // namespace

PleHashParams ple_hash_params(int64_t vocab_size, int64_t base, int64_t divisor, int64_t seed, int ple_layer_index,
                              int32_t eos_token_id) {
  PleHashParams p;
  const uint64_t max_long = (1ull << 63) - 1;
  const uint64_t multiplier_max = max_long / static_cast<uint64_t>(vocab_size > 1 ? vocab_size : 1);
  const uint64_t half_bound = multiplier_max / 2 > 1 ? multiplier_max / 2 : 1;
  const uint64_t base_seed = static_cast<uint64_t>(seed + 10007ll * ple_layer_index);
  for (int i = 0; i < 3; ++i) {
    const uint64_t value = base_seed + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1);
    p.mult[i] = 2 * (splitmix64(value) % half_bound) + 1;
  }
  // primes: global head g gets the (g + 1)-th prime >= base
  int64_t prime = base - 1;
  const int first = ple_layer_index * kPleHeads;
  uint64_t total = 0;
  for (int g = 0; g < first + kPleHeads; ++g) {
    ++prime;
    while (!is_prime(prime)) ++prime;
    if (g >= first) {
      p.mod[g - first] = static_cast<uint64_t>(prime);
      p.off[g - first] = total;
      total += static_cast<uint64_t>(prime);
    }
  }
  p.rows = static_cast<int64_t>((total + divisor - 1) / divisor * divisor);
  p.eos = eos_token_id;
  return p;
}

void ple_ngram_ids_host(const PleHashParams& p, const int32_t ctx[2], const int32_t* tokens, int M, int64_t* ids) {
  std::vector<int32_t> hist(M + 2);
  hist[0] = ctx[0];
  hist[1] = ctx[1];
  for (int i = 0; i < M; ++i) hist[i + 2] = tokens[i];
  for (int i = 0; i < M; ++i) {
    const int pp = i + 2;
    int64_t sh[3];
    for (int s = 0; s < 3; ++s) sh[s] = shifted(hist.data(), pp, s, p.eos);
    for (int h = 0; h < kPleHeads; ++h) {
      const uint64_t x = ngram_mix(sh, p.mult, h < 8 ? 2 : 3);
      ids[static_cast<size_t>(i) * kPleHeads + h] = static_cast<int64_t>(x % p.mod[h] + p.off[h]);
    }
  }
}

void ple_gather_host(const PleHashParams& p, const uint8_t* table, float scale, int32_t ctx[2], const int32_t* tokens,
                     int M, uint16_t* emb) {
  static const auto lut = [] {
    std::array<float, 256> t{};
    for (int b = 0; b < 256; ++b) {
      const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
      float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
      if ((b & 0x7F) == 0x7F) v = std::numeric_limits<float>::quiet_NaN();
      uint32_t u;
      std::memcpy(&u, &v, 4);
      u |= s;
      std::memcpy(&t[b], &u, 4);
    }
    return t;
  }();
  std::vector<int64_t> ids(static_cast<size_t>(M) * kPleHeads);  // any M (prefill chunks)
  ple_ngram_ids_host(p, ctx, tokens, M, ids.data());
  for (int m = 0; m < M; ++m)
    for (int h = 0; h < kPleHeads; ++h) {
      const uint8_t* row = table + static_cast<size_t>(ids[m * kPleHeads + h]) * kPleHeadDim;
      uint16_t* dst = emb + static_cast<size_t>(m) * kPleDim + h * kPleHeadDim;
      for (int i = 0; i < kPleHeadDim; ++i) {
        const float f = lut[row[i]] * scale;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (finite values)
        dst[i] = static_cast<uint16_t>(u >> 16);
      }
    }
  // the context advances to the last two of [ctx | tokens]
  if (M >= 2) {
    ctx[0] = tokens[M - 2], ctx[1] = tokens[M - 1];
  } else if (M == 1) {
    ctx[0] = ctx[1], ctx[1] = tokens[0];
  }
}

size_t ple_part_floats() { return static_cast<size_t>(kPleDim / kRowGemvSlice) * 8 * kKv; }
size_t ple_counter_words() { return static_cast<size_t>((kKv + kRowGemvRows - 1) / kRowGemvRows) * 64; }

sycl::event ple_forward(sycl::queue& q, int M, const int32_t* tokens, uint16_t* h, const PleWeights& w,
                        const PleHashParams& hp, PleState& st, PleScratch& s, float eps,
                        std::vector<sycl::event>* ev) {
  const PleHashParams P = hp;
  const int32_t* ctx = st.ctx;
  int32_t* ctx_next = s.ctx_next;
  int32_t* ids = s.ids;
  uint16_t* emb = s.emb;
  const uint8_t* table = w.table;
  const float scale = w.scale;
  // 1. hash + gather from the (host) table
  sycl::event e1 = q.parallel_for(
      sycl::nd_range<1>(static_cast<size_t>(M) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int m = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int hd = lid / 8, part = lid % 8;
        // history positions p - 2 .. p, p = m + 2 (indices < 2 come from the context)
        auto hist = [&](int k) { return k < 2 ? ctx[k] : tokens[k - 2]; };
        const int pp = m + 2;
        int64_t sh[3];
#pragma unroll
        for (int sidx = 0; sidx < 3; ++sidx) {
          int64_t v = hist(pp - sidx);
          for (int k = pp - sidx + 1; k <= pp - 1; ++k)
            if (hist(k) == P.eos) v = P.eos;
          sh[sidx] = v;
        }
        uint64_t x = static_cast<uint64_t>(sh[0]) * P.mult[0] ^ static_cast<uint64_t>(sh[1]) * P.mult[1];
        if (hd >= 8) x ^= static_cast<uint64_t>(sh[2]) * P.mult[2];
        const uint64_t row = x % P.mod[hd] + P.off[hd];
        if (part == 0) ids[m * kPleHeads + hd] = static_cast<int32_t>(row);
        if (m == 0 && lid < 2) ctx_next[lid] = hist(M + lid);  // last two of [ctx | tokens]
        if (!table) return;  // ids only (checks of the hash with the full-size parameters)
        const sycl::uint4 v = dev::ld16(table + row * kPleHeadDim + part * 16);
        float f[16];
        dev::decode16_e4m3(v, f);
        const float sc = scale * 256.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) f[j] *= sc;
        uint16_t* dst = emb + static_cast<size_t>(m) * kPleDim + hd * kPleHeadDim + part * 16;
        dev::st16(dst, dev::pack8(f));
        dev::st16(dst + 8, dev::pack8(f + 8));
      });
  if (ev) ev->push_back(e1);
  if (!table) return e1;
  return ple_apply(q, M, h, w, st, s, true, eps, ev);
}

sycl::event ple_apply(sycl::queue& q, int M, uint16_t* h, const PleWeights& w, PleState& st, PleScratch& s,
                      bool commit_ctx, float eps, std::vector<sycl::event>* ev) {
  uint16_t* emb = s.emb;
  const int32_t* ctx_next = s.ctx_next;
  // 2. key | value projections in one launch
  RowGemvDesc d;
  d.M = M;
  d.K = kPleDim;
  d.N = kKv;
  d.x = emb;
  d.ldx = kPleDim;
  d.w = w.key_proj;
  d.w2 = w.value_proj;
  d.n_split = kW;
  d.out = s.kv;
  d.ldo = kKv;
  sycl::event e2 = row_gemv(q, d, s.part, s.counters);
  // 3. norms + gate
  sycl::event e3 = submit_gate(q, M, s.kv, h, w, s.gv, s.gvn, eps);
  // 4. dilated depthwise conv over [state | gvn], silu, add, state update, context commit
  const uint16_t* gv = s.gv;
  const uint16_t* gvn = s.gvn;
  const uint16_t* cw = w.conv_w;
  uint16_t* cst = st.conv;
  int32_t* ctx_w = st.ctx;
  uint16_t* hout = h;
  sycl::event e4 = q.parallel_for(
      sycl::nd_range<1>(kW / 8, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int lid = static_cast<int>(it.get_global_id(0));
        const int c0 = lid * 8;
        // weights of 8 channels: [8][4] bf16 = 64 bytes
        float wt[8][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float f[8];
          dev::unpack8(dev::ld16(cw + static_cast<size_t>(c0) * 4 + u * 8), f);
#pragma unroll
          for (int j = 0; j < 8; ++j) wt[u * 2 + j / 4][j % 4] = f[j];
        }
        sycl::uint4 xs[kPleConvState + 8];  // padded sequence, 8 channels per entry
#pragma unroll
        for (int t = 0; t < kPleConvState; ++t) xs[t] = dev::ld16(cst + static_cast<size_t>(t) * kW + c0);
        for (int t = 0; t < M; ++t) xs[kPleConvState + t] = dev::ld16(gvn + static_cast<size_t>(t) * kW + c0);
        for (int t = 0; t < M; ++t) {
          float a[4][8];
#pragma unroll
          for (int k = 0; k < 4; ++k) dev::unpack8(xs[t + 3 * k], a[k]);
          float gvf[8], hf[8], o[8];
          dev::unpack8(dev::ld16(gv + static_cast<size_t>(t) * kW + c0), gvf);
          dev::unpack8(dev::ld16(hout + static_cast<size_t>(t) * kW + c0), hf);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc += wt[j][k] * a[k][j];
            const float cv = dev::rbf(dev::siluf(dev::rbf(acc)));
            o[j] = dev::rbf(hf[j] + dev::rbf(gvf[j] + cv));
          }
          dev::st16(hout + static_cast<size_t>(t) * kW + c0, dev::pack8(o));
        }
        // new state: the last 9 entries of the padded sequence
        for (int t = 0; t < kPleConvState; ++t) dev::st16(cst + static_cast<size_t>(t) * kW + c0, xs[M + t]);
        if (commit_ctx && lid < 2) ctx_w[lid] = ctx_next[lid];
      });
  if (ev) {
    ev->push_back(e2);
    ev->push_back(e3);
    ev->push_back(e4);
  }
  return e4;
}


sycl::event ple_kv_kn(sycl::queue& q, const PleWeights& w, uint16_t* kv_kn) {
  const uint16_t* kp = w.key_proj;
  const uint16_t* vp = w.value_proj;
  // one-time: [k][n] = key_proj[n][k] for n < 8192, value_proj[n - 8192][k] above
  return q.parallel_for(sycl::range<2>(kPleDim, kKv), [=](sycl::id<2> i) {
    const int k = static_cast<int>(i[0]), n = static_cast<int>(i[1]);
    kv_kn[static_cast<size_t>(k) * kKv + n] =
        n < kW ? kp[static_cast<size_t>(n) * kPleDim + k] : vp[static_cast<size_t>(n - kW) * kPleDim + k];
  });
}

std::string ple_prefill_check(int M, const uint16_t* kv_kn, const PleScratch& s) {
  if (M <= kPleConvState) return "M must exceed the conv state (9 rows)";
  gemm::Desc d;
  d.M = M, d.K = kPleDim, d.N = kKv, d.x = s.emb, d.ldx = kPleDim, d.w = kv_kn, d.out = s.kv, d.ldo = kKv;
  return gemm::check(d);
}

sycl::event ple_apply_prefill(sycl::queue& q, int M, uint16_t* h, const PleWeights& w, const uint16_t* kv_kn,
                              PleState& st, const PleScratch& s, float eps, std::vector<sycl::event>* ev) {
  // 1. key | value: one bf16 DPAS GEMM on the KN copy
  gemm::Desc d;
  d.M = M, d.K = kPleDim, d.N = kKv, d.x = s.emb, d.ldx = kPleDim, d.w = kv_kn, d.out = s.kv, d.ldo = kKv;
  d.out_mode = gemm::kBf16;
  sycl::event e1 = gemm::run(q, d);
  // 2. norms + gate, as ple_apply
  sycl::event e2 = submit_gate(q, M, s.kv, h, w, s.gv, s.gvn, eps);
  // 3. conv: every (token, 8 channels) on its own, the same sums in the same order as ple_apply
  const uint16_t* cw = w.conv_w;
  const uint16_t* cst = st.conv;
  const uint16_t* gv = s.gv;
  const uint16_t* gvn = s.gvn;
  uint16_t* hout = h;
  sycl::event e3 = q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(M, kW / 8), sycl::range<2>(1, 256)),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        const int t = static_cast<int>(it.get_global_id(0));
        const int c0 = static_cast<int>(it.get_global_id(1)) * 8;
        // padded sequence [state (9) | gvn]: taps at t, t + 3, t + 6, t + 9 (= gvn[t])
        float a[4][8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int p = t + 3 * k;
          const uint16_t* src = p < kPleConvState ? cst + static_cast<size_t>(p) * kW + c0
                                                  : gvn + static_cast<size_t>(p - kPleConvState) * kW + c0;
          dev::unpack8(dev::ld16(src), a[k]);
        }
        float wt[8][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float f[8];
          dev::unpack8(dev::ld16(cw + static_cast<size_t>(c0) * 4 + u * 8), f);
#pragma unroll
          for (int j = 0; j < 8; ++j) wt[u * 2 + j / 4][j % 4] = f[j];
        }
        float gvf[8], hf[8], o[8];
        dev::unpack8(dev::ld16(gv + static_cast<size_t>(t) * kW + c0), gvf);
        dev::unpack8(dev::ld16(hout + static_cast<size_t>(t) * kW + c0), hf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float acc = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) acc += wt[j][k] * a[k][j];
          const float cv = dev::rbf(dev::siluf(dev::rbf(acc)));
          o[j] = dev::rbf(hf[j] + dev::rbf(gvf[j] + cv));
        }
        dev::st16(hout + static_cast<size_t>(t) * kW + c0, dev::pack8(o));
      });
  // 4. new state: the last 9 inputs (M > 9, so all from gvn), after every read of the old one
  uint16_t* cst_w = st.conv;
  sycl::event e4 = q.parallel_for(sycl::range<2>(kPleConvState, kW / 8), [=](sycl::id<2> i) {
    const int t = static_cast<int>(i[0]), c0 = static_cast<int>(i[1]) * 8;
    dev::st16(cst_w + static_cast<size_t>(t) * kW + c0,
              dev::ld16(gvn + static_cast<size_t>(M - kPleConvState + t) * kW + c0));
  });
  if (ev) {
    ev->push_back(e1);
    ev->push_back(e2);
    ev->push_back(e3);
    ev->push_back(e4);
  }
  return e4;
}

}  // namespace crocinfer

// SPDX-License-Identifier: Apache-2.0
// CPU reference of the Nano sparse MQA + DSA indexer with the served FP8 numerics (see
// include/crocinfer/nano_mqa.h), written independently of the kernels: e4m3 by nearest-value search over
// the code table (ties to the even code), scales by exact power-of-two search, scores and attention
// in double. Shared by test_nano_mqa (random inputs) and its dump mode.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "crocinfer/nano_mqa.h"
#include "test_util.h"

namespace nref {

constexpr int HD = crocinfer::kNanoHeadDim, QH = crocinfer::kNanoQHeads, IH = crocinfer::kNanoIdxHeads, ID = crocinfer::kNanoIdxDim;
constexpr int TOPK = crocinfer::kNanoTopK;

struct E4m3Table {
  float val[127];  // codes 0x00 .. 0x7E, increasing
  E4m3Table() {
    for (int c = 0; c < 127; ++c) {
      const int e = c >> 3, m = c & 7;
      val[c] = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(static_cast<float>(m), -9);
    }
  }
};
inline const E4m3Table& table() {
  static E4m3Table t;
  return t;
}
inline float e4m3_val(uint8_t c) {
  const float v = (c & 0x7F) <= 0x7E ? table().val[c & 0x7F] : NAN;
  return (c & 0x80) ? -v : v;
}
// nearest e4m3 code (|y| <= 448), ties to the even code
inline uint8_t e4m3_enc(float y) {
  const float a = std::fabs(y);
  const float* v = table().val;
  int hi = static_cast<int>(std::lower_bound(v, v + 127, a) - v);
  int c;
  if (hi >= 127) c = 126;
  else if (hi == 0 || v[hi] == a) c = hi;
  else {
    const int lo = hi - 1;
    const double dl = static_cast<double>(a) - v[lo], dh = static_cast<double>(v[hi]) - a;
    c = dl < dh ? lo : dh < dl ? hi : ((lo & 1) ? hi : lo);
  }
  return static_cast<uint8_t>(c | (std::signbit(y) ? 0x80 : 0));
}
// smallest 2^e with 448 * 2^e >= amax (0 when amax == 0)
inline float pow2_scale(float amax) {
  if (amax == 0.f) return 0.f;
  int e;
  std::frexp(static_cast<double>(amax) / 448.0, &e);
  while (448.0 * std::ldexp(1.0, e - 1) >= amax) --e;
  while (448.0 * std::ldexp(1.0, e) < amax) ++e;
  return std::ldexp(1.0f, e);
}
// one group: codes + scale
inline float quant_group(const float* x, int n, uint8_t* codes) {
  float am = 0.f;
  for (int i = 0; i < n; ++i) am = std::max(am, std::fabs(x[i]));
  const float s = pow2_scale(am);
  for (int i = 0; i < n; ++i) codes[i] = s == 0.f ? static_cast<uint8_t>(std::signbit(x[i]) ? 0x80 : 0) : e4m3_enc(x[i] / s);
  return s;
}

// fp32 LayerNorm (double statistics), rounded to bf16
inline void layernorm_bf16(const uint16_t* x16, const uint16_t* w16, const uint16_t* b16, float eps, float* y) {
  double mean = 0, var = 0;
  for (int i = 0; i < ID; ++i) mean += tu::bf(x16[i]);
  mean /= ID;
  for (int i = 0; i < ID; ++i) {
    const double d = tu::bf(x16[i]) - mean;
    var += d * d;
  }
  var /= ID;
  const double rstd = 1.0 / std::sqrt(var + eps);
  for (int i = 0; i < ID; ++i) y[i] = tu::rbf(static_cast<float>((tu::bf(x16[i]) - mean) * rstd * tu::bf(w16[i]) + tu::bf(b16[i])));
}

// Host image of one layer's caches.
struct Cache {
  int cap = 0;
  bool kv8 = true;
  std::vector<uint8_t> kv, ik;
  std::vector<float> iks;
  void init(int capacity, bool fp8) {
    cap = capacity;
    kv8 = fp8;
    kv.assign(static_cast<size_t>(cap) * (fp8 ? crocinfer::kNanoKvRowFp8 : crocinfer::kNanoKvRowBf16), 0);
    ik.assign(static_cast<size_t>(cap) * ID, 0);
    iks.assign(cap, 0.f);
  }
  size_t row_bytes() const { return kv8 ? crocinfer::kNanoKvRowFp8 : crocinfer::kNanoKvRowBf16; }
  // dequantized K (v = false) or V (v = true) of position s
  void kv_row(int s, bool v, double* out) const {
    const uint8_t* r = kv.data() + static_cast<size_t>(s) * row_bytes();
    if (kv8) {
      float sc[4];
      std::memcpy(sc, r + 512, 16);
      for (int d = 0; d < HD; ++d) out[d] = static_cast<double>(e4m3_val(r[(v ? 256 : 0) + d])) * sc[(v ? 2 : 0) + d / 128];
    } else {
      const uint16_t* b = reinterpret_cast<const uint16_t*>(r) + (v ? HD : 0);
      for (int d = 0; d < HD; ++d) out[d] = tu::bf(b[d]);
    }
  }
  // writes position s from bf16 k / v
  void put_kv(int s, const uint16_t* k, const uint16_t* v) {
    uint8_t* r = kv.data() + static_cast<size_t>(s) * row_bytes();
    if (!kv8) {
      std::memcpy(r, k, HD * 2);
      std::memcpy(r + HD * 2, v, HD * 2);
      return;
    }
    float x[128], sc[4];
    for (int g = 0; g < 4; ++g) {
      const uint16_t* src = (g < 2 ? k : v) + (g & 1) * 128;
      for (int i = 0; i < 128; ++i) x[i] = tu::bf(src[i]);
      sc[g] = quant_group(x, 128, r + (g < 2 ? 0 : 256) + (g & 1) * 128);
    }
    std::memcpy(r + 512, sc, 16);
  }
  void put_ik(int s, const float* y) { iks[s] = quant_group(y, ID, ik.data() + static_cast<size_t>(s) * ID); }
};

// Indexer query of one row: q8 values (dequantized by the head scale folded into w) and weights.
struct IdxQuery {
  float q8[IH][ID];  // e4m3 values
  double w[IH];      // float(wi_raw) * 128^-0.5 * 4^-0.5 * sq_h
};
inline IdxQuery make_query(const uint16_t* qi, const uint16_t* wi) {
  IdxQuery r;
  for (int h = 0; h < IH; ++h) {
    float x[ID];
    uint8_t c[ID];
    for (int i = 0; i < ID; ++i) x[i] = tu::bf(qi[h * ID + i]);
    const float sq = quant_group(x, ID, c);
    for (int i = 0; i < ID; ++i) r.q8[h][i] = e4m3_val(c[i]);
    const float wf = tu::bf(wi[h]) * 0.044194173824159216f;
    r.w[h] = static_cast<double>(wf) * sq;
  }
  return r;
}
inline double score(const IdxQuery& q, const Cache& c, int s) {
  const uint8_t* k = c.ik.data() + static_cast<size_t>(s) * ID;
  float kf[ID];
  for (int i = 0; i < ID; ++i) kf[i] = e4m3_val(k[i]);
  double tot = 0;
  for (int h = 0; h < IH; ++h) {
    double d = 0;
    for (int i = 0; i < ID; ++i) d += static_cast<double>(q.q8[h][i]) * kf[i];
    d *= c.iks[s];
    tot += q.w[h] * (d > 0 ? d : 0);
  }
  return tot;
}
// top-k by stable descending sort (ties to the lower position), returned ascending
template <class T>
std::vector<int> topk(const T* sc, int n) {
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  if (n <= TOPK) return idx;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
  idx.resize(TOPK);
  std::sort(idx.begin(), idx.end());
  return idx;
}
// attention of one row over the selection; out [8][256]
inline void attend(const uint16_t* q, const Cache& c, const std::vector<int>& sel, double* out) {
  std::vector<double> K(static_cast<size_t>(sel.size()) * HD), V(K.size());
  for (size_t i = 0; i < sel.size(); ++i) {
    c.kv_row(sel[i], false, &K[i * HD]);
    c.kv_row(sel[i], true, &V[i * HD]);
  }
  std::vector<double> lg(sel.size());
  for (int h = 0; h < QH; ++h) {
    double mx = -1e300;
    for (size_t i = 0; i < sel.size(); ++i) {
      double d = 0;
      for (int j = 0; j < HD; ++j) d += static_cast<double>(tu::bf(q[h * HD + j])) * K[i * HD + j];
      lg[i] = d / 16.0;
      mx = std::max(mx, lg[i]);
    }
    double l = 0;
    for (auto& x : lg) l += (x = std::exp(x - mx));
    for (int j = 0; j < HD; ++j) {
      double a = 0;
      for (size_t i = 0; i < sel.size(); ++i) a += lg[i] * V[i * HD + j];
      out[h * HD + j] = a / l;
    }
  }
}

inline double rel_rms(const std::vector<double>& ref, const std::vector<float>& got) {
  double e = 0, r = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e += (got[i] - ref[i]) * (got[i] - ref[i]);
    r += ref[i] * ref[i];
  }
  return std::sqrt(e / std::max(r, 1e-300));
}

// Set comparison of two selections; near ties: positions in the symmetric difference whose reference
// score lies within tol of the reference's 2048th score.
struct SelCmp {
  int only_a = 0, only_b = 0, near = 0, exact_tie = 0;
};
inline SelCmp compare_sel(const std::vector<int>& a, const std::vector<int>& b, const std::vector<double>& ref_sc,
                          double kth, double tol) {
  SelCmp r;
  std::vector<int> d;
  std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(d));
  for (int s : d) {
    (std::binary_search(a.begin(), a.end(), s) ? r.only_a : r.only_b)++;
    if (ref_sc[s] == kth) r.exact_tie++;
    else if (std::fabs(ref_sc[s] - kth) <= tol) r.near++;
  }
  return r;
}

}  // namespace nref

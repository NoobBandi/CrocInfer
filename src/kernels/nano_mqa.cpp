// SPDX-License-Identifier: Apache-2.0
// Nano sparse MQA + DSA indexer for one rank, see include/b70/nano_mqa.h.
//
// Kernels (all fixed geometry; positions read on the device in decode):
//   append  one sub-group per (row, job): jobs K0 K1 V0 V1 (fp8 groups of 128, or the bf16 copy),
//           the indexer key (LayerNorm, bf16, fp8) and the 4 indexer query heads (fp8, written as the
//           fp16 DPAS B operand, scale folded into the head weight).
//   score   nano_mqa_score.cpp (ESIMD, DPAS); also counts the first radix digit (top 11 bits of the
//           score key) into the row's global histogram.
//   hist x3 pass 0 picks that digit; passes 1, 2: (row, chunk) work-groups, SLM histogram of the next
//           digit (11 / 10 bits) of the score keys that match the prefix so far, merged with integer
//           atomics; the last arriving work-group of the row picks the digit holding the 2048th
//           largest key.
//   bits    (row, chunk): one lane per 32 positions, bitmaps of the keys above / equal to the
//           threshold prefix.
//   list    one work-group per (row, bitmap chunk), offsets from the per-chunk counts of `bits`: the
//           first `remaining` equal keys (lowest positions) join the keys above, written as an
//           increasing position list (dense rows: 0..p).
//   attn    split-K over the list in tiles of 32 keys (decode) or 64 (prefill, as b70::attention):
//           scores against q in SLM, online softmax per head, P V from the tile's V rows in SLM
//           (bf16: dequantized fp8 values are exact in bf16); a merge kernel combines the parts.
#include "b70/nano_mqa.h"

#include <algorithm>
#include <cstring>
#include <limits>

#include "dev_util.h"
#include "kcommon.h"
#include "nano_mqa_impl.h"

namespace b70 {
namespace {

using kc::G;

constexpr int kBins = 2048;
constexpr int kHistChunks = 32;
constexpr int kHistWg = 256;
constexpr int kHistCopies = 1;
constexpr int kBitsChunks = 32;
constexpr int kBitsWg = 256;
constexpr int kListWg = 256;
constexpr int kAttnWg = 256;
constexpr int kCtr = kc::kCtrStride;
constexpr int kJobs = 9;  // K0 K1 V0 V1 IK QI0..QI3

inline sycl::uint4 ldg16(const void* p) { return kc::ld16(p); }
inline void stg16(void* p, const sycl::uint4& v) { *G(reinterpret_cast<sycl::uint4*>(p)) = v; }

inline int32_t first_pos(const int32_t* dev, int host) { return dev ? kc::ldg(dev) : host; }

// ---- append ----------------------------------------------------------------------------------------

struct NanoAppendKernel {
  NanoMqaInputs in;
  int T;
  const int32_t* pos_dev;
  int pos0;
  uint8_t* kv;
  int kv8;
  uint8_t* ik;
  float* iks;
  uint32_t* q_op;
  float* w_eff;
  int32_t* params;

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int wg = static_cast<int>(it.get_group(0));
    const int t = wg / kJobs, job = wg % kJobs;
    const int l = static_cast<int>(it.get_local_id(0));
    auto sg = it.get_sub_group();
    const int base = first_pos(pos_dev, pos0);
    const int ps = base + t;
    if (wg == 0 && l == 0) {
      *G(params) = base;
      *G(params + 1) = T;
    }
    if (job == 4 && !in.ki) return;  // the caller wrote these rows' indexer keys
    const uint16_t* src;
    if (job < 2) src = in.k + static_cast<size_t>(t) * in.ldk + job * 128;
    else if (job < 4) src = in.v + static_cast<size_t>(t) * in.ldv + (job - 2) * 128;
    else if (job == 4) src = in.ki + static_cast<size_t>(t) * in.ldki;
    else src = in.qi + static_cast<size_t>(t) * in.ldqi + (job - 5) * 128;
    const sycl::uint4 raw = ldg16(src + l * 8);
    if (job < 4 && !kv8) {  // bf16 KV row: [K 256 | V 256]
      stg16(kv + static_cast<size_t>(ps) * kNanoKvRowBf16 + (job >= 2 ? 512 : 0) + (job & 1) * 256 + l * 16, raw);
      return;
    }
    float x[8];
    kc::unpack8(raw, x);
    if (job == 4) {  // LayerNorm(eps) of the indexer key, rounded to bf16
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) s += x[j];
      const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) * (1.0f / 128.0f);
      float v = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        x[j] -= mean;
        v += x[j] * x[j];
      }
      const float var = sycl::reduce_over_group(sg, v, sycl::plus<float>()) * (1.0f / 128.0f);
      const float rstd = 1.0f / sycl::sqrt(var + in.eps);
      float w[8], b[8];
      kc::unpack8(ldg16(in.k_norm_w + l * 8), w);
      kc::unpack8(ldg16(in.k_norm_b + l * 8), b);
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = kc::rbf(x[j] * rstd * w[j] + b[j]);
    }
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) am = sycl::fmax(am, sycl::fabs(x[j]));
    am = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
    const float sc = nano::pow2_scale(am);
    const float inv = nano::pow2_inv(sc);
    uint32_t code[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) code[j] = nano::e4m3_encode(x[j] * inv);
    const sycl::uint2 packed(code[0] | (code[1] << 8) | (code[2] << 16) | (code[3] << 24),
                             code[4] | (code[5] << 8) | (code[6] << 16) | (code[7] << 24));
    if (job < 4) {
      uint8_t* row = kv + static_cast<size_t>(ps) * kNanoKvRowFp8;
      *G(reinterpret_cast<sycl::uint2*>(row + (job >= 2 ? 256 : 0) + (job & 1) * 128 + l * 8)) = packed;
      if (l == 0) *G(reinterpret_cast<float*>(row + 512) + job) = sc;
      return;
    }
    if (job == 4) {
      *G(reinterpret_cast<sycl::uint2*>(ik + static_cast<size_t>(ps) * kNanoIdxDim + l * 8)) = packed;
      if (l == 0) *G(iks + ps) = sc;
      return;
    }
    // indexer query head h: fp16 pairs of the DPAS B operand (see nano_mqa_impl.h)
    const int h = job - 5;
    const int n = (t & 3) * 4 + h, ks = l >> 1;
    uint32_t* qb = q_op + static_cast<size_t>((t >> 2) * 8 + ks) * 128;
#pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
      const int i = 2 * (l & 1) + ii;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const uint32_t lo = nano::e4m3_to_half_bits(code[4 * ii + b]);
        const uint32_t hi = nano::e4m3_to_half_bits(code[4 * ii + b + 2]);
        *G(qb + (2 * i + b) * 16 + n) = lo | (hi << 16);
      }
    }
    if (l == 0)
      *G(w_eff + t * 4 + h) = kc::bf16_to_float(kc::ldg(in.wi + static_cast<size_t>(t) * in.ldwi + h)) *
                              nano::kWiScale * sc * 256.0f;
  }
};

// ---- top-k -----------------------------------------------------------------------------------------

// state per row: [0] prefix of the threshold key, [1] bits resolved, [2] how many to take among the
// keys equal to the prefix, [3] done (the prefix bin is taken whole).
struct NanoHistKernel {
  const float* scores;
  int ld;
  const int32_t* first_dev;
  int first_host;
  uint32_t* hist;
  int32_t* state;
  uint32_t* cnt;
  int pass, shift, width;
  int chunks;  // kHistChunks; 1 when the score kernel already counted pass 0 (pick only)
  sycl::local_accessor<uint32_t, 1> h;

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / chunks, c = wg % chunks;
    const int nv = first_pos(first_dev, first_host) + m + 1;
    if (nv <= kNanoTopK) return;
    if (pass > 0 && *G(state + m * 4 + 3)) return;  // the prefix bin was taken whole
    uint32_t* gh = hist + static_cast<size_t>(m) * kBins;
    if (chunks > 1) count_chunk(it, nv, c, m, gh);
    if (chunks > 1 && !kc::last_arriver(it, cnt + static_cast<size_t>(m) * kCtr, chunks)) return;
    pick(it, m, gh);
  }

  void count_chunk(sycl::nd_item<1> it, int nv, int c, int m, uint32_t* gh) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    auto grp = it.get_group();
    uint32_t prefix = 0;
    int pbits = 0, krem = kNanoTopK;
    if (pass > 0) {
      prefix = static_cast<uint32_t>(*G(state + m * 4 + 0));
      pbits = *G(state + m * 4 + 1);
      krem = *G(state + m * 4 + 2);
    }
    for (int i = lid; i < kBins * kHistCopies; i += kHistWg) h[i] = 0u;
    sycl::group_barrier(grp);
    const int csz = ((nv + kHistChunks - 1) / kHistChunks + 15) & ~15;
    const int b0 = c * csz, b1 = sycl::min(nv, b0 + csz);
    const uint32_t mask = (1u << width) - 1u;
    const float* sc = scores + static_cast<size_t>(m) * ld;
    // copy per pair of sub-groups: same-bin atomics of the hot exponent bins spread over the copies
    const uint32_t hb = static_cast<uint32_t>((lid / 32) % kHistCopies) * kBins;
    for (int b = b0 + lid * 4; b < b1; b += kHistWg * 16) {
      sycl::float4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int bb = b + u * kHistWg * 4;
        v[u] = sycl::float4(0.f);
        if (bb < b1) v[u] = *G(reinterpret_cast<const sycl::float4*>(sc + bb));
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = b + u * kHistWg * 4 + j;
          const uint32_t key = nano::score_key(v[u][j]);
          if (i < b1 && (pbits == 0 || (key >> (32 - pbits)) == prefix))
            dev::slm_atomic<uint32_t>(h[hb + ((key >> shift) & mask)]).fetch_add(1u);
        }
    }
    sycl::group_barrier(grp);
    for (int i = lid; i < kBins; i += kHistWg) {
      uint32_t v = 0;
#pragma unroll
      for (int cpy = 0; cpy < kHistCopies; ++cpy) v += h[cpy * kBins + i];
      if (v) kc::dev_atomic<uint32_t>(*G(gh + i)).fetch_add(v);
    }
  }

  // the digit holding the krem-th largest key; resets the row's global histogram
  void pick(sycl::nd_item<1> it, int m, uint32_t* gh) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    auto grp = it.get_group();
    uint32_t prefix = 0;
    int pbits = 0, krem = kNanoTopK;
    if (pass > 0) {
      prefix = static_cast<uint32_t>(*G(state + m * 4 + 0));
      pbits = *G(state + m * 4 + 1);
      krem = *G(state + m * 4 + 2);
    }
    // lane i covers the 8 bins [kBins - 8 (i + 1), kBins - 8 i), scanned from the top
    uint32_t v[8];
    uint32_t sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = kc::dev_atomic<uint32_t>(*G(gh + kBins - 1 - (lid * 8 + j))).load();
      sum += v[j];
    }
    const uint32_t above = sycl::exclusive_scan_over_group(grp, sum, sycl::plus<uint32_t>());
    const uint32_t k = static_cast<uint32_t>(krem);
    if (above < k && k <= above + sum) {
      uint32_t cum = above;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (cum < k && k <= cum + v[j]) {
          const uint32_t d = static_cast<uint32_t>(kBins - 1 - (lid * 8 + j));
          const int nrem = static_cast<int>(k - cum);
          const int nbits = pbits + width;
          *G(state + m * 4 + 0) = static_cast<int32_t>((prefix << width) | d);
          *G(state + m * 4 + 1) = nbits;
          *G(state + m * 4 + 2) = nrem;
          *G(state + m * 4 + 3) = (static_cast<uint32_t>(nrem) == v[j] || nbits >= 32) ? 1 : 0;
        }
        cum += v[j];
      }
    }
    sycl::group_barrier(grp);
#pragma unroll
    for (int j = 0; j < 8; ++j) *G(gh + kBins - 1 - (lid * 8 + j)) = 0u;
  }
};

struct NanoBitsKernel {
  const float* scores;
  int ld;
  const int32_t* first_dev;
  int first_host;
  const int32_t* state;
  uint32_t* gt;
  uint32_t* eq;
  int ldw;
  int32_t* ccnt;  // [rows][kBitsChunks][2]: set bits of gt / eq per chunk

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / kBitsChunks, c = wg % kBitsChunks;
    const int nv = first_pos(first_dev, first_host) + m + 1;
    if (nv <= kNanoTopK) return;
    const uint32_t prefix = static_cast<uint32_t>(*G(state + m * 4 + 0));
    const int pbits = *G(state + m * 4 + 1);
    const int sh = 32 - pbits;
    const int W = (nv + 31) / 32;
    const int cw = (W + kBitsChunks - 1) / kBitsChunks;  // words of a chunk
    const int wend = sycl::min(W, (c + 1) * cw);
    const float* sc = scores + static_cast<size_t>(m) * ld;
    int ng = 0, ne = 0;
    for (int w = c * cw + lid; w < wend; w += kBitsWg) {
      uint32_t g = 0, e = 0;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const sycl::float4 v = *G(reinterpret_cast<const sycl::float4*>(sc + w * 32 + u * 4));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = u * 4 + j;
          const uint32_t key = nano::score_key(v[j]);
          const uint32_t top = sh >= 32 ? 0u : (key >> sh);
          const bool in = w * 32 + i < nv;
          g |= (in && top > prefix) ? (1u << i) : 0u;
          e |= (in && top == prefix) ? (1u << i) : 0u;
        }
      }
      *G(gt + static_cast<size_t>(m) * ldw + w) = g;
      *G(eq + static_cast<size_t>(m) * ldw + w) = e;
      ng += sycl::popcount(g);
      ne += sycl::popcount(e);
    }
    auto grp = it.get_group();
    ng = sycl::reduce_over_group(grp, ng, sycl::plus<int>());
    ne = sycl::reduce_over_group(grp, ne, sycl::plus<int>());
    if (lid == 0) {
      *G(ccnt + (static_cast<size_t>(m) * kBitsChunks + c) * 2) = ng;
      *G(ccnt + (static_cast<size_t>(m) * kBitsChunks + c) * 2 + 1) = ne;
    }
  }
};
inline uint32_t take_low_bits(uint32_t e, int n) {  // the n lowest set bits of e
  uint32_t r = 0;
  while (n > 0 && e) {
    const uint32_t low = e & (~e + 1u);
    r |= low;
    e ^= low;
    --n;
  }
  return r;
}

struct NanoListKernel {
  const int32_t* first_dev;
  int first_host;
  const int32_t* state;
  const uint32_t* gt;
  const uint32_t* eq;
  int ldw;
  const int32_t* ccnt;
  int32_t* list;
  int32_t* count;

  // work-group (row m, chunk c) writes the selected positions of the chunk's words, in order, after
  // those of the chunks before it; ties: the lowest positions of the eq bitmap
  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / kBitsChunks, c = wg % kBitsChunks;
    const int nv = first_pos(first_dev, first_host) + m + 1;
    int32_t* o = list + static_cast<size_t>(m) * kNanoTopK;
    if (nv <= kNanoTopK) {
      for (int i = c * kListWg + lid; i < nv; i += kListWg * kBitsChunks) *G(o + i) = i;
      if (c == 0 && lid == 0) *G(count + m) = nv;
      return;
    }
    auto grp = it.get_group();
    const int r = *G(state + m * 4 + 2);  // to take among the eq positions
    int cg = 0, ce = 0;
    if (lid < kBitsChunks) {
      cg = *G(ccnt + (static_cast<size_t>(m) * kBitsChunks + lid) * 2);
      ce = *G(ccnt + (static_cast<size_t>(m) * kBitsChunks + lid) * 2 + 1);
    }
    const int g_before = sycl::reduce_over_group(grp, lid < c ? cg : 0, sycl::plus<int>());
    const int e_before = sycl::reduce_over_group(grp, lid < c ? ce : 0, sycl::plus<int>());
    if (c == 0) {
      const int g_all = sycl::reduce_over_group(grp, cg, sycl::plus<int>());
      if (lid == 0) *G(count + m) = sycl::min(g_all + r, kNanoTopK);
    }
    const int W = (nv + 31) / 32;
    const int cw = (W + kBitsChunks - 1) / kBitsChunks;
    const int cb = c * cw, ce_w = sycl::min(W, cb + cw);
    constexpr int kMaxR = ((kNanoMaxCapacity / 32 + kBitsChunks - 1) / kBitsChunks + kListWg - 1) / kListWg;
    const int R = (cw + kListWg - 1) / kListWg;
    const int w0 = sycl::min(ce_w, cb + lid * R), w1 = sycl::min(ce_w, w0 + R);
    const uint32_t* g = gt + static_cast<size_t>(m) * ldw;
    const uint32_t* e = eq + static_cast<size_t>(m) * ldw;
    uint32_t gw[kMaxR], ew[kMaxR];
#pragma unroll
    for (int j = 0; j < kMaxR; ++j) {
      const bool in = w0 + j < w1;
      gw[j] = in ? *G(g + w0 + j) : 0u;
      ew[j] = in ? *G(e + w0 + j) : 0u;
    }
    int eqc = 0;
#pragma unroll
    for (int j = 0; j < kMaxR; ++j) eqc += sycl::popcount(ew[j]);
    const int tie_off = e_before + sycl::exclusive_scan_over_group(grp, eqc, sycl::plus<int>());
    int left = sycl::clamp(r - tie_off, 0, eqc);
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < kMaxR; ++j) {
      const uint32_t t = take_low_bits(ew[j], left);
      left -= sycl::popcount(t);
      gw[j] |= t;
      cnt += sycl::popcount(gw[j]);
    }
    int off = g_before + sycl::min(r, e_before) + sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
#pragma unroll
    for (int j = 0; j < kMaxR; ++j) {
      uint32_t f = gw[j];
      while (f) {
        const int b = sycl::ctz(f);
        if (off < kNanoTopK) *G(o + off) = (w0 + j) * 32 + b;
        ++off;
        f &= f - 1u;
      }
    }
  }
};

// ---- attention -------------------------------------------------------------------------------------

struct NanoAttnParams {
  const uint16_t* q;
  int ldq;
  const uint8_t* kv;
  const int32_t* list;
  const int32_t* count;
  int parts;
  float* acc_out;  // [rows][parts][8][256]
  float* ml_out;   // [rows][parts][8][2]
  uint32_t* cnt;   // [rows] * kCtr
  uint16_t* out;
  int ldo;
};

// TL keys per tile, LPK = 256 / TL work-items per key (each covers 256 / LPK dims of the key)
template <bool KV8, int TL>
struct NanoAttnKernel {
  static constexpr int kTile = TL, LPK = kAttnWg / TL;
  NanoAttnParams p;
  sycl::local_accessor<float, 1> qs;        // [8][256]
  sycl::local_accessor<float, 1> scp;       // [64][8][4]
  sycl::local_accessor<float, 1> pr;        // [8][64]
  sycl::local_accessor<int32_t, 1> toks;    // [64]
  sycl::local_accessor<sycl::uint4, 1> vt;  // [64][32]: the tile's V rows (bf16)
  sycl::local_accessor<float, 1> mstate;    // [8]
  sycl::local_accessor<float, 1> lstate;    // [8]
  sycl::local_accessor<float, 1> astate;    // [8]

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / p.parts, part = wg % p.parts;
    const int32_t* lst = p.list + static_cast<size_t>(m) * kNanoTopK;
    const int n = *G(p.count + m);
    int chunk = (n + p.parts - 1) / p.parts;
    chunk = (chunk + kTile - 1) / kTile * kTile;
    const int k0 = part * chunk;
    const int k1 = sycl::min(n, k0 + chunk);
    auto grp = it.get_group();
    {
      float f[8];
      kc::unpack8(ldg16(p.q + static_cast<size_t>(m) * p.ldq + lid * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) qs[lid * 8 + j] = f[j];
    }
    const int h = lid / 32, dg = lid % 32;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if (lid < kNanoQHeads) {
      mstate[lid] = kNegInf;
      lstate[lid] = 0.f;
    }
    sycl::group_barrier(grp);
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    constexpr float kScale = 0.0625f;  // 256^-0.5

    for (int t0 = k0; t0 < k1; t0 += kTile) {
      const int nt = sycl::min(kTile, k1 - t0);
      if (lid < kTile) toks[lid] = *G(lst + (lid < nt ? t0 + lid : t0));
      sycl::group_barrier(grp);
      {
        const int t = lid / LPK, qd = lid % LPK;
        float s[kNanoQHeads];
        if constexpr (KV8) {
          const uint8_t* row = p.kv + static_cast<size_t>(toks[t]) * kNanoKvRowFp8;
          constexpr int C = 16 / LPK;  // 16-byte pieces per work-item, 16 LPK bytes apart
          sycl::uint4 kb[C], vb[C];
#pragma unroll
          for (int c = 0; c < C; ++c) kb[c] = ldg16(row + c * 16 * LPK + qd * 16);
#pragma unroll
          for (int c = 0; c < C; ++c) vb[c] = ldg16(row + 256 + c * 16 * LPK + qd * 16);
          const sycl::float4 scl = *G(reinterpret_cast<const sycl::float4*>(row + 512));
          float slo[kNanoQHeads], shi[kNanoQHeads];
#pragma unroll
          for (int hh = 0; hh < kNanoQHeads; ++hh) slo[hh] = shi[hh] = 0.f;
#pragma unroll
          for (int c = 0; c < C; ++c) {
            float kf[16];
            dev::decode16_e4m3(kb[c], kf);
            const int d = c * 16 * LPK + qd * 16;
#pragma unroll
            for (int hh = 0; hh < kNanoQHeads; ++hh) {
              const float* qh = &qs[hh * kNanoHeadDim + d];
              float a = 0.f;
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(qh + u * 4);
                a += kf[u * 4] * x[0] + kf[u * 4 + 1] * x[1] + kf[u * 4 + 2] * x[2] + kf[u * 4 + 3] * x[3];
              }
              if (c * 16 * LPK < 128) slo[hh] += a;
              else shi[hh] += a;
            }
          }
          const float k0s = scl[0] * 256.0f, k1s = scl[1] * 256.0f;
#pragma unroll
          for (int hh = 0; hh < kNanoQHeads; ++hh) s[hh] = slo[hh] * k0s + shi[hh] * k1s;
#pragma unroll
          for (int c = 0; c < C; ++c) {
            float vf[16];
            dev::decode16_e4m3(vb[c], vf);
            const float vs = scl[c * 16 * LPK < 128 ? 2 : 3] * 256.0f;
            sycl::uint4 w0, w1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {  // dequantized fp8 values are exact in bf16: truncate
              w0[u] = (sycl::bit_cast<uint32_t>(vf[2 * u] * vs) >> 16) |
                      (sycl::bit_cast<uint32_t>(vf[2 * u + 1] * vs) & 0xFFFF0000u);
              w1[u] = (sycl::bit_cast<uint32_t>(vf[8 + 2 * u] * vs) >> 16) |
                      (sycl::bit_cast<uint32_t>(vf[8 + 2 * u + 1] * vs) & 0xFFFF0000u);
            }
            vt[t * 32 + c * 2 * LPK + qd * 2] = w0;
            vt[t * 32 + c * 2 * LPK + qd * 2 + 1] = w1;
          }
        } else {
          const uint16_t* row = reinterpret_cast<const uint16_t*>(p.kv + static_cast<size_t>(toks[t]) * kNanoKvRowBf16);
          constexpr int CB = 32 / LPK;  // 8-dim pieces per work-item, 8 LPK dims apart
          sycl::uint4 kb[CB], vb[CB];
#pragma unroll
          for (int c = 0; c < CB; ++c) kb[c] = ldg16(row + c * 8 * LPK + qd * 8);
#pragma unroll
          for (int c = 0; c < CB; ++c) vb[c] = ldg16(row + kNanoHeadDim + c * 8 * LPK + qd * 8);
#pragma unroll
          for (int hh = 0; hh < kNanoQHeads; ++hh) s[hh] = 0.f;
#pragma unroll
          for (int c = 0; c < CB; ++c) {
            float kf[8];
            kc::unpack8(kb[c], kf);
            const int d = c * 8 * LPK + qd * 8;
#pragma unroll
            for (int hh = 0; hh < kNanoQHeads; ++hh) {
              const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(&qs[hh * kNanoHeadDim + d]);
              const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(&qs[hh * kNanoHeadDim + d + 4]);
              s[hh] += kf[0] * a[0] + kf[1] * a[1] + kf[2] * a[2] + kf[3] * a[3] + kf[4] * b[0] + kf[5] * b[1] +
                       kf[6] * b[2] + kf[7] * b[3];
            }
          }
#pragma unroll
          for (int c = 0; c < CB; ++c) vt[t * 32 + c * LPK + qd] = vb[c];
        }
#pragma unroll
        for (int hh = 0; hh < kNanoQHeads; ++hh) scp[(t * kNanoQHeads + hh) * LPK + qd] = s[hh];
      }
      sycl::group_barrier(grp);
      // online softmax: sub-group h2 owns head h2, TL / 16 keys per lane
      if (lid < kNanoQHeads * 16) {
        const int h2 = lid / 16, l16 = lid % 16;
        auto sg = it.get_sub_group();
        float sv[TL / 16];
        float tmax = kNegInf;
#pragma unroll
        for (int u = 0; u < TL / 16; ++u) {
          const int key = u * 16 + l16;
          const float* a = &scp[(key * kNanoQHeads + h2) * LPK];
          float sum = (a[0] + a[1]) + (a[2] + a[3]);
          if constexpr (LPK == 8) sum += (a[4] + a[5]) + (a[6] + a[7]);
          sv[u] = key < nt ? sum * kScale : kNegInf;
          tmax = sycl::fmax(tmax, sv[u]);
        }
        tmax = sycl::reduce_over_group(sg, tmax, sycl::maximum<float>());
        const float mold = mstate[h2];
        const float mnew = sycl::fmax(mold, tmax);
        float tsum = 0.f;
#pragma unroll
        for (int u = 0; u < TL / 16; ++u) {
          const int key = u * 16 + l16;
          const float pv = key < nt ? sycl::exp(sv[u] - mnew) : 0.f;
          pr[h2 * kTile + key] = pv;
          tsum += pv;
        }
        tsum = sycl::reduce_over_group(sg, tsum, sycl::plus<float>());
        if (l16 == 0) {
          const float alpha = mold == kNegInf ? 0.f : sycl::exp(mold - mnew);
          lstate[h2] = lstate[h2] * alpha + tsum;
          mstate[h2] = mnew;
          astate[h2] = alpha;
        }
      }
      sycl::group_barrier(grp);
      {
        const float alpha = astate[h];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
      }
      for (int t = 0; t < nt; t += 8) {
        sycl::uint4 vv[8];
        float pw[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          vv[u] = vt[(t + u) * 32 + dg];
          pw[u] = pr[h * kTile + t + u];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          float vf[8];
          kc::unpack8(vv[u], vf);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[j] += pw[u] * vf[j];
        }
      }
      sycl::group_barrier(grp);
    }
    float lrun = lstate[h];
    if (p.parts > 1) {
      const float mrun = mstate[h];
      const size_t base = (static_cast<size_t>(m) * p.parts + part) * kNanoQHeads + h;
#pragma unroll
      for (int j = 0; j < 8; j += 4)
        *G(reinterpret_cast<sycl::float4*>(p.acc_out + base * kNanoHeadDim + dg * 8 + j)) =
            sycl::float4(acc[j], acc[j + 1], acc[j + 2], acc[j + 3]);
      if (dg == 0) {
        *G(p.ml_out + base * 2) = mrun;
        *G(p.ml_out + base * 2 + 1) = lrun;
      }
      return;  // merged by NanoMergeKernel
    }
    const float il = 1.0f / lrun;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= il;
    sycl::uint4 o;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      o[i] = static_cast<uint32_t>(kc::float_to_bf16(acc[2 * i])) |
             (static_cast<uint32_t>(kc::float_to_bf16(acc[2 * i + 1])) << 16);
    stg16(p.out + static_cast<size_t>(m) * p.ldo + h * kNanoHeadDim + dg * 8, o);
  }
};

// Merge of the split-K parts: one 64-lane work-group per (row, head), 4 dims per lane.
struct NanoMergeKernel {
  const float* acc;  // [rows][parts][8][256]
  const float* ml;   // [rows][parts][8][2]
  int parts;
  uint16_t* out;
  int ldo;

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / kNanoQHeads, h = wg % kNanoQHeads;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const size_t b0 = static_cast<size_t>(m) * parts * kNanoQHeads + h;
    float mx = kNegInf, l = 0.f;
    sycl::float4 a(0.f);
    for (int pp = 0; pp < parts; pp += 8) {  // online: 8 parts' loads in flight per step
      float mv[8], lv[8];
      sycl::float4 av[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const size_t b = b0 + sycl::min(pp + u, parts - 1) * kNanoQHeads;
        mv[u] = *G(ml + b * 2);
        lv[u] = *G(ml + b * 2 + 1);
        av[u] = *G(reinterpret_cast<const sycl::float4*>(acc + b * kNanoHeadDim + lid * 4));
      }
      float bm = mx;
#pragma unroll
      for (int u = 0; u < 8; ++u)
        if (pp + u < parts) bm = sycl::fmax(bm, mv[u]);
      if (bm == kNegInf) continue;
      const float r = mx == kNegInf ? 0.f : sycl::exp(mx - bm);
      l *= r;
      a *= r;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (pp + u >= parts || mv[u] == kNegInf) continue;
        const float sc = sycl::exp(mv[u] - bm);
        l += sc * lv[u];
        a += sc * av[u];
      }
      mx = bm;
    }
    const float il = 1.0f / l;
    const sycl::uint2 o(static_cast<uint32_t>(kc::float_to_bf16(a[0] * il)) | (static_cast<uint32_t>(kc::float_to_bf16(a[1] * il)) << 16),
                        static_cast<uint32_t>(kc::float_to_bf16(a[2] * il)) | (static_cast<uint32_t>(kc::float_to_bf16(a[3] * il)) << 16));
    *G(reinterpret_cast<sycl::uint2*>(out + static_cast<size_t>(m) * ldo + h * kNanoHeadDim + lid * 4)) = o;
  }
};

// ---- scratch layout ----------------------------------------------------------------------------------

inline size_t align64(size_t x) { return (x + 63) & ~static_cast<size_t>(63); }
inline int score_ld(int capacity) { return (capacity + 63) / 64 * 64; }

struct Layout {
  size_t params, q_op, w_eff, scores, hist, state, counters, gt, eq, ccnt, list, count, attn, attn_ctr, total;
  int ld, ldw, rows;
};

// rows: rows of scores / histograms / bitmaps; qrows: rows of the query operand and weights;
// lrows: rows of the selection lists; prows x parts: split-K partials
Layout layout(int capacity, int rows, int qrows, int lrows, int prows, int parts) {
  Layout L{};
  L.ld = score_ld(capacity);
  L.ldw = L.ld / 32;
  L.rows = rows;
  const int qr8 = (qrows + 7) / 8 * 8;
  size_t o = 0;
  auto take = [&](size_t bytes) {
    const size_t at = o;
    o = align64(o + bytes);
    return at;
  };
  L.params = take(64);
  L.q_op = take(static_cast<size_t>(qr8 / 4) * 8 * 128 * 4);
  L.w_eff = take(static_cast<size_t>(qr8) * 4 * 4);
  L.scores = take(static_cast<size_t>(rows) * L.ld * 4);
  L.hist = take(static_cast<size_t>(rows) * kBins * 4);
  L.state = take(static_cast<size_t>(rows) * 4 * 4);
  L.counters = take(static_cast<size_t>(rows) * kCtr * 4);
  L.gt = take(static_cast<size_t>(rows) * L.ldw * 4);
  L.eq = take(static_cast<size_t>(rows) * L.ldw * 4);
  L.ccnt = take(static_cast<size_t>(rows) * kBitsChunks * 2 * 4);
  L.list = take(static_cast<size_t>(lrows) * kNanoTopK * 4);
  L.count = take(static_cast<size_t>(lrows) * 4);
  L.attn = take(static_cast<size_t>(prows) * parts * kNanoQHeads * (kNanoHeadDim + 2) * 4);
  L.attn_ctr = take(static_cast<size_t>(prows) * kCtr * 4);
  L.total = o;
  return L;
}

NanoMqaScratchView make_view(void* scratch, const Layout& L, int prows, int parts) {
  auto* b = static_cast<uint8_t*>(scratch);
  NanoMqaScratchView v;
  v.params = reinterpret_cast<int32_t*>(b + L.params);
  v.q_op = reinterpret_cast<uint32_t*>(b + L.q_op);
  v.w_eff = reinterpret_cast<float*>(b + L.w_eff);
  v.scores = reinterpret_cast<float*>(b + L.scores);
  v.ld = L.ld;
  v.hist = reinterpret_cast<uint32_t*>(b + L.hist);
  v.state = reinterpret_cast<int32_t*>(b + L.state);
  v.counters = reinterpret_cast<uint32_t*>(b + L.counters);
  v.gt = reinterpret_cast<uint32_t*>(b + L.gt);
  v.eq = reinterpret_cast<uint32_t*>(b + L.eq);
  v.ldw = L.ldw;
  v.ccnt = reinterpret_cast<int32_t*>(b + L.ccnt);
  v.list = reinterpret_cast<int32_t*>(b + L.list);
  v.count = reinterpret_cast<int32_t*>(b + L.count);
  v.attn = reinterpret_cast<float*>(b + L.attn);
  v.attn_ctr = reinterpret_cast<uint32_t*>(b + L.attn_ctr);
  v.rows = L.rows;
  (void)prows;
  (void)parts;
  return v;
}

Layout decode_layout(int capacity, int parts) {
  return layout(capacity, kNanoMaxDecodeRows, kNanoMaxDecodeRows, kNanoMaxDecodeRows, kNanoMaxDecodeRows, parts);
}
Layout prefill_layout(int capacity, int max_rows, int rows_per_pass) {
  return layout(capacity, rows_per_pass, max_rows, max_rows, 0, 1);
}

// ---- launches ----------------------------------------------------------------------------------------

using Events = std::vector<sycl::event>;
inline void rec(Events* ev, const sycl::event& e) {
  if (ev) ev->push_back(e);
}

void submit_append(sycl::queue& q, const NanoMqaInputs& in, const NanoMqaCache& c, int T, const int32_t* pos_dev,
                   int pos0, const NanoMqaScratchView& v, Events* ev) {
  const NanoAppendKernel k{in, T, pos_dev, pos0, c.kv, c.kv_format == NanoKvFormat::Fp8 ? 1 : 0, c.ik, c.iks,
                       v.q_op, v.w_eff, v.params};
  rec(ev, q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kJobs * 16, 16), k));
}

// top-k of `rows` score rows whose row 0 sits at position first (device or host), lists out
void submit_topk(sycl::queue& q, const NanoMqaScratchView& v, int rows, const int32_t* first_dev, int first_host,
                 int32_t* list, int32_t* count, bool sparse, Events* ev) {
  if (sparse) {  // the score kernel counted the first digit
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
    for (int p = 0; p < 3; ++p)
      rec(ev, q.submit([&](sycl::handler& cg) {
        const int chunks = p == 0 ? 1 : kHistChunks;
        NanoHistKernel k{v.scores, v.ld, first_dev, first_host, v.hist, v.state, v.counters, p, shifts[p], widths[p],
                         chunks, sycl::local_accessor<uint32_t, 1>(sycl::range<1>(p == 0 ? 1 : kBins * kHistCopies), cg)};
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * chunks * kHistWg, kHistWg), k);
      }));
    const NanoBitsKernel bk{v.scores, v.ld, first_dev, first_host, v.state, v.gt, v.eq, v.ldw, v.ccnt};
    rec(ev, q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kBitsChunks * kBitsWg, kBitsWg), bk));
  }
  const NanoListKernel lk{first_dev, first_host, v.state, v.gt, v.eq, v.ldw, v.ccnt, list, count};
  rec(ev, q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kBitsChunks * kListWg, kListWg), lk));
}

sycl::event submit_attn(sycl::queue& q, const NanoMqaInputs& in, const NanoMqaCache& c, int rows, const int32_t* list,
                        const int32_t* count, int parts, float* scratch, uint32_t* ctr, uint16_t* out, int ldo,
                        Events* ev) {
  NanoAttnParams p{};
  p.q = in.q;
  p.ldq = in.ldq;
  p.kv = c.kv;
  p.list = list;
  p.count = count;
  p.parts = parts;
  p.acc_out = scratch;
  p.ml_out = scratch ? scratch + static_cast<size_t>(rows) * parts * kNanoQHeads * kNanoHeadDim : nullptr;
  p.cnt = ctr;
  p.out = out;
  p.ldo = ldo;
  const bool kv8 = c.kv_format == NanoKvFormat::Fp8;
  sycl::event e = q.submit([&](sycl::handler& cg) {
    auto mk = [&](auto tag) {
      using K = decltype(tag);
      return K{p,
               sycl::local_accessor<float, 1>(sycl::range<1>(kNanoQHeads * kNanoHeadDim), cg),
               sycl::local_accessor<float, 1>(sycl::range<1>(kAttnWg * kNanoQHeads), cg),
               sycl::local_accessor<float, 1>(sycl::range<1>(kNanoQHeads * K::kTile), cg),
               sycl::local_accessor<int32_t, 1>(sycl::range<1>(K::kTile), cg),
               sycl::local_accessor<sycl::uint4, 1>(sycl::range<1>(K::kTile * kNanoHeadDim / 8), cg),
               sycl::local_accessor<float, 1>(sycl::range<1>(kNanoQHeads), cg),
               sycl::local_accessor<float, 1>(sycl::range<1>(kNanoQHeads), cg),
               sycl::local_accessor<float, 1>(sycl::range<1>(kNanoQHeads), cg)};
    };
    const sycl::nd_range<1> nr(static_cast<size_t>(rows) * parts * kAttnWg, kAttnWg);
    // split-K decode: 32-key tiles (twice the work-groups at the same parts count); prefill: 64
    if (parts > 1) {
      if (kv8) cg.parallel_for(nr, mk(NanoAttnKernel<true, 32>{}));
      else cg.parallel_for(nr, mk(NanoAttnKernel<false, 32>{}));
    } else {
      if (kv8) cg.parallel_for(nr, mk(NanoAttnKernel<true, 64>{}));
      else cg.parallel_for(nr, mk(NanoAttnKernel<false, 64>{}));
    }
  });
  if (parts == 1) return e;
  if (ev) ev->push_back(e);
  const NanoMergeKernel mk2{p.acc_out, p.ml_out, parts, out, ldo};
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kNanoQHeads * 64, 64), mk2);
}

const char* check_common(const NanoMqaInputs& in, const NanoMqaCache& c, const void* scratch, const void* out, int ldo) {
  const auto al = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (!in.q || !in.k || !in.v || !in.qi || !in.wi || (in.ki && (!in.k_norm_w || !in.k_norm_b))) return "null input";
  if (!c.kv || !c.ik || !c.iks || !scratch || !out) return "null pointer";
  if (c.capacity < 64 || c.capacity % 64 || c.capacity > kNanoMaxCapacity) return "capacity";
  if (in.ldq % 8 || in.ldk % 8 || in.ldv % 8 || in.ldqi % 8 || in.ldki % 8 || in.ldwi < 4 || ldo % 8)
    return "row strides";
  if (!al(c.kv, 64) || !al(c.ik, 64) || !al(c.iks, 64) || !al(scratch, 64)) return "caches / scratch must be 64-byte aligned";
  if (!al(in.q, 16) || !al(in.k, 16) || !al(in.v, 16) || !al(in.qi, 16) || (in.ki && !al(in.ki, 16)) || !al(out, 16))
    return "inputs / output must be 16-byte aligned";
  return "";
}

}  // namespace

size_t nano_mqa_decode_scratch_bytes(int capacity, int parts) { return decode_layout(capacity, parts).total; }
size_t nano_mqa_prefill_scratch_bytes(int capacity, int max_rows, int rows_per_pass) {
  return prefill_layout(capacity, max_rows, rows_per_pass).total;
}

NanoMqaScratchView nano_mqa_decode_view(void* scratch, int capacity, int parts) {
  return make_view(scratch, decode_layout(capacity, parts), kNanoMaxDecodeRows, parts);
}
NanoMqaScratchView nano_mqa_prefill_view(void* scratch, int capacity, int max_rows, int rows_per_pass) {
  return make_view(scratch, prefill_layout(capacity, max_rows, rows_per_pass), 0, 1);
}

NanoMqaSelection nano_mqa_decode_selection(const void* scratch, int capacity, int parts) {
  const NanoMqaScratchView v = nano_mqa_decode_view(const_cast<void*>(scratch), capacity, parts);
  return {v.list, v.count};
}
const float* nano_mqa_decode_scores(const void* scratch, int capacity, int* ld) {
  const NanoMqaScratchView v = nano_mqa_decode_view(const_cast<void*>(scratch), capacity, 32);
  if (ld) *ld = v.ld;
  return v.scores;
}

const char* nano_mqa_decode_check(const NanoMqaDecode& d) {
  if (d.T < 1 || d.T > kNanoMaxDecodeRows) return "T must be 1..8";
  if (!d.pos) return "null pos";
  if (d.parts < 1 || d.parts > 64) return "parts must be 1..64";
  return check_common(d.in, d.cache, d.scratch, d.out, d.ldo);
}

sycl::event nano_mqa_decode(sycl::queue& q, const NanoMqaDecode& d, std::vector<sycl::event>* ev) {
  const NanoMqaScratchView v = nano_mqa_decode_view(d.scratch, d.cache.capacity, d.parts);
  submit_append(q, d.in, d.cache, d.T, d.pos, 0, v, ev);
  nano::ScoreLaunch sl{};
  sl.ik = d.cache.ik;
  sl.iks = d.cache.iks;
  sl.q_op = v.q_op;
  sl.w_eff = v.w_eff;
  sl.params = v.params;
  sl.scores = v.scores;
  sl.ld = v.ld;
  sl.rows = d.T;
  sl.row0 = 0;
  sl.capacity = d.cache.capacity;
  sl.hist = v.hist;
  rec(ev, nano::submit_scores(q, sl));
  submit_topk(q, v, d.T, d.pos, 0, v.list, v.count, true, ev);
  const sycl::event e = submit_attn(q, d.in, d.cache, d.T, v.list, v.count, d.parts, v.attn, v.attn_ctr, d.out, d.ldo, ev);
  rec(ev, e);
  return e;
}

NanoMqaSelection nano_mqa_prefill_selection(const void* scratch, int capacity, int max_rows, int rows_per_pass) {
  const NanoMqaScratchView v = nano_mqa_prefill_view(const_cast<void*>(scratch), capacity, max_rows, rows_per_pass);
  return {v.list, v.count};
}

const char* nano_mqa_prefill_check(const NanoMqaPrefill& d) {
  if (d.T < 1 || d.T > d.max_rows) return "T must be 1..max_rows";
  if (d.rows_per_pass < 8 || d.rows_per_pass % 8) return "rows_per_pass must be a positive multiple of 8";
  if (d.pos0 < 0 || d.pos0 + d.T > d.cache.capacity) return "positions past the capacity";
  return check_common(d.in, d.cache, d.scratch, d.out, d.ldo);
}

sycl::event nano_mqa_prefill(sycl::queue& q, const NanoMqaPrefill& d, std::vector<sycl::event>* ev) {
  const NanoMqaScratchView v = nano_mqa_prefill_view(d.scratch, d.cache.capacity, d.max_rows, d.rows_per_pass);
  submit_append(q, d.in, d.cache, d.T, nullptr, d.pos0, v, ev);
  const int R = d.rows_per_pass;
  for (int r0 = 0; r0 < d.T; r0 += R) {
    const int rows = std::min(R, d.T - r0);
    const bool sparse = d.pos0 + r0 + rows > kNanoTopK;  // the block's last row sees more than 2048
    if (sparse) {
      nano::ScoreLaunch sl{};
      sl.ik = d.cache.ik;
      sl.iks = d.cache.iks;
      sl.q_op = v.q_op;
      sl.w_eff = v.w_eff;
      sl.params = nullptr;
      sl.first_host = d.pos0 + r0;
      sl.scores = v.scores;
      sl.ld = v.ld;
      sl.rows = rows;
      sl.row0 = r0;
      sl.capacity = d.cache.capacity;
      sl.hist = v.hist;
      rec(ev, nano::submit_scores(q, sl));
    }
    submit_topk(q, v, rows, nullptr, d.pos0 + r0, v.list + static_cast<size_t>(r0) * kNanoTopK, v.count + r0, sparse, ev);
  }
  const sycl::event e = submit_attn(q, d.in, d.cache, d.T, v.list, v.count, 1, nullptr, nullptr, d.out, d.ldo, ev);
  rec(ev, e);
  return e;
}

}  // namespace b70

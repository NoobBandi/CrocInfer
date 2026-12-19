// SPDX-License-Identifier: Apache-2.0
// QSA indexer, see include/crocinfer/qsa.h.
//
// Kernels (all with fixed geometry):
//   prep    M x 5 work-groups of 16 lanes: q heads normed + roped, raw key appended to the cache.
//   score   64 work-groups x 256 lanes, grid-stride over blocks, one block per lane: the lane reads
//           the pooled key (or builds it, for blocks completed in this step, and stores it), then
//           scores it against the q of every query that needs a top-k (q in SLM, uniform reads).
//   hist x3 M x 32 work-groups: SLM histogram of the next radix digit of the score bits among the
//           candidates (matching the prefix found so far), merged with global atomics; the last
//           arriving work-group of a query scans the 2048 bins, picks the digit holding the k-th
//           largest score and writes the new prefix / remaining count; it also re-zeroes the bins.
//   select  one 1024-lane work-group per query: ordered compaction (two group scans) of the blocks
//           above the threshold plus the lowest-id ties.
#include "crocinfer/qsa.h"

#include <algorithm>

#include "crocinfer/attention.h"
#include "dev_util.h"

namespace crocinfer {
namespace {

constexpr int kScoreWgs = 64;
constexpr int kHistChunks = 32;
constexpr int kBins = 2048;
constexpr int kCtrStride = 64;
constexpr int kSelWg = 1024;
constexpr int kChunks = kQsaDim / 8;  // 16 loads of 16 bytes per 128-dim row

// pooled key of block b = rope(k_layernorm(bf16(mean(raw keys of the block)))) at position 4b
inline void pool_block(int b, const uint16_t* keys, const uint16_t* knw, const uint16_t* rope, float eps,
                       sycl::uint4 (&kk)[kChunks]) {
  const uint16_t* r0 = keys + static_cast<size_t>(b) * kQsaRatio * kQsaDim;
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    float a[8], s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = 0.f;
#pragma unroll
    for (int t = 0; t < kQsaRatio; ++t) {
      dev::unpack8(dev::ld16(r0 + t * kQsaDim + c * 8), a);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += a[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[j] = dev::rbf(s[j] * (1.0f / kQsaRatio));
      ss += s[j] * s[j];
    }
    kk[c] = dev::pack8(s);
  }
  const float rr = sycl::rsqrt(ss * (1.0f / kQsaDim) + eps);
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    float a[8], w[8];
    dev::unpack8(kk[c], a);
    dev::unpack8(dev::ld16(knw + c * 8), w);
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = (a[j] * rr) * (1.0f + w[j]);
    kk[c] = dev::pack8(a);
  }
  const uint16_t* cs = rope + static_cast<size_t>(b) * kQsaRatio * kRopeDim;
#pragma unroll
  for (int c = 0; c < kRopeDim / 16; ++c) {  // pairs (chunk c, chunk c + 4): dims i and i + 32
    float lo[8], hi[8], co[8], si[8], nl[8], nh[8];
    dev::unpack8(kk[c], lo);
    dev::unpack8(kk[c + kRopeDim / 16], hi);
    dev::unpack8(dev::ld16(cs + c * 8), co);
    dev::unpack8(dev::ld16(cs + kRopeDim / 2 + c * 8), si);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      nl[j] = dev::rbf(lo[j] * co[j]) + dev::rbf(-hi[j] * si[j]);
      nh[j] = dev::rbf(hi[j] * co[j]) + dev::rbf(lo[j] * si[j]);
    }
    kk[c] = dev::pack8(nl);
    kk[c + kRopeDim / 16] = dev::pack8(nh);
  }
}

// State per query: [0] prefix of the threshold bits, [1] bits resolved, [2] how many still to take
// from the candidates matching the prefix, [3] done (no further pass needed).

struct ScoreKernel {
  int M;
  const int32_t* pos;
  const uint16_t* q;  // [M][4][128]
  const uint16_t* keys;
  uint16_t* pooled;
  const uint16_t* knw;
  const uint16_t* rope;
  float* scores;
  int ld;  // capacity / 4
  float eps;
  int force;
  sycl::local_accessor<float, 1> qs;  // [M][4][128]

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    for (int t = lid; t < M * kQsaHeads * kChunks; t += 256) {
      float f[8];
      dev::unpack8(dev::ld16(q + t * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) qs[t * 8 + j] = f[j];
    }
    sycl::group_barrier(it.get_group());
    int pmin = pos[0], pmax = pos[0];
    bool need = false;
    for (int m = 0; m < M; ++m) {
      pmin = sycl::min(pmin, pos[m]);
      pmax = sycl::max(pmax, pos[m]);
      need |= force || (pos[m] + 1) / kQsaRatio > kQsaTopBlocks;
    }
    const int b_lo = pmin / kQsaRatio, b_hi = (pmax + 1) / kQsaRatio;  // blocks completed in this step
    const int start = need ? 0 : b_lo;
    const int stride = static_cast<int>(it.get_global_range(0));
    for (int b = start + static_cast<int>(it.get_global_id(0)); b < b_hi; b += stride) {
      sycl::uint4 kk[kChunks];
      if (b >= b_lo) {
        pool_block(b, keys, knw, rope, eps, kk);
        uint16_t* dst = pooled + static_cast<size_t>(b) * kQsaDim;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) dev::st16(dst + c * 8, kk[c]);
      } else {
        const uint16_t* src = pooled + static_cast<size_t>(b) * kQsaDim;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) kk[c] = dev::ld16(src + c * 8);
      }
      if (!need) continue;
      for (int m = 0; m < M; ++m) {
        const int nbm = (pos[m] + 1) / kQsaRatio;
        if ((!force && nbm <= kQsaTopBlocks) || b >= nbm) continue;
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < kQsaHeads; ++h) {
          const float* qh = &qs[(m * kQsaHeads + h) * kQsaDim];
          float d = 0.f;
#pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            float a[8];
            dev::unpack8(kk[c], a);
            const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(qh + c * 8);
            const sycl::float4 y = *reinterpret_cast<const sycl::float4*>(qh + c * 8 + 4);
            d += a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3] + a[4] * y[0] + a[5] * y[1] + a[6] * y[2] +
                 a[7] * y[3];
          }
          tot += d > 0.f ? d : 0.f;
        }
        scores[static_cast<size_t>(m) * ld + b] = tot / 11.3137084989847604f;  // sqrt(128)
      }
    }
  }
};

struct HistKernel {
  const int32_t* pos;
  const float* scores;
  int ld;
  uint32_t* hist;   // [M][kBins]
  int32_t* state;   // [M][4]
  uint32_t* cnt;    // [M] * kCtrStride
  int pass, shift, width;
  sycl::local_accessor<uint32_t, 1> h;  // [kBins]

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / kHistChunks, c = wg % kHistChunks;
    const int nb = (pos[m] + 1) / kQsaRatio;
    if (nb <= kQsaTopBlocks) return;  // everything selected
    uint32_t prefix = 0;
    int pbits = 0, krem = kQsaTopBlocks;
    if (pass > 0) {
      if (state[m * 4 + 3]) return;
      prefix = static_cast<uint32_t>(state[m * 4 + 0]);
      pbits = state[m * 4 + 1];
      krem = state[m * 4 + 2];
    }
    for (int i = lid; i < kBins; i += 256) h[i] = 0u;
    sycl::group_barrier(it.get_group());
    const int csz = (nb + kHistChunks - 1) / kHistChunks;
    const int b0 = c * csz, b1 = sycl::min(nb, b0 + csz);
    const uint32_t mask = (1u << width) - 1u;
    const float* sc = scores + static_cast<size_t>(m) * ld;
    for (int b = b0 + lid; b < b1; b += 256) {
      const uint32_t key = sycl::bit_cast<uint32_t>(sc[b]);
      if (pbits == 0 || (key >> (32 - pbits)) == prefix)
        dev::slm_atomic<uint32_t>(h[(key >> shift) & mask]).fetch_add(1u);
    }
    sycl::group_barrier(it.get_group());
    uint32_t* gh = hist + static_cast<size_t>(m) * kBins;
    for (int i = lid; i < kBins; i += 256) {
      const uint32_t v = h[i];
      if (v) dev::dev_atomic<uint32_t>(gh[i]).fetch_add(v);
    }
    // the last work-group of this query picks the digit
    dev::release_lanes();
    sycl::group_barrier(it.get_group());
    uint32_t last = 0;
    if (lid == 0) {
      dev::dev_atomic<uint32_t> ctr(cnt[static_cast<size_t>(m) * kCtrStride]);
      const uint32_t old = ctr.fetch_add(1u);
      last = old == static_cast<uint32_t>(kHistChunks - 1) ? 1u : 0u;
      if (last) ctr.store(0u);
    }
    last = sycl::group_broadcast(it.get_group(), last, 0);
    if (!last) return;
    if (it.get_sub_group().get_group_linear_id() == 0) dev::acquire_l1();
    sycl::group_barrier(it.get_group());
    // lane i covers the 8 bins [kBins - 8 (i + 1), kBins - 8 i), scanned from the top
    uint32_t v[8];
    uint32_t sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = dev::dev_atomic<uint32_t>(gh[kBins - 1 - (lid * 8 + j)]).load();
      sum += v[j];
    }
    const uint32_t above = sycl::exclusive_scan_over_group(it.get_group(), sum, sycl::plus<uint32_t>());
    const uint32_t k = static_cast<uint32_t>(krem);
    if (above < k && k <= above + sum) {
      uint32_t cum = above;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (cum < k && k <= cum + v[j]) {
          const uint32_t d = static_cast<uint32_t>(kBins - 1 - (lid * 8 + j));
          const int nrem = static_cast<int>(k - cum);
          const int nbits = pbits + width;
          state[m * 4 + 0] = static_cast<int32_t>((prefix << width) | d);
          state[m * 4 + 1] = nbits;
          state[m * 4 + 2] = nrem;
          state[m * 4 + 3] = (static_cast<uint32_t>(nrem) == v[j] || nbits >= 32) ? 1 : 0;
        }
        cum += v[j];
      }
    }
    sycl::group_barrier(it.get_group());
#pragma unroll
    for (int j = 0; j < 8; ++j) gh[kBins - 1 - (lid * 8 + j)] = 0u;
  }
};

struct SelectKernel {
  const int32_t* pos;
  const float* scores;
  int ld;
  const int32_t* state;
  int32_t* out;
  int out_ld;
  int32_t* count;

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int m = static_cast<int>(it.get_group(0));
    const int nb = (pos[m] + 1) / kQsaRatio;
    int32_t* o = out + static_cast<size_t>(m) * out_ld;
    if (nb <= kQsaTopBlocks) {
      for (int i = lid; i < nb; i += kSelWg) o[i] = i;
      if (lid == 0) count[m] = nb;
      return;
    }
    const uint32_t prefix = static_cast<uint32_t>(state[m * 4 + 0]);
    const int pbits = state[m * 4 + 1];
    const int r = state[m * 4 + 2];
    const int sh = 32 - pbits;
    const float* sc = scores + static_cast<size_t>(m) * ld;
    const int R = (nb + kSelWg - 1) / kSelWg;
    const int lo = lid * R, hi = sycl::min(nb, lo + R);
    auto top = [&](int b) {
      const uint32_t key = sycl::bit_cast<uint32_t>(sc[b]);
      return sh >= 32 ? 0u : key >> sh;
    };
    int gt = 0, eq = 0;
    for (int b = lo; b < hi; ++b) {
      const uint32_t t = top(b);
      gt += t > prefix;
      eq += t == prefix;
    }
    const int tie_off = sycl::exclusive_scan_over_group(it.get_group(), eq, sycl::plus<int>());
    const int take = sycl::clamp(r - tie_off, 0, eq);
    const int mine = gt + take;
    int off = sycl::exclusive_scan_over_group(it.get_group(), mine, sycl::plus<int>());
    int taken = 0;
    for (int b = lo; b < hi; ++b) {
      const uint32_t t = top(b);
      if (t > prefix || (t == prefix && taken < take)) {
        taken += t == prefix;
        o[off++] = b;
      }
    }
    if (lid == kSelWg - 1) count[m] = off;
  }
};

// prep for M rows: rows 0..3 of each token are the q heads (norm + rope -> qo), row 4 the raw key
// (-> the key cache at its position)
sycl::event submit_prep(sycl::queue& q, int M, const int32_t* pos, const uint16_t* qk, int ldqk, const uint16_t* qnw,
                        const uint16_t* rope, uint16_t* qo, uint16_t* keys, float eps) {
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> buf(sycl::range<1>(kQsaDim), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * (kQsaHeads + 1) * 16, 16),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int wg = static_cast<int>(it.get_group(0));
                      const int m = wg / (kQsaHeads + 1), r = wg % (kQsaHeads + 1);
                      const int lid = static_cast<int>(it.get_local_id(0));
                      const int ps = pos[m];
                      const uint16_t* src = qk + static_cast<size_t>(m) * ldqk + r * kQsaDim + lid * 8;
                      if (r == kQsaHeads) {
                        dev::st16(keys + static_cast<size_t>(ps) * kQsaDim + lid * 8, dev::ld16(src));
                        return;
                      }
                      float x[8], w[8], y[8];
                      dev::unpack8(dev::ld16(src), x);
                      dev::unpack8(dev::ld16(qnw + lid * 8), w);
                      float ss = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
                      ss = dev::seg_sum(it, &buf[0], ss, 16);
                      const float rr = sycl::rsqrt(ss * (1.0f / kQsaDim) + eps);
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        y[j] = dev::rbf((x[j] * rr) * (1.0f + w[j]));
                        buf[lid * 8 + j] = y[j];
                      }
                      sycl::group_barrier(it.get_group());
                      if (lid < kRopeDim / 8) {
                        const uint16_t* cs = rope + static_cast<size_t>(ps) * kRopeDim;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                          const int i = lid * 8 + j, f = i % (kRopeDim / 2);
                          const float c = dev::bf16_to_float(cs[f]), s = dev::bf16_to_float(cs[kRopeDim / 2 + f]);
                          const float partner = i < kRopeDim / 2 ? -buf[i + kRopeDim / 2] : buf[i - kRopeDim / 2];
                          y[j] = dev::rbf(dev::rbf(y[j] * c) + dev::rbf(partner * s));
                        }
                      }
                      dev::st16(qo + (static_cast<size_t>(m) * kQsaHeads + r) * kQsaDim + lid * 8, dev::pack8(y));
                    });
  });
}

// ---- prefill (qsa_prefill): rows of one chunk at consecutive positions -----------------------------

constexpr int kPfRows = 16;      // score tile: rows x 64 blocks per work-group
constexpr int kPfBlocks = 64;
constexpr int kPfSelWg = 1024;

// Pooled keys of the blocks [b0, b1) (completed in this chunk), one lane per block.
struct PfPoolKernel {
  const uint16_t* keys;
  uint16_t* pooled;
  const uint16_t* knw;
  const uint16_t* rope;
  float eps;
  int b0, b1;

  void operator()(sycl::nd_item<1> it) const {
    const int b = b0 + static_cast<int>(it.get_global_id(0));
    if (b >= b1) return;
    sycl::uint4 kk[kChunks];
    pool_block(b, keys, knw, rope, eps, kk);
    uint16_t* dst = pooled + static_cast<size_t>(b) * kQsaDim;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) dev::st16(dst + c * 8, kk[c]);
  }
};

// Scores of rows m1 + 16 i .. (16 at a time, the rows' q in SLM) against 64 blocks: lane (row r =
// sub-group, block j + 16 u). Row m sees nb = (pos0 + m + 1) / 4 blocks; score[m - r0][b].
struct PfScoreKernel {
  const uint16_t* q;  // [M][4][128]
  const uint16_t* pooled;
  float* scores;      // [rows][ld], row = m - r0
  int ld, pos0, r0, r1, nbt;
  sycl::local_accessor<float, 1> qs;  // [16][4][128]

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int mt = r0 + (wg / nbt) * kPfRows, bt = (wg % nbt) * kPfBlocks;
    for (int t = lid; t < kPfRows * kQsaHeads * kChunks; t += 256) {
      const int m = sycl::min(mt + t / (kQsaHeads * kChunks), r1 - 1);
      float f[8];
      dev::unpack8(dev::ld16(q + static_cast<size_t>(m) * kQsaHeads * kQsaDim + (t % (kQsaHeads * kChunks)) * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) qs[t * 8 + j] = f[j];
    }
    sycl::group_barrier(it.get_group());
    const int r = lid / 16, m = mt + r;
    if (m >= r1) return;
    const int nb = (pos0 + m + 1) / kQsaRatio;
    const float* qr = &qs[r * kQsaHeads * kQsaDim];
#pragma unroll 1
    for (int u = 0; u < kPfBlocks / 16; ++u) {
      const int b = bt + u * 16 + lid % 16;
      if (b >= nb) break;
      sycl::uint4 kk[kChunks];
#pragma unroll
      for (int c = 0; c < kChunks; ++c) kk[c] = dev::ld16(pooled + static_cast<size_t>(b) * kQsaDim + c * 8);
      float tot = 0.f;
#pragma unroll
      for (int h = 0; h < kQsaHeads; ++h) {
        const float* qh = qr + h * kQsaDim;
        float d = 0.f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          float a[8];
          dev::unpack8(kk[c], a);
          const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(qh + c * 8);
          const sycl::float4 y = *reinterpret_cast<const sycl::float4*>(qh + c * 8 + 4);
          d += a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3] + a[4] * y[0] + a[5] * y[1] + a[6] * y[2] +
               a[7] * y[3];
        }
        tot += d > 0.f ? d : 0.f;
      }
      scores[static_cast<size_t>(m - r0) * ld + b] = tot / 11.3137084989847604f;  // sqrt(128)
    }
  }
};

// Top-512 of one row (nb > 512 blocks) in one work-group: three radix passes over the score bits
// (11, 11, 10) with an SLM histogram, then the bitmap of the selected blocks, ties at the threshold
// to the lowest block ids (as qsa_select). Writes words 0 .. pos / 128 of the row.
struct PfSelectKernel {
  const float* scores;
  int ld, pos0, r0;
  uint32_t* bitmap;
  int bm_ld;
  sycl::local_accessor<uint32_t, 1> h;   // [kBins]
  sycl::local_accessor<uint32_t, 1> st;  // [2]: prefix, remaining

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int m = r0 + static_cast<int>(it.get_group(0));
    const int ps = pos0 + m, nb = (ps + 1) / kQsaRatio;
    const float* sc = scores + static_cast<size_t>(it.get_group(0)) * ld;
    auto grp = it.get_group();
    uint32_t prefix = 0, krem = kQsaTopBlocks;
    int pbits = 0;
    const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = shifts[pass], width = widths[pass];
      const uint32_t mask = (1u << width) - 1u;
      for (int i = lid; i < kBins; i += kPfSelWg) h[i] = 0u;
      sycl::group_barrier(grp);
      for (int b = lid; b < nb; b += kPfSelWg) {
        const uint32_t key = sycl::bit_cast<uint32_t>(sc[b]);
        if (pbits == 0 || (key >> (32 - pbits)) == prefix)
          dev::slm_atomic<uint32_t>(h[(key >> shift) & mask]).fetch_add(1u);
      }
      sycl::group_barrier(grp);
      // lane i: bins kBins - 1 - 2 i and kBins - 2 - 2 i, scanned from the top
      const uint32_t v0 = h[kBins - 1 - 2 * lid], v1 = h[kBins - 2 - 2 * lid];
      const uint32_t above = sycl::exclusive_scan_over_group(grp, v0 + v1, sycl::plus<uint32_t>());
      if (above < krem && krem <= above + v0 + v1) {
        const bool first = krem <= above + v0;
        const uint32_t d = static_cast<uint32_t>(kBins - 1 - 2 * lid - (first ? 0 : 1));
        st[0] = (prefix << width) | d;
        st[1] = krem - above - (first ? 0u : v0);
      }
      sycl::group_barrier(grp);
      prefix = st[0];
      krem = st[1];
      pbits += width;
      sycl::group_barrier(grp);
    }
    // the threshold is the full key `prefix`; take every key above it and the first krem equal ones
    const int W = ps / 128 + 1;
    const int R = (W + kPfSelWg - 1) / kPfSelWg;
    const int w0 = lid * R, w1 = sycl::min(W, w0 + R);
    int eq = 0;
    for (int b = w0 * 32; b < sycl::min(w1 * 32, nb); ++b) eq += sycl::bit_cast<uint32_t>(sc[b]) == prefix;
    const int tie_off = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int>());
    const int take = sycl::clamp(static_cast<int>(krem) - tie_off, 0, eq);
    int taken = 0;
    uint32_t* row = bitmap + static_cast<size_t>(m) * bm_ld;
    for (int w = w0; w < w1; ++w) {
      uint32_t bits = 0;
      for (int i = 0; i < 32; ++i) {
        const int b = w * 32 + i;
        if (b >= nb) break;
        const uint32_t key = sycl::bit_cast<uint32_t>(sc[b]);
        const bool tie = key == prefix && taken < take;
        if (key > prefix || tie) bits |= 1u << i;
        taken += tie;
      }
      row[w] = bits;
    }
  }
};

}  // namespace

size_t qsa_hist_words() { return static_cast<size_t>(8) * kBins; }
size_t qsa_counter_words() { return static_cast<size_t>(8) * kCtrStride; }

const char* qsa_check(const QsaDesc& d) {
  if (d.M < 1 || d.M > 8) return "M must be 1..8";
  if (d.capacity < 4 || d.capacity > kQsaMaxCapacity || d.capacity % kQsaRatio) return "capacity";
  if (d.ldqk < (kQsaHeads + 1) * kQsaDim || d.ldqk % 8) return "ldqk";
  if (d.sel_ld < kQsaTopBlocks) return "sel_ld";
  if (!d.pos || !d.qk || !d.q_norm_w || !d.k_norm_w || !d.rope || !d.keys || !d.pooled || !d.s.q || !d.s.scores ||
      !d.s.hist || !d.s.state || !d.s.counters || !d.sel_blocks || !d.sel_count)
    return "null pointer";
  return "";
}

sycl::event qsa_select(sycl::queue& q, const QsaDesc& d, std::vector<sycl::event>* ev) {
  const int M = d.M, ld = d.capacity / kQsaRatio;
  const int32_t* pos = d.pos;
  const uint16_t* rope = d.rope;
  uint16_t* qo = d.s.q;
  uint16_t* keys = d.keys;
  const float eps = d.eps;
  // 1. prep: q heads (norm + rope), raw key -> cache
  sycl::event e1 = submit_prep(q, M, pos, d.qk, d.ldqk, d.q_norm_w, rope, qo, keys, eps);
  // 2. score (+ pool)
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    ScoreKernel k{M, pos, qo, keys, d.pooled, d.k_norm_w, rope, d.s.scores, ld, eps, d.force_scores ? 1 : 0,
                  sycl::local_accessor<float, 1>(sycl::range<1>(static_cast<size_t>(M) * kQsaHeads * kQsaDim), cg)};
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(kScoreWgs) * 256, 256), k);
  });
  if (ev) {
    ev->push_back(e1);
    ev->push_back(e2);
  }
  // 3. radix passes over bits [31:21], [20:10], [9:0]
  const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
  sycl::event e = e2;
  for (int p = 0; p < 3; ++p) {
    e = q.submit([&](sycl::handler& cg) {
      HistKernel k{pos, d.s.scores, ld, d.s.hist, d.s.state, d.s.counters, p, shifts[p], widths[p],
                   sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kBins), cg)};
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHistChunks * 256, 256), k);
    });
    if (ev) ev->push_back(e);
  }
  // 4. ordered select
  e = q.submit([&](sycl::handler& cg) {
    SelectKernel k{pos, d.s.scores, ld, d.s.state, d.sel_blocks, d.sel_ld, d.sel_count};
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kSelWg, kSelWg), k);
  });
  if (ev) ev->push_back(e);
  return e;
}

size_t qsa_bitmap_words(int M, int capacity) { return static_cast<size_t>(M) * qsa_bitmap_ld(capacity); }
size_t qsa_prefill_score_floats(int capacity) { return static_cast<size_t>(kQsaPrefillRows) * (capacity / kQsaRatio); }

const char* qsa_prefill_check(const QsaPrefillDesc& d) {
  if (d.M < 1) return "M must be >= 1";
  if (d.pos0 < 0 || d.pos0 + d.M > d.capacity) return "positions past the capacity";
  if (d.capacity < 4 || d.capacity > kQsaMaxCapacity || d.capacity % kQsaRatio) return "capacity";
  if (d.ldqk < (kQsaHeads + 1) * kQsaDim || d.ldqk % 8) return "ldqk";
  if (!d.pos || !d.qk || !d.q_norm_w || !d.k_norm_w || !d.rope || !d.keys || !d.pooled || !d.q) return "null pointer";
  if (d.select && (!d.scores || !d.bitmap)) return "null pointer";
  return "";
}

sycl::event qsa_prefill(sycl::queue& q, const QsaPrefillDesc& d) {
  const int M = d.M, pos0 = d.pos0;
  sycl::event e = submit_prep(q, M, d.pos, d.qk, d.ldqk, d.q_norm_w, d.rope, d.q, d.keys, d.eps);
  const int b0 = pos0 / kQsaRatio, b1 = (pos0 + M) / kQsaRatio;  // blocks completed in this chunk
  if (b1 > b0) {
    const PfPoolKernel k{d.keys, d.pooled, d.k_norm_w, d.rope, d.eps, b0, b1};
    const size_t n = (static_cast<size_t>(b1 - b0) + 63) / 64 * 64;
    e = q.parallel_for(sycl::nd_range<1>(n, 64), k);
  }
  // rows with more than 512 visible blocks need a selection; the others attend to everything
  const int m1 = std::max(0, (kQsaTopBlocks + 1) * kQsaRatio - 1 - pos0);
  if (!d.select || m1 >= M) return e;
  const int ld = d.capacity / kQsaRatio;
  for (int r0 = m1; r0 < M; r0 += kQsaPrefillRows) {
    const int r1 = std::min(M, r0 + kQsaPrefillRows);
    const int nbt = ((pos0 + r1) / kQsaRatio + kPfBlocks - 1) / kPfBlocks;
    const int tiles = (r1 - r0 + kPfRows - 1) / kPfRows;
    q.submit([&](sycl::handler& cg) {
      PfScoreKernel k{d.q, d.pooled, d.scores, ld, pos0, r0, r1, nbt,
                      sycl::local_accessor<float, 1>(sycl::range<1>(kPfRows * kQsaHeads * kQsaDim), cg)};
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(tiles) * nbt * 256, 256), k);
    });
    e = q.submit([&](sycl::handler& cg) {
      PfSelectKernel k{d.scores, ld, pos0, r0, d.bitmap, qsa_bitmap_ld(d.capacity),
                       sycl::local_accessor<uint32_t, 1>(sycl::range<1>(kBins), cg),
                       sycl::local_accessor<uint32_t, 1>(sycl::range<1>(2), cg)};
      cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(r1 - r0) * kPfSelWg, kPfSelWg), k);
    });
  }
  return e;
}

}  // namespace crocinfer

// SPDX-License-Identifier: Apache-2.0
// Candidate extraction and sampling after the vocab-split lm_head, see include/crocinfer/lm_sample.h.
//
// Keys: the logits are bf16 values, so the order-preserving 32-bit float key of a logit has a zero
// low half. A sort key is (high half of the float key) << 16 | (0xFFFF - position), so one u32
// compare orders by value, then by lower position (= lower vocab id).
#include "crocinfer/lm_sample.h"

#include <limits>

#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;
namespace syclex = sycl::ext::oneapi::experimental;

constexpr int kWg = 256;
constexpr int kBlk = 8192;   // logits per block work-group (32 per lane)
constexpr int kSlots = 1024; // candidate slots the rank merge selects from (4 per lane)

inline uint32_t sort_key(float v, uint32_t pos) { return (f2key(v) & 0xFFFF0000u) | (0xFFFFu - pos); }
inline float key_value(uint32_t k) {
  const uint32_t hi = k & 0xFFFF0000u;
  return sycl::bit_cast<float>((hi & 0x80000000u) ? (hi & 0x7FFFFFFFu) : (~hi & 0xFFFF0000u));
}
inline uint32_t key_pos(uint32_t k) { return 0xFFFFu - (k & 0xFFFFu); }

// Work-group max of a u32 / sum of a float (sub-group reduction, then SLM across sub-groups).
inline uint32_t wg_max(sycl::nd_item<1> it, uint32_t v, CROCINFER_LOCAL uint32_t* s) {
  const int l = static_cast<int>(it.get_local_id(0));
  v = sycl::reduce_over_group(it.get_sub_group(), v, sycl::maximum<uint32_t>());
  if (l % 16 == 0) s[l / 16] = v;
  slm_barrier(it);
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < kWg / 16; ++i) r = sycl::max(r, s[i]);
  slm_barrier(it);
  return r;
}
inline float wg_sum(sycl::nd_item<1> it, float v, CROCINFER_LOCAL float* s) {
  const int l = static_cast<int>(it.get_local_id(0));
  v = sycl::reduce_over_group(it.get_sub_group(), v, sycl::plus<float>());
  if (l % 16 == 0) s[l / 16] = v;
  slm_barrier(it);
  float r = 0.0f;
#pragma unroll
  for (int i = 0; i < kWg / 16; ++i) r += s[i];
  slm_barrier(it);
  return r;
}

// The C largest of the work-group's keys (KPL per lane, unique, 0 = empty), sorted descending into
// out[0..C). Finds the C-th largest key bit by bit (32 counting rounds, one barrier each), gathers
// the keys >= it, and orders those C by counting. red needs 2 * 16 + 1 words.
template <int KPL>
void select_top(sycl::nd_item<1> it, const uint32_t (&k)[KPL], int C, CROCINFER_LOCAL uint32_t* red,
                CROCINFER_LOCAL uint32_t* list, CROCINFER_LOCAL uint32_t* out) {
  const int l = static_cast<int>(it.get_local_id(0));
  uint32_t t = 0;
  for (int bit = 31; bit >= 0; --bit) {
    const uint32_t cand = t | (1u << bit);
    uint32_t c = 0;
#pragma unroll
    for (int i = 0; i < KPL; ++i) c += k[i] >= cand ? 1u : 0u;
    c = sycl::reduce_over_group(it.get_sub_group(), c, sycl::plus<uint32_t>());
    CROCINFER_LOCAL uint32_t* r = red + (bit & 1) * 16;  // double-buffered: one barrier per round
    if (l % 16 == 0) r[l / 16] = c;
    slm_barrier(it);
    const uint32_t tot = sycl::reduce_over_group(it.get_sub_group(), r[l % 16], sycl::plus<uint32_t>());
    t = tot >= static_cast<uint32_t>(C) ? cand : t;
  }
  CROCINFER_LOCAL uint32_t* cnt = red + 32;
  if (l == 0) *cnt = 0;
  slm_barrier(it);
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                   sycl::access::address_space::local_space>
      ac(*cnt);
#pragma unroll
  for (int i = 0; i < KPL; ++i)
    if (k[i] >= t) {
      const uint32_t pos = ac.fetch_add(1u);
      if (pos < static_cast<uint32_t>(C)) list[pos] = k[i];
    }
  slm_barrier(it);
  const uint32_t n = sycl::min(*cnt, static_cast<uint32_t>(C));
  if (l < C) {
    const uint32_t mine = static_cast<uint32_t>(l) < n ? list[l] : 0u;
    uint32_t rank = 0;
    for (uint32_t j = 0; j < n; ++j) rank += list[j] > mine ? 1u : 0u;
    if (static_cast<uint32_t>(l) < n) out[rank] = mine;
    else out[l] = 0u;
  }
  slm_barrier(it);
}

struct Ws {
  CROCINFER_GLOBAL float* bval;   // [M][NB][C]
  CROCINFER_GLOBAL int32_t* bid;  // [M][NB][C]
  CROCINFER_GLOBAL float* bmax;   // [M][NB]
  CROCINFER_GLOBAL float* bsum;   // [M][NB]
};

Ws carve(void* w, int M, int NB) {
  const size_t n = static_cast<size_t>(M) * NB;
  char* p = static_cast<char*>(w);
  Ws r{};
  r.bval = G(reinterpret_cast<float*>(p));
  r.bid = G(reinterpret_cast<int32_t*>(p + n * kLmCand * 4));
  r.bmax = G(reinterpret_cast<float*>(p + 2 * n * kLmCand * 4));
  r.bsum = G(reinterpret_cast<float*>(p + 2 * n * kLmCand * 4 + n * 4));
  return r;
}

struct BlockParams {
  const CROCINFER_GLOBAL float* logits;
  Ws ws;
  int ld, N, NB, C, id_base;
  float temp;
  int need_sum;  // the full-vocab sum exp is only used when top-k is disabled
  const CROCINFER_GLOBAL LmRowParams* rows;  // per-row temperature (null: temp)
};

inline float row_temp(const CROCINFER_GLOBAL LmRowParams* rows, int m, float temp) {
  if (!rows) return temp;
  const float t = rows[m].temperature;
  return t > 0.0f ? t : 1.0f;
}

// One work-group per (token row, block of kBlk logits): the block's top C (or top 1), its max and
// sum exp((v - max) / T).
struct BlockKernel {
  BlockParams p;
  sycl::local_accessor<uint32_t, 1> slm;  // 2 * kLmCand keys + 64 reduction words

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int g = static_cast<int>(it.get_group(0));
    const int m = g / p.NB, b = g % p.NB;
    CROCINFER_LOCAL uint32_t* keys = (CROCINFER_LOCAL uint32_t*)slm.get_multi_ptr<sycl::access::decorated::no>().get();
    CROCINFER_LOCAL uint32_t* red = keys + 2 * kLmCand;
    constexpr int VPL = kBlk / kWg;
    const int i0 = b * kBlk + l * VPL;
    const CROCINFER_GLOBAL float* src = p.logits + static_cast<size_t>(m) * p.ld;
    sycl::float4 vv[VPL / 4];
#pragma unroll
    for (int c = 0; c < VPL / 4; ++c) vv[c] = CROCINFER_CG4(src + sycl::min(i0 + c * 4, p.N - 4));
    float v[VPL];
    uint32_t k[VPL], best = 0;
#pragma unroll
    for (int e = 0; e < VPL; ++e) {
      v[e] = vv[e / 4][e % 4];
      k[e] = i0 + e < p.N ? sort_key(v[e], static_cast<uint32_t>(l * VPL + e)) : 0u;
      best = sycl::max(best, k[e]);
    }
    const uint32_t top = wg_max(it, best, red);
    const size_t row = static_cast<size_t>(m) * p.NB + b;
    if (p.C == 1) {
      if (l == 0) {
        p.ws.bval[row] = key_value(top);
        p.ws.bid[row] = p.id_base + b * kBlk + static_cast<int>(key_pos(top));
      }
      return;
    }
    const float mx = key_value(top);
    float sum = 0.0f;
    if (p.need_sum) {  // uniform branch
      const float T = row_temp(p.rows, m, p.temp);
      float se = 0.0f;
#pragma unroll
      for (int e = 0; e < VPL; ++e) se += k[e] ? sycl::exp((v[e] - mx) / T) : 0.0f;
      sum = wg_sum(it, se, reinterpret_cast<CROCINFER_LOCAL float*>(red));
    }
    select_top<VPL>(it, k, p.C, red, keys + kLmCand, keys);
    if (l < p.C) {
      const uint32_t kk = keys[l];
      p.ws.bval[row * p.C + l] = kk ? key_value(kk) : -std::numeric_limits<float>::infinity();
      p.ws.bid[row * p.C + l] = kk ? p.id_base + b * kBlk + static_cast<int>(key_pos(kk)) : -1;
    }
    if (l == 0) p.ws.bmax[row] = mx, p.ws.bsum[row] = sum;
  }
};

struct RankParams {
  Ws ws;
  CROCINFER_GLOBAL uint32_t* rec;
  int NB, C;
  float temp;
  int need_sum;
  const CROCINFER_GLOBAL LmRowParams* rows;
};

// One work-group per token row: merges the blocks' candidates into the rank's record.
struct RankKernel {
  RankParams p;
  sycl::local_accessor<uint32_t, 1> slm;  // 2 * kLmCand keys + 64 reduction words

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int m = static_cast<int>(it.get_group(0));
    CROCINFER_LOCAL uint32_t* keys = (CROCINFER_LOCAL uint32_t*)slm.get_multi_ptr<sycl::access::decorated::no>().get();
    CROCINFER_LOCAL uint32_t* red = keys + 2 * kLmCand;
    CROCINFER_GLOBAL uint32_t* rec = p.rec + static_cast<size_t>(m) * kLmRecordWords;
    const size_t base = static_cast<size_t>(m) * p.NB * p.C;
    const int nslot = p.NB * p.C;
    if (p.C == 1) {
      uint32_t best = 0;
      for (int s = l; s < nslot; s += kWg) best = sycl::max(best, sort_key(p.ws.bval[base + s], static_cast<uint32_t>(s)));
      const uint32_t top = wg_max(it, best, red);
      if (l == 0) {
        rec[0] = sycl::bit_cast<uint32_t>(key_value(top));
        rec[1] = sycl::bit_cast<uint32_t>(1.0f);
        rec[2] = 1u;
        rec[3] = 0u;
        rec[4] = sycl::bit_cast<uint32_t>(key_value(top));
        rec[4 + kLmCand] = static_cast<uint32_t>(p.ws.bid[base + key_pos(top)]);
      }
      return;
    }
    // Rank max and sum exp over all blocks.
    float bm = -std::numeric_limits<float>::infinity();
    for (int s = l; s < p.NB; s += kWg) bm = sycl::fmax(bm, p.ws.bmax[static_cast<size_t>(m) * p.NB + s]);
    const float mx = key_value(wg_max(it, bm == -std::numeric_limits<float>::infinity() ? 0u : sort_key(bm, 0), red));
    float sum = 0.0f;
    if (p.need_sum) {
      const float T = row_temp(p.rows, m, p.temp);
      float se = 0.0f;
      for (int s = l; s < p.NB; s += kWg) {
        const size_t r = static_cast<size_t>(m) * p.NB + s;
        se += p.ws.bsum[r] * sycl::exp((p.ws.bmax[r] - mx) / T);
      }
      sum = wg_sum(it, se, reinterpret_cast<CROCINFER_LOCAL float*>(red));
    }
    constexpr int KPL = kSlots / kWg;
    uint32_t k[KPL];
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int s = l * KPL + i;
      const float v = p.ws.bval[base + sycl::min(s, nslot - 1)];
      k[i] = (s < nslot && v != -std::numeric_limits<float>::infinity()) ? sort_key(v, static_cast<uint32_t>(s)) : 0u;
    }
    select_top<KPL>(it, k, kLmCand, red, keys + kLmCand, keys);
    if (l < kLmCand) {
      const uint32_t kk = keys[l];
      rec[4 + l] = sycl::bit_cast<uint32_t>(kk ? key_value(kk) : -std::numeric_limits<float>::infinity());
      rec[4 + kLmCand + l] = kk ? static_cast<uint32_t>(p.ws.bid[base + key_pos(kk)]) : 0xFFFFFFFFu;
    }
    if (l == 0) {
      rec[0] = sycl::bit_cast<uint32_t>(mx);
      rec[1] = sycl::bit_cast<uint32_t>(sum);
      rec[2] = static_cast<uint32_t>(sycl::min(nslot, kLmCand));
      rec[3] = 0u;
    }
  }
};

inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

struct SampleParams {
  const CROCINFER_GLOBAL uint32_t* ra;
  const CROCINFER_GLOBAL uint32_t* rb;
  CROCINFER_GLOBAL int32_t* token;
  CROCINFER_GLOBAL uint32_t* flags;
  float temp, top_p, min_p;
  int top_k;
  uint64_t seed, step;
  const CROCINFER_GLOBAL uint32_t* step_dev;
  const CROCINFER_GLOBAL uint32_t* seed_dev;
  const CROCINFER_GLOBAL int32_t* draft;
  int n_draft;
  const CROCINFER_GLOBAL LmRowParams* rows;
};

// One work-group of 2 * kLmCand lanes per token row: merge the two sorted candidate lists (rank of
// each entry by binary search in the other list), then lane 0 walks the merged list.
struct SampleKernel {
  SampleParams p;
  sycl::local_accessor<float, 1> sv;    // [2C] merged values
  sycl::local_accessor<int32_t, 1> si;  // [2C] merged ids

  auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<16>}; }

  // Entries of the other list ordered before (v, id): larger value, or equal value and lower id.
  static int count_before(const CROCINFER_GLOBAL uint32_t* rec, int n, float v, uint32_t id) {
    int lo = 0, hi = n;  // first index not before
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      const float w = sycl::bit_cast<float>(rec[4 + mid]);
      const uint32_t wid = rec[4 + kLmCand + mid];
      const bool before = w > v || (w == v && wid < id);
      lo = before ? mid + 1 : lo;
      hi = before ? hi : mid;
    }
    return lo;
  }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int m = static_cast<int>(it.get_group(0));
    const CROCINFER_GLOBAL uint32_t* ra = p.ra + static_cast<size_t>(m) * kLmRecordWords;
    const CROCINFER_GLOBAL uint32_t* rb = p.rb + static_cast<size_t>(m) * kLmRecordWords;
    const int na = static_cast<int>(ra[2]), nb = static_cast<int>(rb[2]);
    const bool in_a = l < kLmCand;
    const int j = in_a ? l : l - kLmCand;
    const CROCINFER_GLOBAL uint32_t* own = in_a ? ra : rb;
    const CROCINFER_GLOBAL uint32_t* other = in_a ? rb : ra;
    const int nown = in_a ? na : nb, nother = in_a ? nb : na;
    if (j < nown) {
      const float v = sycl::bit_cast<float>(own[4 + j]);
      const uint32_t id = own[4 + kLmCand + j];
      const int r = j + count_before(other, nother, v, id);
      sv[r] = v;
      si[r] = static_cast<int32_t>(id);
    }
    slm_barrier(it);
    if (l != 0) return;
    const int n = na + nb;
    float temp = p.temp, top_p = p.top_p, min_p = p.min_p;
    int top_k = p.top_k;
    uint64_t seed, step;
    int rng_row = m;
    if (p.rows) {
      const LmRowParams rp = p.rows[m];
      temp = rp.temperature, top_p = rp.top_p, min_p = rp.min_p, top_k = rp.top_k;
      seed = static_cast<uint64_t>(rp.seed_hi) << 32 | rp.seed_lo;
      step = rp.step;
      rng_row = 0;
    } else {
      step = p.step + (p.step_dev ? static_cast<uint64_t>(*p.step_dev) : 0u);
      seed = p.seed ^ (p.seed_dev ? (static_cast<uint64_t>(p.seed_dev[1]) << 32 | p.seed_dev[0]) : uint64_t{0});
    }
    if (temp <= 0.0f) {
      p.token[m] = si[0];
      p.flags[m] = 0u;
      return;
    }
    uint32_t fl = 0;
    const float T = temp;
    const float s0 = sv[0] / T;
    const float la = sycl::bit_cast<float>(ra[4 + na - 1]), lb = sycl::bit_cast<float>(rb[4 + nb - 1]);
    // min_p: keep p_i >= min_p * p_max, i.e. s_i >= s_0 + log(min_p)
    int K = n;
    const bool minp = min_p > 0.0f;
    if (minp) {
      const float thr = s0 + sycl::log(min_p);
      K = 1;
      while (K < n && sv[K] / T >= thr) ++K;
      if (la / T >= thr || lb / T >= thr) fl |= 1u;  // the kept set may extend past the candidates
    }
    // top-k: keep every score >= the k-th largest
    float denom;
    if (top_k > 0 || minp) {
      if (top_k > 0) {
        const float kth = sv[sycl::min(top_k, n) - 1];
        int Kk = 0;
        while (Kk < n && sv[Kk] >= kth) ++Kk;
        if (Kk <= K) {  // top-k binds: its kept set may extend past the candidates
          K = Kk;
          if (la >= kth || lb >= kth || top_k > n) fl |= 1u;
        }
      }
      denom = 0.0f;
      for (int i = 0; i < K; ++i) denom += sycl::exp(sv[i] / T - s0);
    } else {
      // full-vocab softmax denominator from the ranks' (max, sum) pairs
      const float ma = sycl::bit_cast<float>(ra[0]), mb = sycl::bit_cast<float>(rb[0]);
      const float sa = sycl::bit_cast<float>(ra[1]), sb = sycl::bit_cast<float>(rb[1]);
      denom = sa * sycl::exp((ma - sv[0]) / T) + sb * sycl::exp((mb - sv[0]) / T);
    }
    // top-p over the post-top-k distribution, descending
    int K2 = K;
    float kept = 0.0f;
    if (top_p < 1.0f) {
      float before = 0.0f;
      K2 = 0;
      while (K2 < K && (K2 == 0 || before < top_p)) {
        before += sycl::exp(sv[K2] / T - s0) / denom;
        ++K2;
      }
      kept = before;
      if (K2 == K && top_k <= 0 && !minp && before < top_p) fl |= 1u;
    } else {
      for (int i = 0; i < K; ++i) kept += sycl::exp(sv[i] / T - s0) / denom;
      if (top_k <= 0 && !minp) fl |= 1u;  // sampling from the whole vocab: the tail is not in the candidates
    }
    const uint64_t z = mix64(seed + 0x9E3779B97F4A7C15ull * (step * 64u + static_cast<uint64_t>(rng_row) + 1u));
    const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    p.flags[m] = fl;
    // Speculative row: the draft d (a point mass) is accepted with probability p(d); otherwise the
    // token is drawn from p without d. The row's token is then distributed exactly as p, and equals d
    // only on acceptance.
    int skip = -1;
    float target = u * kept;
    if (m < p.n_draft) {
      const int32_t d = p.draft[m];
      float pd = 0.0f;
      for (int i = 0; i < K2; ++i)
        if (si[i] == d) {
          skip = i;
          pd = sycl::exp(sv[i] / T - s0) / denom;
        }
      if (u * kept < pd) {
        p.token[m] = d;
        return;
      }
      const uint64_t z2 = mix64(z ^ 0xD1B54A32D192ED03ull);
      target = static_cast<float>(z2 >> 40) * (1.0f / 16777216.0f) * (kept - pd);
    }
    float cum = 0.0f;
    int pick = -1;
    for (int i = 0; i < K2; ++i) {
      if (i == skip) continue;
      cum += sycl::exp(sv[i] / T - s0) / denom;
      pick = i;
      if (cum > target) break;
    }
    p.token[m] = si[pick < 0 ? 0 : pick];
  }
};

int nblocks(int N) { return (N + kBlk - 1) / kBlk; }

}  // namespace

int lm_candidates_max_n() { return kSlots / kLmCand * kBlk; }

bool lm_candidates_supported(const LmCandArgs& a) {
  return a.M >= 1 && a.M <= 8 && a.N % 4 == 0 && a.N >= kLmCand && a.N <= lm_candidates_max_n() && a.ld % 4 == 0 &&
         a.ld >= a.N && reinterpret_cast<uintptr_t>(a.logits) % 16 == 0;
}

size_t lm_candidates_workspace_bytes(int M, int N) {
  const size_t n = static_cast<size_t>(M) * nblocks(N);
  return n * kLmCand * 8 + n * 8;
}

sycl::event lm_candidates(sycl::queue& q, const LmCandArgs& a, const LmSampleParams& sp, sycl::event* ev_parts) {
  const int NB = nblocks(a.N);
  const int C = sp.greedy() ? 1 : kLmCand;
  const float temp = sp.greedy() ? 1.0f : sp.temperature;
  BlockParams bp{};
  bp.logits = G(a.logits), bp.ws = carve(a.workspace, a.M, NB);
  bp.need_sum = sp.top_k <= 0 ? 1 : 0;
  bp.ld = a.ld, bp.N = a.N, bp.NB = NB, bp.C = C, bp.id_base = a.id_base, bp.temp = temp;
  bp.rows = G(sp.rows);
  sycl::event e1 = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(2 * kLmCand + 64), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.M) * NB * kWg, kWg), BlockKernel{bp, slm});
  });
  RankParams rp{};
  rp.need_sum = bp.need_sum;
  rp.ws = bp.ws, rp.rec = G(a.record), rp.NB = NB, rp.C = C, rp.temp = temp;
  rp.rows = bp.rows;
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(2 * kLmCand + 64), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.M) * kWg, kWg), RankKernel{rp, slm});
  });
  if (ev_parts) ev_parts[0] = e1, ev_parts[1] = e2;
  return e2;
}

sycl::event lm_sample(sycl::queue& q, int M, const uint32_t* rec_a, const uint32_t* rec_b, const LmSampleParams& sp,
                      int32_t* token, uint32_t* flags) {
  SampleParams p{};
  p.ra = G(rec_a), p.rb = G(rec_b), p.token = G(token), p.flags = G(flags);
  p.temp = sp.temperature, p.top_p = sp.top_p, p.min_p = sp.min_p, p.top_k = sp.top_k, p.seed = sp.seed, p.step = sp.step;
  p.step_dev = G(sp.step_dev);
  p.seed_dev = G(sp.seed_dev);
  p.draft = G(sp.draft);
  p.n_draft = sp.draft ? sp.n_draft : 0;
  p.rows = G(sp.rows);
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> sv(sycl::range<1>(2 * kLmCand), cg);
    sycl::local_accessor<int32_t, 1> si(sycl::range<1>(2 * kLmCand), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 2 * kLmCand, 2 * kLmCand), SampleKernel{p, sv, si});
  });
}

}  // namespace crocinfer

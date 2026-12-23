// SPDX-License-Identifier: Apache-2.0
// Gated GQA attention for one rank, see include/crocinfer/attention.h.
//
// attn_prep: one 32-lane work-group per (token, row) where row is one of the 8 query heads, the key
// or the value; 8 elements per lane, sum of squares through SLM, RoPE partner (i <-> i +- 32) through
// SLM.
// attention: split-K flash decoding. Work-group (m, part) walks a contiguous range of the query's key
// list (dense: tokens 0..pos; QSA: the selected blocks then the tail) in tiles of 64 keys:
//   1. scores: lane (key t = lid / 4, quarter) loads 128 bytes of K and forms 8 head partials against
//      q in SLM; the quarters are summed in SLM.
//   2. online softmax per head over 32 lanes (two keys per lane), max and sum through SLM.
//   3. P V: lane (head, 8 dims) streams the tile's V rows (L1-shared by the 8 heads).
// The partial (max, sum, acc[256]) of every (m, part, head) goes to scratch; attn_combine merges the
// parts, rounds to bf16 and applies the sigmoid output gate.
#include "crocinfer/attention.h"

#include "dev_util.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace crocinfer {
namespace {

constexpr int kWg = 256;
constexpr int kTile = 64;
constexpr int kRows = kQPerKv + 2;  // q heads, k, v

struct AttnParams {
  const int32_t* pos;
  const uint16_t* q;
  const uint16_t* kc;
  const uint16_t* vc;
  const int32_t* sel_blocks;
  const int32_t* sel_count;
  int sel_ld;
  int parts;
  float* acc_out;  // [M][parts][8][256]
  float* ml_out;   // [M][parts][8][2]
  uint32_t* cnt;   // [M] * kCtrStride, self-resetting
  const uint16_t* gate;
  int ldg;
  uint16_t* out;
  int ldo;
  int bf16_probs;
};

constexpr int kCtrStride = 64;

struct AttnKernel {
  AttnParams p;
  sycl::local_accessor<float, 1> qs;        // [8][256]
  sycl::local_accessor<float, 1> scp;       // [64][8][4]
  sycl::local_accessor<float, 1> pr;        // [8][64]
  sycl::local_accessor<int32_t, 1> toks;    // [64]
  sycl::local_accessor<sycl::uint4, 1> vt;  // [64][32]: the tile's V rows (bf16)
  sycl::local_accessor<float, 1> mstate;    // [8] running max per head
  sycl::local_accessor<float, 1> lstate;    // [8] running sum per head
  sycl::local_accessor<float, 1> astate;    // [8] rescale of the current tile

  // token of key i in the query's key list
  static inline int key_token(int i, int cnt4, int nb, const int32_t* blocks) {
    if (!blocks) return i;
    return i < cnt4 ? blocks[i >> 2] * 4 + (i & 3) : nb * 4 + (i - cnt4);
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    const int lid = static_cast<int>(it.get_local_id(0));
    const int wg = static_cast<int>(it.get_group(0));
    const int m = wg / p.parts, part = wg % p.parts;
    const int ps = p.pos[m];
    const int nb = (ps + 1) >> 2;
    const int32_t* blocks = p.sel_blocks ? p.sel_blocks + static_cast<size_t>(m) * p.sel_ld : nullptr;
    int cnt4 = 0, n = ps + 1;
    if (blocks) {
      int cnt = p.sel_count[m];
      cnt = cnt < 0 ? 0 : (cnt > nb ? nb : cnt);
      cnt4 = cnt * 4;
      n = cnt4 + (ps + 1 - nb * 4);
    }
    int chunk = (n + p.parts - 1) / p.parts;
    chunk = (chunk + kTile - 1) / kTile * kTile;
    const int k0 = part * chunk;
    const int k1 = sycl::min(n, k0 + chunk);

    // q of the 8 heads into SLM (fp32)
    {
      float f[8];
      dev::unpack8(dev::ld16(p.q + static_cast<size_t>(m) * kQPerKv * kHeadDim + lid * 8), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) qs[lid * 8 + j] = f[j];
    }
    const int h = lid / 32, dg = lid % 32;  // phase 3 lane roles
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if (lid < kQPerKv) {
      mstate[lid] = kNegInf;
      lstate[lid] = 0.f;
    }
    sycl::group_barrier(it.get_group());
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    constexpr float kScale = 0.0625f;  // 256^-0.5

    for (int t0 = k0; t0 < k1; t0 += kTile) {
      const int nt = sycl::min(kTile, k1 - t0);
      if (lid < kTile) toks[lid] = key_token(lid < nt ? t0 + lid : t0, cnt4, nb, blocks);
      sycl::group_barrier(it.get_group());
      // 1. scores; the same lanes fetch the tile's V rows into SLM (all DRAM loads of the tile at once)
      {
        const int t = lid / 4, qd = lid % 4;
        const size_t row = static_cast<size_t>(toks[t]) * kHeadDim + qd * 8;
        sycl::uint4 kv[8], vv[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) kv[c] = dev::ld16(p.kc + row + c * 32);
#pragma unroll
        for (int c = 0; c < 8; ++c) vv[c] = dev::ld16(p.vc + row + c * 32);
        float s[kQPerKv];
#pragma unroll
        for (int hh = 0; hh < kQPerKv; ++hh) s[hh] = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          float kf[8];
          dev::unpack8(kv[c], kf);
          const int d = c * 32 + qd * 8;
#pragma unroll
          for (int hh = 0; hh < kQPerKv; ++hh) {
            const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(&qs[hh * kHeadDim + d]);
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(&qs[hh * kHeadDim + d + 4]);
            s[hh] += kf[0] * a[0] + kf[1] * a[1] + kf[2] * a[2] + kf[3] * a[3] + kf[4] * b[0] + kf[5] * b[1] +
                     kf[6] * b[2] + kf[7] * b[3];
          }
        }
#pragma unroll
        for (int hh = 0; hh < kQPerKv; ++hh) scp[(t * kQPerKv + hh) * 4 + qd] = s[hh];
#pragma unroll
        for (int c = 0; c < 8; ++c) vt[t * 32 + c * 4 + qd] = vv[c];
      }
      sycl::group_barrier(it.get_group());
      // 2. online softmax: sub-group h2 (lanes 0..127) owns head h2, 4 keys per lane; max and sum by
      //    sub-group reductions (no work-group barriers), running max / sum / rescale kept in SLM
      if (lid < kQPerKv * 16) {
        const int h2 = lid / 16, l16 = lid % 16;
        auto sg = it.get_sub_group();
        float sv[4];
        float tmax = kNegInf;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int key = u * 16 + l16;
          const float* a = &scp[(key * kQPerKv + h2) * 4];
          sv[u] = key < nt ? ((a[0] + a[1]) + (a[2] + a[3])) * kScale : kNegInf;
          tmax = sycl::fmax(tmax, sv[u]);
        }
        tmax = sycl::reduce_over_group(sg, tmax, sycl::maximum<float>());
        const float mold = mstate[h2];
        const float mnew = sycl::fmax(mold, tmax);
        float tsum = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int key = u * 16 + l16;
          const float pv = key < nt ? sycl::exp(sv[u] - mnew) : 0.f;
          pr[h2 * kTile + key] = p.bf16_probs ? dev::rbf(pv) : pv;  // the sum keeps fp32 (torch CPU flash)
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
      sycl::group_barrier(it.get_group());
      // 3. P V from SLM, 8 keys per step (loads first)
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
          dev::unpack8(vv[u], vf);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[j] += pw[u] * vf[j];
        }
      }
      sycl::group_barrier(it.get_group());  // toks / pr / vt reused by the next tile
    }
    float mrun = mstate[h], lrun = lstate[h];
    {
      const size_t base = (static_cast<size_t>(m) * p.parts + part) * kQPerKv + h;
#pragma unroll
      for (int j = 0; j < 8; j += 4)
        *reinterpret_cast<sycl::float4*>(p.acc_out + base * kHeadDim + dg * 8 + j) =
            sycl::float4(acc[j], acc[j + 1], acc[j + 2], acc[j + 3]);
      if (dg == 0) {
        p.ml_out[base * 2] = mrun;
        p.ml_out[base * 2 + 1] = lrun;
      }
    }

    // the last work-group of query m to finish merges the parts, then applies the output gate
    if (p.parts > 1) {
      dev::release_lanes();
      sycl::group_barrier(it.get_group());
      uint32_t last = 0;
      if (lid == 0) {
        dev::dev_atomic<uint32_t> ctr(p.cnt[static_cast<size_t>(m) * kCtrStride]);
        const uint32_t old = ctr.fetch_add(1u);
        last = old == static_cast<uint32_t>(p.parts - 1) ? 1u : 0u;
        if (last) ctr.store(0u);
      }
      last = sycl::group_broadcast(it.get_group(), last, 0);
      if (!last) return;
      if (it.get_sub_group().get_group_linear_id() == 0) dev::acquire_l1();
      sycl::group_barrier(it.get_group());
      const size_t b0 = static_cast<size_t>(m) * p.parts * kQPerKv + h;  // + pp * kQPerKv
      float mx = kNegInf;
      for (int pp = 0; pp < p.parts; pp += 16) {
        float mv[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) mv[u] = p.ml_out[(b0 + sycl::min(pp + u, p.parts - 1) * kQPerKv) * 2];
#pragma unroll
        for (int u = 0; u < 16; ++u) mx = sycl::fmax(mx, mv[u]);
      }
      float l = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] = 0.f;
      for (int pp = 0; pp < p.parts; pp += 8) {
        float mv[8], lv[8];
        sycl::float4 a0[8], a1[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const size_t b = b0 + sycl::min(pp + u, p.parts - 1) * kQPerKv;
          mv[u] = p.ml_out[b * 2];
          lv[u] = p.ml_out[b * 2 + 1];
          a0[u] = *reinterpret_cast<const sycl::float4*>(p.acc_out + b * kHeadDim + dg * 8);
          a1[u] = *reinterpret_cast<const sycl::float4*>(p.acc_out + b * kHeadDim + dg * 8 + 4);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (pp + u >= p.parts || mv[u] == kNegInf) continue;
          const float sc = sycl::exp(mv[u] - mx);
          l += sc * lv[u];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc[j] += sc * a0[u][j];
            acc[j + 4] += sc * a1[u][j];
          }
        }
      }
      mrun = mx;
      lrun = l;
    }
    float g[8];
    dev::unpack8(dev::ld16(p.gate + static_cast<size_t>(m) * p.ldg + h * 2 * kHeadDim + dg * 8), g);
    const float il = 1.0f / lrun;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = dev::rbf(acc[j] * il) * dev::rbf(dev::sigmoidf(g[j]));
    dev::st16(p.out + static_cast<size_t>(m) * p.ldo + h * kHeadDim + dg * 8, dev::pack8(acc));
  }
};

}  // namespace

std::vector<uint16_t> rope_table_bf16(int positions, double theta) {
  std::vector<int32_t> thw(static_cast<size_t>(positions) * 3);
  for (int p = 0; p < positions; ++p) thw[3 * p] = thw[3 * p + 1] = thw[3 * p + 2] = p;
  return rope_rows_bf16(reinterpret_cast<const int32_t(*)[3]>(thw.data()), positions, theta);
}

std::vector<uint16_t> rope_rows_bf16(const int32_t (*thw)[3], int count, double theta) {
  constexpr int kHalf = kRopeDim / 2;
  float inv[kHalf];
  for (int i = 0; i < kHalf; ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(kRopeDim);  // exact
    const float pw = static_cast<float>(std::pow(theta, static_cast<double>(e)));
    inv[i] = 1.0f / pw;
  }
  auto tobf = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };
  std::vector<uint16_t> t(static_cast<size_t>(count) * kRopeDim);
  for (int p = 0; p < count; ++p)
    for (int i = 0; i < kHalf; ++i) {
      const int axis = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
      const float f = static_cast<float>(thw[p][axis]) * inv[i];  // fp32 product, as HF
      t[static_cast<size_t>(p) * kRopeDim + i] = tobf(static_cast<float>(std::cos(static_cast<double>(f))));
      t[static_cast<size_t>(p) * kRopeDim + kHalf + i] = tobf(static_cast<float>(std::sin(static_cast<double>(f))));
    }
  return t;
}

sycl::event attn_prep(sycl::queue& q, const AttnPrepDesc& d) {
  const AttnPrepDesc a = d;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> buf(sycl::range<1>(kHeadDim), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.M) * kRows * 32, 32),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int wg = static_cast<int>(it.get_group(0));
                      const int m = wg / kRows, r = wg % kRows;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      const int ps = a.pos[m];
                      if (r == kRows - 1) {  // v: raw copy into the cache
                        dev::st16(a.v_cache + static_cast<size_t>(ps) * kHeadDim + lid * 8,
                                  dev::ld16(a.v + static_cast<size_t>(m) * a.ldv + lid * 8));
                        return;
                      }
                      const bool isq = r < kQPerKv;
                      const uint16_t* src = isq ? a.qg + static_cast<size_t>(m) * a.ldqg + r * 2 * kHeadDim
                                                : a.k + static_cast<size_t>(m) * a.ldk;
                      uint16_t* dst = isq ? a.q_out + (static_cast<size_t>(m) * kQPerKv + r) * kHeadDim
                                          : a.k_cache + static_cast<size_t>(ps) * kHeadDim;
                      const uint16_t* nw = isq ? a.q_norm_w : a.k_norm_w;
                      float x[8], w[8], y[8];
                      dev::unpack8(dev::ld16(src + lid * 8), x);
                      dev::unpack8(dev::ld16(nw + lid * 8), w);
                      float ss = 0.f;
#pragma unroll
                      for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
                      ss = dev::seg_sum(it, &buf[0], ss, 32);
                      const float rr = sycl::rsqrt(ss * (1.0f / kHeadDim) + a.eps);
#pragma unroll
                      for (int j = 0; j < 8; ++j) {
                        y[j] = dev::rbf((x[j] * rr) * (1.0f + w[j]));
                        buf[lid * 8 + j] = y[j];
                      }
                      sycl::group_barrier(it.get_group());
                      if (lid < kRopeDim / 8) {
                        const uint16_t* cs = a.rope + static_cast<size_t>(ps) * kRopeDim;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                          const int i = lid * 8 + j, f = i % (kRopeDim / 2);
                          const float c = dev::bf16_to_float(cs[f]), s = dev::bf16_to_float(cs[kRopeDim / 2 + f]);
                          const float partner = i < kRopeDim / 2 ? -buf[i + kRopeDim / 2] : buf[i - kRopeDim / 2];
                          y[j] = dev::rbf(dev::rbf(y[j] * c) + dev::rbf(partner * s));
                        }
                      }
                      dev::st16(dst + lid * 8, dev::pack8(y));
                    });
  });
}

size_t attn_scratch_floats(int M, int parts) {
  return static_cast<size_t>(M) * parts * kQPerKv * (kHeadDim + 2);
}
size_t attn_counter_words(int M) { return static_cast<size_t>(M) * kCtrStride; }

sycl::event attention(sycl::queue& q, const AttnDesc& d, std::vector<sycl::event>* ev) {
  AttnParams p{};
  p.pos = d.pos;
  p.q = d.q;
  p.kc = d.k_cache;
  p.vc = d.v_cache;
  p.sel_blocks = d.sel ? d.sel->blocks : nullptr;
  p.sel_count = d.sel ? d.sel->count : nullptr;
  p.sel_ld = d.sel ? d.sel->ld : 0;
  p.parts = d.parts < 1 ? 1 : d.parts;
  p.acc_out = d.scratch;
  p.ml_out = d.scratch + static_cast<size_t>(d.M) * p.parts * kQPerKv * kHeadDim;
  p.cnt = d.counters;
  p.gate = d.gate;
  p.ldg = d.ldg;
  p.out = d.out;
  p.ldo = d.ldo > 0 ? d.ldo : kQPerKv * kHeadDim;
  p.bf16_probs = d.bf16_probs ? 1 : 0;
  const int M = d.M, parts = p.parts;
  sycl::event e = q.submit([&](sycl::handler& cg) {
    AttnKernel k{p,
                 sycl::local_accessor<float, 1>(sycl::range<1>(kQPerKv * kHeadDim), cg),
                 sycl::local_accessor<float, 1>(sycl::range<1>(kTile * kQPerKv * 4), cg),
                 sycl::local_accessor<float, 1>(sycl::range<1>(kQPerKv * kTile), cg),
                 sycl::local_accessor<int32_t, 1>(sycl::range<1>(kTile), cg),
                 sycl::local_accessor<sycl::uint4, 1>(sycl::range<1>(kTile * kHeadDim / 8), cg),
                 sycl::local_accessor<float, 1>(sycl::range<1>(kQPerKv), cg),
                 sycl::local_accessor<float, 1>(sycl::range<1>(kQPerKv), cg),
                 sycl::local_accessor<float, 1>(sycl::range<1>(kQPerKv), cg)};
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * parts * kWg, kWg), k);
  });
  if (ev) ev->push_back(e);
  return e;
}

}  // namespace crocinfer

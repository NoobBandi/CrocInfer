// SPDX-License-Identifier: Apache-2.0
// MXFP4 MoE experts for decode (see include/crocinfer/moe_mxfp4.h).
//
// A work-group takes a few weight rows. Mostly tpr consecutive lanes share a row,
// each lane reading every tpr-th 32-element scale block (16 bytes of nibbles plus its scale byte), xor
// shuffles summing the lanes' partial dot products, the input vector in SLM transposed (see
// block_dot). Nano's up (rows of 24 blocks) and its down at M = 1 read the work-group's blocks as
// one flat contiguous run instead, each block's dot product to SLM, summed per row after (faster
// there).
//
// E2M1 -> fp16 without a table: placing the nibble's exponent and mantissa bits at fp16 bits 9-11
// gives exactly value * 2^-14 for all 16 codes (code 1, 0.5, lands on the fp16 subnormal 2^-15), so
// the 2^14 is folded into the block scale.

#include "crocinfer/moe_mxfp4.h"

#include "kcommon.h"

namespace crocinfer {
namespace {

using kc::G;

constexpr int kWg = 128;      // work-items per work-group (8 sub-groups of 16)
constexpr int kUpRows = 32;   // W1 rows per up work-group
constexpr int kUpRowsSw = 16; // with swiglu (gate and up rows each: 32 rows)
constexpr int kDownRows = 32; // W2 rows per down work-group

inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline float round_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return sycl::bit_cast<float>(u & 0xFFFF0000u);
}
// E8M0 scale times 2^14 (the fp16 trick's factor). Byte 0 (2^-127) gives 0, as do the reference's
// all-zero blocks.
inline float e8m0_x16k(uint8_t s) {
  return s == 0 ? 0.f : sycl::bit_cast<float>(static_cast<uint32_t>(s) << 23) * 16384.0f;
}

// 4 bytes = 8 nibbles (element 2i in the low nibble of byte i) -> 8 floats (times 2^-14).
inline void fp4x8(uint32_t w, float* f) {
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint32_t v = w >> (8 * b);
    const uint32_t bits = ((v & 0x8u) << 12) | ((v & 0x7u) << 9) | ((v & 0x80u) << 24) | ((v & 0x70u) << 21);
    const auto h = sycl::bit_cast<sycl::vec<sycl::half, 2>>(bits);
    f[2 * b] = static_cast<float>(h[0]);
    f[2 * b + 1] = static_cast<float>(h[1]);
  }
}

// Dot product of one 32-element block (16 bytes) with its 32 inputs in SLM, element j at x[j * nb]:
// nb = 1 in natural order, or the block count with x stored transposed (element j of block b at
// j * nb + b), where lanes taking consecutive blocks read consecutive words instead of one bank.
inline float block_dot(const sycl::uint4& v, const CROCINFER_LOCAL float* x, int nb) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float w[8];
    fp4x8(v[i], w);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += w[j] * x[(8 * i + j) * nb];
  }
  return acc;
}

inline int up_rows(const MoeMxfp4Shape& s) { return s.swiglu ? kUpRowsSw : kUpRows; }

inline size_t h_floats(const MoeMxfp4Shape& s) { return static_cast<size_t>(s.M) * s.topk * s.I; }
inline size_t y_floats(const MoeMxfp4Shape& s) { return static_cast<size_t>(s.M) * s.topk * s.K; }

// Everything the up and down launches read.
struct Mx4Dec {
  const uint16_t* x;
  const uint8_t *w1, *s1, *w2, *s2;
  const int32_t* tid;
  float *h, *y;
  int K, I, E, topk, R;
  float clamp, inv_clamp;
};

inline const CROCINFER_LOCAL float* slm(const sycl::local_accessor<float, 1>& a) {
  return (const CROCINFER_LOCAL float*)a.template get_multi_ptr<sycl::access::decorated::no>().get();
}

// 1. up + act: one work-group per (row r = token-expert, ur rows of W1; with swiglu also the ur up
// rows I + n0..) -> h[r]. FLAT (Nano, clamped ReLU^2): the blocks as one contiguous run, x natural.
// Otherwise (swiglu): tpr lanes per row, x transposed.
template <bool FLAT>
sycl::event submit_up(sycl::queue& q, const Mx4Dec& p, int ur, bool swiglu) {
  const int up_groups = p.I / ur;
  const int nrw = swiglu ? 2 * ur : ur;
  const size_t w1_rows = swiglu ? 2 * static_cast<size_t>(p.I) : static_cast<size_t>(p.I);
  const int KB = p.K / 32;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(static_cast<size_t>(p.K)), cg);
    sycl::local_accessor<float, 1> part(sycl::range<1>(static_cast<size_t>(nrw) * (FLAT ? KB : 1)), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.R) * up_groups * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int K = p.K, I = p.I;
                      const int wg = static_cast<int>(it.get_group(0));
                      const int r = wg / up_groups, n0 = (wg % up_groups) * ur;
                      const int tok = r / p.topk;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      int e = kc::ldg(p.tid + r);
                      e = e < 0 ? 0 : (e >= p.E ? p.E - 1 : e);
                      for (int k = lid; k < K; k += kWg)
                        xs[FLAT ? k : (k % 32) * KB + k / 32] = bf16_to_float(kc::ldg(p.x + static_cast<size_t>(tok) * K + k));
                      sycl::group_barrier(it.get_group());
                      const CROCINFER_LOCAL float* xl = slm(xs);
                      const size_t row0 = static_cast<size_t>(e) * w1_rows + n0;
                      float* hr = p.h + static_cast<size_t>(r) * I + n0;
                      if constexpr (FLAT) {
                        const uint8_t* wb = p.w1 + row0 * (K / 2);
                        const uint8_t* sb = p.s1 + row0 * KB;
                        for (int b = lid; b < nrw * KB; b += kWg) {
                          const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wb + static_cast<size_t>(b) * 16));
                          part[b] = block_dot(v, xl + (b % KB) * 32, 1) * e8m0_x16k(*G(sb + b));
                        }
                        sycl::group_barrier(it.get_group());
                        if (lid < ur) {
                          float acc = 0.f;
                          for (int kb = 0; kb < KB; ++kb) acc += part[lid * KB + kb];
                          // clamped ReLU^2 with the reference's bf16 rounding points
                          const float a0 = round_bf16(acc);
                          const float c = round_bf16(p.clamp * sycl::tanh(a0 * p.inv_clamp));
                          const float rl = c > 0.f ? c : 0.f;
                          *G(hr + lid) = round_bf16(rl * rl);
                        }
                      } else {
                        const int tpr = kWg / nrw, lr = lid / tpr, t = lid % tpr;
                        const size_t row = row0 + (lr < ur ? lr : I + lr - ur);
                        const uint8_t* wr = p.w1 + row * (K / 2);
                        const uint8_t* sr = p.s1 + row * KB;
                        float sum = 0.f;
                        for (int kb = t; kb < KB; kb += tpr) {
                          const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wr + static_cast<size_t>(kb) * 16));
                          sum += block_dot(v, xl + kb, KB) * e8m0_x16k(*G(sr + kb));
                        }
                        const auto sg = it.get_sub_group();
                        for (int o = tpr / 2; o > 0; o /= 2) sum += sycl::permute_group_by_xor(sg, sum, o);
                        if (t == 0) part[lr] = sum;
                        sycl::group_barrier(it.get_group());
                        if (lid < ur) {
                          if (swiglu) {
                            const float g = part[lid], u = part[ur + lid];
                            *G(hr + lid) = round_bf16(g / (1.0f + sycl::exp(-g)) * u);
                          } else {
                            const float a0 = round_bf16(part[lid]);
                            const float c = round_bf16(p.clamp * sycl::tanh(a0 * p.inv_clamp));
                            const float rl = c > 0.f ? c : 0.f;
                            *G(hr + lid) = round_bf16(rl * rl);
                          }
                        }
                      }
                    });
  });
}

// 2. down: one work-group per (row r, kDownRows rows of W2); y[r] = W2[e] h[r]. FLAT as up's.
template <bool FLAT>
sycl::event submit_down(sycl::queue& q, const Mx4Dec& p, sycl::event dep) {
  const int down_groups = p.K / kDownRows;
  const int IB = p.I / 32;
  return q.submit([&](sycl::handler& cg) {
    cg.depends_on(dep);
    sycl::local_accessor<float, 1> hs(sycl::range<1>(static_cast<size_t>(p.I)), cg);
    sycl::local_accessor<float, 1> part(sycl::range<1>(FLAT ? static_cast<size_t>(kDownRows) * IB : 1), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(p.R) * down_groups * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int K = p.K, I = p.I;
                      const int wg = static_cast<int>(it.get_group(0));
                      const int r = wg / down_groups, j0 = (wg % down_groups) * kDownRows;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      int e = kc::ldg(p.tid + r);
                      e = e < 0 ? 0 : (e >= p.E ? p.E - 1 : e);
                      for (int i = lid * 4; i < I; i += kWg * 4) {
                        const sycl::float4 v = *G(reinterpret_cast<const sycl::float4*>(p.h + static_cast<size_t>(r) * I + i));
#pragma unroll
                        for (int c = 0; c < 4; ++c) hs[FLAT ? i + c : ((i + c) % 32) * IB + (i + c) / 32] = v[c];
                      }
                      sycl::group_barrier(it.get_group());
                      const CROCINFER_LOCAL float* hl = slm(hs);
                      const size_t row0 = static_cast<size_t>(e) * K + j0;
                      float* yr = p.y + static_cast<size_t>(r) * K + j0;
                      if constexpr (FLAT) {
                        const uint8_t* wb = p.w2 + row0 * (I / 2);
                        const uint8_t* sb = p.s2 + row0 * IB;
                        for (int b = lid; b < kDownRows * IB; b += kWg) {
                          const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wb + static_cast<size_t>(b) * 16));
                          part[b] = block_dot(v, hl + (b % IB) * 32, 1) * e8m0_x16k(*G(sb + b));
                        }
                        sycl::group_barrier(it.get_group());
                        if (lid < kDownRows) {
                          float acc = 0.f;
                          for (int ib = 0; ib < IB; ++ib) acc += part[lid * IB + ib];
                          *G(yr + lid) = acc;
                        }
                      } else {
                        constexpr int tpr = kWg / kDownRows;
                        const int lr = lid / tpr, t = lid % tpr;
                        const uint8_t* wr = p.w2 + (row0 + lr) * (I / 2);
                        const uint8_t* sr = p.s2 + (row0 + lr) * IB;
                        float sum = 0.f;
                        for (int ib = t; ib < IB; ib += tpr) {
                          const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wr + static_cast<size_t>(ib) * 16));
                          sum += block_dot(v, hl + ib, IB) * e8m0_x16k(*G(sr + ib));
                        }
                        const auto sg = it.get_sub_group();
                        for (int o = tpr / 2; o > 0; o /= 2) sum += sycl::permute_group_by_xor(sg, sum, o);
                        if (t == 0) *G(yr + lr) = sum;
                      }
                    });
  });
}

}  // namespace

bool moe_mxfp4_supported(const MoeMxfp4Shape& s) {
  return s.M >= 1 && s.M <= 8 && s.topk >= 1 && s.K % 32 == 0 && s.I % 32 == 0 && s.I % kUpRows == 0 &&
         s.K % kDownRows == 0 && s.K <= 4096 && s.I <= 8192 && (kUpRows * (s.K / 32)) % 16 == 0 &&
         (kDownRows * (s.I / 32)) % 16 == 0 && s.K % 4 == 0;
}

size_t moe_mxfp4_workspace_bytes(const MoeMxfp4Shape& s) { return (h_floats(s) + y_floats(s)) * sizeof(float); }

sycl::event moe_mxfp4_decode(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a, std::vector<sycl::event>* ev) {
  const int K = s.K, topk = s.topk;
  const float* y = a.workspace + h_floats(s);
  const float* tw = a.topk_w;
  float* out = a.out;
  const Mx4Dec p{a.x, a.w1, a.s1, a.w2, a.s2, a.topk_ids, a.workspace, a.workspace + h_floats(s),
                 s.K, s.I, s.E, s.topk, s.M * s.topk, s.clamp, 1.0f / s.clamp};
  // Nano's shapes (rows of 24 / 64 blocks) are faster flat for up and, at M = 1, for down (measured
  // 24.1 vs 27.1 us and 19.8 vs 20.6 us); Qwen4's (64 / 8 blocks, swiglu) with lanes per row.
  const bool flat = !s.swiglu;
  sycl::event e1 = flat ? submit_up<true>(q, p, up_rows(s), false) : submit_up<false>(q, p, up_rows(s), s.swiglu);
  sycl::event e2 = flat && s.M == 1 ? submit_down<true>(q, p, e1) : submit_down<false>(q, p, e1);

  // 3. sum: out[tok] = sum_t w_t y[tok, t] (fixed order) ------------------------------------------------
  uint16_t* out16 = a.out_bf16;
  const float *add = a.add, *adds = a.add_scale;
  sycl::event e3 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e2);
    const int M = s.M;
    cg.parallel_for(sycl::range<1>(static_cast<size_t>(M) * K), [=](sycl::id<1> idx) {
      const int tok = static_cast<int>(idx[0]) / K, k = static_cast<int>(idx[0]) % K;
      float acc = 0.f;
      for (int t = 0; t < topk; ++t)
        acc += kc::ldg(tw + tok * topk + t) * kc::ldg(y + (static_cast<size_t>(tok) * topk + t) * K + k);
      if (out16) {  // moe_decode's store: + the gated shared expert, bf16
        if (add) acc += kc::ldg(add + static_cast<size_t>(tok) * K + k) * (adds ? kc::ldg(adds + tok) : 1.0f);
        kc::stg(out16 + static_cast<size_t>(tok) * K + k, static_cast<uint16_t>(sycl::bit_cast<uint32_t>(round_bf16(acc)) >> 16));
      } else {
        kc::stg(out + static_cast<size_t>(tok) * K + k, acc);
      }
    });
  });
  if (ev) ev->insert(ev->end(), {e1, e2, e3});
  return e3;
}

}  // namespace crocinfer

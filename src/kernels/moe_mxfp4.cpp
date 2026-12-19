// SPDX-License-Identifier: Apache-2.0
// MXFP4 latent MoE experts for decode (see include/crocinfer/moe_mxfp4.h).
//
// Every lane reads one 32-element scale block per load: 16 contiguous bytes of nibbles plus its scale
// byte, and the 16 lanes of a sub-group read 256 contiguous bytes (rows of an expert are contiguous,
// so a work-group walks its rows' bytes front to back across row ends). Per-block partial dot
// products go to SLM and are summed per row once.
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

// Dot product of one 32-element block (16 bytes) with x[0..32) in SLM.
inline float block_dot(const sycl::uint4& v, const CROCINFER_LOCAL float* x) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float w[8];
    fp4x8(v[i], w);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += w[j] * x[8 * i + j];
  }
  return acc;
}

inline size_t h_floats(const MoeMxfp4Shape& s) { return static_cast<size_t>(s.M) * s.topk * s.I; }
inline size_t y_floats(const MoeMxfp4Shape& s) { return static_cast<size_t>(s.M) * s.topk * s.K; }

}  // namespace

bool moe_mxfp4_supported(const MoeMxfp4Shape& s) {
  return s.M >= 1 && s.M <= 8 && s.topk >= 1 && s.K % 32 == 0 && s.I % 32 == 0 && s.I % kUpRows == 0 &&
         s.K % kDownRows == 0 && s.K <= 4096 && s.I <= 8192 && (kUpRows * (s.K / 32)) % 16 == 0 &&
         (kDownRows * (s.I / 32)) % 16 == 0 && s.K % 4 == 0;
}

size_t moe_mxfp4_workspace_bytes(const MoeMxfp4Shape& s) { return (h_floats(s) + y_floats(s)) * sizeof(float); }

sycl::event moe_mxfp4_decode(sycl::queue& q, const MoeMxfp4Shape& s, const MoeMxfp4Args& a) {
  const int K = s.K, I = s.I, E = s.E, topk = s.topk;
  const int R = s.M * topk;
  const int KB = K / 32, IB = I / 32;
  const float clamp = s.clamp, inv_clamp = 1.0f / s.clamp;
  float* h = a.workspace;
  float* y = a.workspace + h_floats(s);
  const uint16_t* x = a.x;
  const uint8_t *w1 = a.w1, *s1 = a.s1, *w2 = a.w2, *s2 = a.s2;
  const int32_t* tid = a.topk_ids;
  const float* tw = a.topk_w;
  float* out = a.out;

  // 1. up + act: one work-group per (row r = token-expert, kUpRows rows of W1) -------------------------
  const int up_groups = I / kUpRows;
  sycl::event e1 = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> xs(sycl::range<1>(static_cast<size_t>(K)), cg);
    sycl::local_accessor<float, 1> part(sycl::range<1>(static_cast<size_t>(kUpRows) * KB), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(R) * up_groups * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int wg = static_cast<int>(it.get_group(0));
                      const int r = wg / up_groups, n0 = (wg % up_groups) * kUpRows;
                      const int tok = r / topk;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      int e = kc::ldg(tid + r);
                      e = e < 0 ? 0 : (e >= E ? E - 1 : e);
                      for (int k = lid; k < K; k += kWg) xs[k] = bf16_to_float(kc::ldg(x + static_cast<size_t>(tok) * K + k));
                      sycl::group_barrier(it.get_group());
                      const CROCINFER_LOCAL float* xl = (CROCINFER_LOCAL float*)xs.template get_multi_ptr<sycl::access::decorated::no>().get();
                      const size_t row0 = static_cast<size_t>(e) * I + n0;
                      const uint8_t* wb = w1 + row0 * (K / 2);
                      const uint8_t* sb = s1 + row0 * KB;
                      for (int b = lid; b < kUpRows * KB; b += kWg) {
                        const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wb + static_cast<size_t>(b) * 16));
                        const float sc = e8m0_x16k(*G(sb + b));
                        const int kb = b % KB;
                        part[b] = block_dot(v, xl + kb * 32) * sc;
                      }
                      sycl::group_barrier(it.get_group());
                      if (lid < kUpRows) {
                        float acc = 0.f;
                        for (int kb = 0; kb < KB; ++kb) acc += part[lid * KB + kb];
                        // clamped ReLU^2 with the reference's bf16 rounding points
                        const float a0 = round_bf16(acc);
                        const float c = round_bf16(clamp * sycl::tanh(a0 * inv_clamp));
                        const float rl = c > 0.f ? c : 0.f;
                        *G(h + static_cast<size_t>(r) * I + n0 + lid) = round_bf16(rl * rl);
                      }
                    });
  });

  // 2. down: one work-group per (row r, kDownRows rows of W2); y[r] = W2[e] h[r] ------------------------
  const int down_groups = K / kDownRows;
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e1);
    sycl::local_accessor<float, 1> hs(sycl::range<1>(static_cast<size_t>(I)), cg);
    sycl::local_accessor<float, 1> part(sycl::range<1>(static_cast<size_t>(kDownRows) * IB), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(R) * down_groups * kWg, kWg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                      const int wg = static_cast<int>(it.get_group(0));
                      const int r = wg / down_groups, j0 = (wg % down_groups) * kDownRows;
                      const int lid = static_cast<int>(it.get_local_id(0));
                      int e = kc::ldg(tid + r);
                      e = e < 0 ? 0 : (e >= E ? E - 1 : e);
                      for (int i = lid * 4; i < I; i += kWg * 4) {
                        const sycl::float4 v = *G(reinterpret_cast<const sycl::float4*>(h + static_cast<size_t>(r) * I + i));
                        hs[i] = v[0], hs[i + 1] = v[1], hs[i + 2] = v[2], hs[i + 3] = v[3];
                      }
                      sycl::group_barrier(it.get_group());
                      const CROCINFER_LOCAL float* hl = (CROCINFER_LOCAL float*)hs.template get_multi_ptr<sycl::access::decorated::no>().get();
                      const size_t row0 = static_cast<size_t>(e) * K + j0;
                      const uint8_t* wb = w2 + row0 * (I / 2);
                      const uint8_t* sb = s2 + row0 * IB;
                      for (int b = lid; b < kDownRows * IB; b += kWg) {
                        const sycl::uint4 v = *G(reinterpret_cast<const sycl::uint4*>(wb + static_cast<size_t>(b) * 16));
                        const float sc = e8m0_x16k(*G(sb + b));
                        const int ib = b % IB;
                        part[b] = block_dot(v, hl + ib * 32) * sc;
                      }
                      sycl::group_barrier(it.get_group());
                      if (lid < kDownRows) {
                        float acc = 0.f;
                        for (int ib = 0; ib < IB; ++ib) acc += part[lid * IB + ib];
                        *G(y + static_cast<size_t>(r) * K + j0 + lid) = acc;
                      }
                    });
  });

  // 3. sum: out[tok] = sum_t w_t y[tok, t] (fixed order) ------------------------------------------------
  sycl::event e3 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e2);
    const int M = s.M;
    cg.parallel_for(sycl::range<1>(static_cast<size_t>(M) * K), [=](sycl::id<1> idx) {
      const int tok = static_cast<int>(idx[0]) / K, k = static_cast<int>(idx[0]) % K;
      float acc = 0.f;
      for (int t = 0; t < topk; ++t)
        acc += kc::ldg(tw + tok * topk + t) * kc::ldg(y + (static_cast<size_t>(tok) * topk + t) * K + k);
      kc::stg(out + static_cast<size_t>(tok) * K + k, acc);
    });
  });
  return e3;
}

}  // namespace crocinfer

// SPDX-License-Identifier: Apache-2.0
// Decode-sized block-FP8 MoE in three SYCL kernels.
//
// Port of qwen4_xpu/moe_decode.py (Triton). Same split and same numerics:
//   1. gate_up: one work-group per (token-expert row, K slice) computes gate and up columns of
//      x @ W13[e] in fp32 with the 128x128 block scales, written as partial sums per K slice.
//   2. down: one work-group per (row, I slice) sums the partials, forms silu(gate) * up rounded to
//      bf16, multiplies by W2[e] and the routing weight.
//   3. sum: adds the top-k x I-slice partials into the bf16 output.
// Rules carried over from the Triton tuning on Xe2: every lane reads 16 contiguous weight bytes per
// load (narrower loads reach half the bandwidth), accumulate in registers and reduce once at the
// end through SLM (no sub-group shuffles), and decode e4m3 with the fp16 bit trick.

#include "b70/moe_decode.h"

namespace b70 {
namespace {

constexpr int kWg = 128;  // work-items per work-group (8 sub-groups of 16)

// e4m3 byte pair (bits 0-7 and 8-15 of w) -> two fp16 bit patterns holding value * 2^-8.
// Shifting sign and exponent+mantissa into fp16 is exact for every e4m3 value, denormals included,
// because the exponent biases differ by 8. Callers fold the 256 into their scale.
inline uint32_t e4m3x2_to_half2_bits(uint32_t w) {
  return ((w & 0x80u) << 8) | ((w & 0x7Fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7F00u) << 15);
}

// 16 e4m3 bytes -> 16 floats (times 2^-8).
inline void decode16(const sycl::uint4& v, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t w = v[i];
    auto lo = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w));
    auto hi = sycl::bit_cast<sycl::vec<sycl::half, 2>>(e4m3x2_to_half2_bits(w >> 16));
    f[4 * i + 0] = static_cast<float>(lo[0]);
    f[4 * i + 1] = static_cast<float>(lo[1]);
    f[4 * i + 2] = static_cast<float>(hi[0]);
    f[4 * i + 3] = static_cast<float>(hi[1]);
  }
}

inline float e4m3_to_float(uint8_t b) {
  uint16_t bits = static_cast<uint16_t>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
  return static_cast<float>(sycl::bit_cast<sycl::half>(bits)) * 256.0f;
}

inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

inline uint16_t float_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);  // round to nearest even (inputs here are finite)
  return static_cast<uint16_t>(u >> 16);
}

struct Tiles {
  int bk1;  // K rows per gate_up work-group
  int bk2;  // I rows per down work-group
};

inline Tiles tiles_for(int M) { return M == 1 ? Tiles{64, 16} : Tiles{128, 32}; }

// Workspace layout: h [KS1, R, N2] fp32 (columns permuted, see gate_up), then p [R, KS2, H] fp32.
inline size_t h_floats(const MoeDecodeShape& s, const Tiles& t) {
  return static_cast<size_t>(s.K / t.bk1) * s.M * s.topk * s.N2;
}
inline size_t p_floats(const MoeDecodeShape& s, const Tiles& t) {
  return static_cast<size_t>(s.M) * s.topk * (s.N2 / 2 / t.bk2) * s.H;
}

// Column permutation of h inside a K slice: lane c of a row covers columns c*16 .. c*16+15, and the
// reduced sums are stored as f = j * LR + c (j = column within the lane's 16, LR = lanes per row) so
// that both the SLM reduction and the global store are contiguous across lanes.
inline int h_pos(int col, int lr) { return (col % 16) * lr + col / 16; }

}  // namespace

bool moe_decode_supported(const MoeDecodeShape& s) {
  if (s.M < 1 || s.M > 8) return false;
  Tiles t = tiles_for(s.M);
  int lr = s.N2 / 16;
  int I = s.N2 / 2;
  return s.K % 128 == 0 && s.N2 % 256 == 0 && lr <= kWg && kWg % lr == 0 && s.K % t.bk1 == 0 &&
         I % t.bk2 == 0 && s.H % (16 * kWg) == 0 && s.H % 512 == 0 && (kWg / lr) <= t.bk1;
}

size_t moe_decode_workspace_bytes(const MoeDecodeShape& s) {
  Tiles t = tiles_for(s.M);
  return (h_floats(s, t) + p_floats(s, t)) * sizeof(float);
}

sycl::event moe_decode(sycl::queue& q, const MoeDecodeShape& s, const MoeDecodeArgs& a,
                       sycl::event* ev_parts) {
  const Tiles t = tiles_for(s.M);
  const int K = s.K, N2 = s.N2, H = s.H, E = s.E, topk = s.topk;
  const int I = N2 / 2;
  const int R = s.M * topk;
  const int KS1 = K / t.bk1;
  const int KS2 = I / t.bk2;
  const int LR = N2 / 16;        // lanes covering one W13 row
  const int S1 = kWg / LR;       // W13 rows processed side by side in a work-group
  const int bk1 = t.bk1, bk2 = t.bk2;
  float* h = a.workspace;
  float* p = a.workspace + h_floats(s, t);
  const bool has_xs = a.x_scale != nullptr;
  const void* xin = a.x;
  const float* xs = a.x_scale;
  const uint8_t* w13 = a.w13;
  const float* s13 = a.s13;
  const uint8_t* w2 = a.w2;
  const float* s2 = a.s2;
  const float* tw = a.topk_w;
  const int32_t* tid = a.topk_ids;
  uint16_t* out = a.out;
  const float* addp = a.add;

  // 1. gate_up -----------------------------------------------------------------------------------
  sycl::event e1 = q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(S1) * N2), cg);
    cg.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(R) * KS1 * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int row = wg / KS1, ks = wg % KS1;
          const int lid = static_cast<int>(it.get_local_id(0));
          const int c = lid % LR, sidx = lid / LR;
          const int tok = row / topk;
          int e = tid[row];
          e = e < 0 ? 0 : (e >= E ? E - 1 : e);
          const uint8_t* wrow = w13 + static_cast<size_t>(e) * K * N2 + c * 16;
          float acc[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[j] = 0.f;
          for (int kk = sidx; kk < bk1; kk += S1) {
            const int k = ks * bk1 + kk;
            float xv;
            if (has_xs) {
              xv = e4m3_to_float(static_cast<const uint8_t*>(xin)[tok * K + k]) * xs[tok * (K / 128) + k / 128];
            } else {
              xv = bf16_to_float(static_cast<const uint16_t*>(xin)[tok * K + k]);
            }
            sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(wrow + static_cast<size_t>(k) * N2);
            float w[16];
            decode16(v, w);
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += xv * w[j];
          }
          // SLM layout [S1][16][LR]: lanes of a row write consecutive words.
#pragma unroll
          for (int j = 0; j < 16; ++j) slm[(sidx * 16 + j) * LR + c] = acc[j];
          sycl::group_barrier(it.get_group());
          const int kb = (ks * bk1) / 128;
          const float* srow = s13 + (static_cast<size_t>(e) * (K / 128) + kb) * (N2 / 128);
          float* hrow = h + (static_cast<size_t>(ks) * R + row) * N2;
          for (int f = lid; f < N2; f += kWg) {
            float sum = 0.f;
            for (int si = 0; si < S1; ++si) sum += slm[si * N2 + f];
            const int cc = f % LR;           // lane that produced it
            const float sc = srow[cc / 8];   // its 16 columns sit in block (cc*16)/128
            hrow[f] = sum * (sc * 256.0f);
          }
        });
  });

  // 2. down --------------------------------------------------------------------------------------
  const int G = kWg / bk2;  // partial-sum groups when forming the activation
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e1);
    sycl::local_accessor<float, 1> red(sycl::range<1>(static_cast<size_t>(G) * bk2 * 2), cg);
    sycl::local_accessor<float, 1> act(sycl::range<1>(bk2), cg);
    const int NH = H / (16 * kWg);  // column tiles of the down projection
    cg.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(R) * KS2 * NH * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int nh = wg % NH;
          const int ks = (wg / NH) % KS2;
          const int row = wg / (NH * KS2);
          const int lid = static_cast<int>(it.get_local_id(0));
          int e = tid[row];
          e = e < 0 ? 0 : (e >= E ? E - 1 : e);
          const float rw = tw[row];
          // activation for rows ks*bk2 .. +bk2 from the gate_up partials
          {
            const int kk = lid % bk2, pg = lid / bk2;
            const int k = ks * bk2 + kk;
            const int pg_pos = h_pos(k, LR), pu_pos = h_pos(I + k, LR);
            float g = 0.f, u = 0.f;
            for (int pp = pg; pp < KS1; pp += G) {
              const float* hrow = h + (static_cast<size_t>(pp) * R + row) * N2;
              g += hrow[pg_pos];
              u += hrow[pu_pos];
            }
            red[(pg * bk2 + kk) * 2 + 0] = g;
            red[(pg * bk2 + kk) * 2 + 1] = u;
            sycl::group_barrier(it.get_group());
            if (lid < bk2) {
              float gs = 0.f, us = 0.f;
              for (int gi = 0; gi < G; ++gi) {
                gs += red[(gi * bk2 + lid) * 2 + 0];
                us += red[(gi * bk2 + lid) * 2 + 1];
              }
              const float av = gs / (1.0f + sycl::exp(-gs)) * us;
              act[lid] = bf16_to_float(float_to_bf16(av));  // grouped-GEMM path rounds to bf16
            }
            sycl::group_barrier(it.get_group());
          }
          const int n0 = nh * 16 * kWg + lid * 16;
          const uint8_t* wbase = w2 + static_cast<size_t>(e) * I * H + n0;
          float acc[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) acc[j] = 0.f;
#pragma unroll 8
          for (int kk = 0; kk < bk2; ++kk) {
            const int k = ks * bk2 + kk;
            const float av = act[kk];
            sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(wbase + static_cast<size_t>(k) * H);
            float w[16];
            decode16(v, w);
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] += av * w[j];
          }
          const int kb = (ks * bk2) / 128;
          const float sc = s2[(static_cast<size_t>(e) * (I / 128) + kb) * (H / 128) + n0 / 128];
          const float mul = sc * 256.0f * rw;
          float* prow = p + (static_cast<size_t>(row) * KS2 + ks) * H + n0;
#pragma unroll
          for (int j = 0; j < 16; j += 4) {
            *reinterpret_cast<sycl::float4*>(prow + j) =
                sycl::float4(acc[j] * mul, acc[j + 1] * mul, acc[j + 2] * mul, acc[j + 3] * mul);
          }
        });
  });

  // 3. sum ---------------------------------------------------------------------------------------
  const int parts = topk * KS2;
  // A work-group covers 64 columns: 16 column lanes x 8 groups that split the partials, so a
  // token's 2048 columns use 32 work-groups instead of 4 serial ones.
  constexpr int kSumCols = 64, kSumGroups = kWg / (kSumCols / 4);
  sycl::event e3 = q.submit([&](sycl::handler& cg) {
    cg.depends_on(e2);
    sycl::local_accessor<sycl::float4, 1> red(sycl::range<1>(kWg), cg);
    const int nblk = H / kSumCols;
    cg.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(s.M) * nblk * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int wg = static_cast<int>(it.get_group(0));
          const int tok = wg / nblk, blk = wg % nblk;
          const int lid = static_cast<int>(it.get_local_id(0));
          const int cl = lid % (kSumCols / 4), pg = lid / (kSumCols / 4);
          const int n = blk * kSumCols + cl * 4;
          const float* base = p + static_cast<size_t>(tok) * parts * H + n;
          sycl::float4 acc(0.f);
          for (int j = pg; j < parts; j += kSumGroups)
            acc += *reinterpret_cast<const sycl::float4*>(base + static_cast<size_t>(j) * H);
          red[lid] = acc;
          sycl::group_barrier(it.get_group());
          if (pg == 0) {
            for (int gi = 1; gi < kSumGroups; ++gi) acc += red[gi * (kSumCols / 4) + cl];
            if (addp) acc += *reinterpret_cast<const sycl::float4*>(addp + static_cast<size_t>(tok) * H + n);
            sycl::vec<uint16_t, 4> o(float_to_bf16(acc[0]), float_to_bf16(acc[1]), float_to_bf16(acc[2]),
                                     float_to_bf16(acc[3]));
            *reinterpret_cast<sycl::vec<uint16_t, 4>*>(out + static_cast<size_t>(tok) * H + n) = o;
          }
        });
  });

  if (ev_parts) {
    ev_parts[0] = e1;
    ev_parts[1] = e2;
    ev_parts[2] = e3;
  }
  return e3;
}

}  // namespace b70

// SPDX-License-Identifier: Apache-2.0
// Kernels of NemoChonk Nano's vision encoder (Pixtral-style, vLLM's pixtral.VisionTransformer as
// Mistral's Nano wrapper runs it; reference: ref/nano/vision_ref.py). The projections run on
// gemm::run; these are the ops between them. Activations are bf16 tensors between ops; norms, rope,
// the activation and softmax run in fp32.
//
// One image per call: its gh x gw patches are rows 0 .. N - 1 in row-major patch order, row i at patch
// (i / gw, i % gw), and every row attends to every row.
//
// Core-layer contract: raw device pointers, shapes and an in-order sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer::pixtral {

constexpr int kHidden = 2048, kHeads = 16, kHeadDim = 128, kInter = 6144, kDepth = 30;
constexpr int kOut = 3072;         // text model width (adapter output)
constexpr int kMergeIn = 4 * kHidden;
constexpr int kRopePairs = kHeadDim / 2;
constexpr int kMaxSide = 110;      // patches per side at the largest image (1540 / 14)

// out = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w) per row of kHidden (vLLM RMSNorm.forward_native:
// normalize in fp32, round, multiply by the bf16 weight). out may alias x.
sycl::event rmsnorm(sycl::queue& q, const uint16_t* x, int M, const uint16_t* w, float eps, uint16_t* out);

// The host table of rope_split: [kMaxSide][kRopePairs] cos, then the same of sin (fp32). Pair p < 32
// rotates by pos * f[2p], pair p >= 32 by pos * f[2(p - 32) + 1], f[i] = 1 / 10000^(2i / 128) in fp32
// (precompute_freqs_cis_2d); rows use the patch row as pos for p < 32 and the patch column for p >= 32.
void rope_table(float theta, float* tab);

// Heads h0 .. h0 + G - 1 of one image. qkv [N][3 * G * 128] bf16: q of the G heads, then their k, then
// their v. Writes q and k rotated (interleaved pairs (2p, 2p + 1) as complex numbers, fp32, rounded)
// and v as they are, head-major: qh / kh / vh [G][ld][128], ld >= N, ld % 16 == 0. tab: rope_table on
// the device.
sycl::event rope_split(sycl::queue& q, const uint16_t* qkv, int N, int gw, int G, const float* tab, uint16_t* qh,
                       uint16_t* kh, uint16_t* vh, int ld);

// a[m][j] = bf16(silu(g[m][j]) * u[m][j]) in fp32, j < n; rows of ld elements. a may alias g or u.
sycl::event silu_mul(sycl::queue& q, const uint16_t* g, const uint16_t* u, int M, int n, int ld, uint16_t* a);

// 2 x 2 patch merge of an image of gh x gw patches (both even): out [(gh / 2) * (gw / 2)][kMergeIn],
// row (bi, bj) row-major, element d * 4 + 2 * i + j = x[(2 bi + i) * gw + 2 bj + j][d] (F.unfold order).
sycl::event merge(sycl::queue& q, const uint16_t* x, int gh, int gw, uint16_t* out);

// Bidirectional attention of heads 0 .. G - 1 of qh / kh / vh (rope_split layout), scale 128^-0.5,
// fp32 online softmax, probabilities rounded to bf16 for P V. Row i of head h goes to
// out[i * ldo + (col0 + h) * 128 ..] as bf16. Pointers 64-byte aligned. In libcrocinfer_vision_attn
// (large register file).
sycl::event attention(sycl::queue& q, const uint16_t* qh, const uint16_t* kh, const uint16_t* vh, int N, int ld,
                      int G, uint16_t* out, int ldo, int col0);

}  // namespace crocinfer::pixtral

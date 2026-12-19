// SPDX-License-Identifier: Apache-2.0
// Kernels of the Qwen4 vision tower (Qwen4ExpVisionModel): LayerNorm with bias, the interpolated
// learned position embedding, the axial 2D rope tables, rope + head split, and a non-causal DPAS
// attention for head_dim 72 restricted to each image. The projections run on gemm::run (bias and GELU
// epilogues). Numerics follow HF in bf16: activations are bf16 tensors between ops, reductions,
// softmax and rope run in fp32.
//
// Patch order: every image (frame) is a contiguous segment of rows in 2x2 merge-block order, as the
// HF image processor emits them: row r of a segment of grid (h, w) is
//   block = r / 4, in_row = (r / 2) % 2, in_col = r % 2,
//   patch row = 2 * (block / (w / 2)) + in_row, patch col = 2 * (block % (w / 2)) + in_col.
//
// Core-layer contract: raw device pointers, shapes and an in-order sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer::vision {

constexpr int kHidden = 1152, kHeads = 16, kHeadDim = 72, kInter = 4304, kDepth = 27;
constexpr int kPatchIn = 1536;  // 3 channels x 2 frames x 16 x 16
constexpr int kOutHidden = 2048, kMergeIn = 4 * kHidden;
constexpr int kPosSide = 48;    // learned position table: 48 x 48 rows of kHidden
constexpr int kRopeFreqs = 18;  // per axis: head_dim / 4

// One attention segment (an image, or one frame of a video): rows start .. start + h * w - 1.
struct Segment {
  int start, h, w, pad;
};
// One attention work-group: kAttnQueriesPerWg queries of one segment (all 16 heads run it).
struct AttnWg {
  int start, len, q0, pad;
};
constexpr int kAttnQueriesPerWg = 256;

// out[m] = bf16(LayerNorm(x[m]) * gamma + beta) over kHidden columns (eps as given, fp32 statistics).
// x / out rows of kHidden bf16 (16-byte aligned); out may not alias x.
sycl::event layernorm(sycl::queue& q, const uint16_t* x, int M, const uint16_t* gamma, const uint16_t* beta,
                      float eps, uint16_t* out);

// out[N][kHidden] = bf16(sum over the 4 bilinear taps (align_corners) of table[tap] * weight) for every
// row of the segments (segs: device array of nseg, starts ascending, covering 0 .. N - 1).
sycl::event pos_embed(sycl::queue& q, const Segment* segs, int nseg, int N, const uint16_t* table,
                      uint16_t* out);

// cos / sin [N][36] fp32 of the axial rope: element f < 18 is the row position times inv_freq[f],
// f >= 18 the column position times inv_freq[f - 18] (the second half of head_dim repeats them).
// tab_cos / tab_sin: [max_pos][18] fp32 tables of cos / sin(pos * inv_freq[f]) made on the host.
sycl::event rope_table(sycl::queue& q, const Segment* segs, int nseg, int N, const float* tab_cos,
                       const float* tab_sin, int max_pos, float* cos, float* sin);

// qkv [N][3 * kHidden] (q | k | v, each 16 heads x 72) -> rope applied in fp32 to q and k, rounded:
//   qh, kh [16][ld][72] (head-major rows), vt [16][72][ld] (v transposed per head). ld >= N, ld % 64 == 0.
sycl::event rope_split(sycl::queue& q, const uint16_t* qkv, int N, const float* cos, const float* sin,
                       uint16_t* qh, uint16_t* kh, uint16_t* vt, int ld);

// Bidirectional attention of every segment's rows to the keys of the same segment, scale 72^-0.5,
// softmax in fp32, probabilities rounded to bf16 for P V (as the CPU flash kernel), out [N][kHidden]
// bf16 (head h at columns h * 72). wgs: device array of n_wgs work-group descriptors (make_attn_wgs).
// Buffers from rope_split; qh / kh / vt 64-byte aligned.
sycl::event attention(sycl::queue& q, const AttnWg* wgs, int n_wgs, const uint16_t* qh, const uint16_t* kh,
                      const uint16_t* vt, int ld, uint16_t* out);

// Host helper: the attention work-groups of the segments (ceil(len / 256) per segment), written to
// out (capacity cap); returns the count, or -1 when cap is too small.
int make_attn_wgs(const Segment* segs, int nseg, AttnWg* out, int cap);

}  // namespace crocinfer::vision

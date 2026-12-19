// SPDX-License-Identifier: Apache-2.0
// Qwen4 vision tower (HF Qwen4ExpVisionModel) on one card: bf16 patch rows in, merged image features
// out, for one or several images per call (each image is its own attention segment).
//
//   x = patch_embed(patches) + bilinear(pos_embed)                      [N, 1152]
//   27 x { x += proj(attn(rope(qkv(LN1(x))))); x += fc2(gelu_tanh(fc1(LN2(x)))) }
//   merged = fc2(gelu(fc1(LN(x) viewed as [N / 4, 4608])))              [N / 4, 2048]
//
// The weights (0.89 GB, BF16) are read from the checkpoint's safetensors (model.visual.*) and stored
// as [K][N] for gemm::run. The workspace is sized at construction for max_patches rows (~20 KB per
// row); encode() allocates nothing. Every image of a run may run on any card: construct one instance
// per card (each owns its weights and workspace).
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "crocinfer/vision.h"

namespace crocinfer::model {

class Qwen4Vision {
 public:
  // q: an in-order queue of the card that will run encode(). model_dir holds config.json and the
  // safetensors shards (model.safetensors.index.json). max_patches: the largest sum of t * h * w per call.
  Qwen4Vision(sycl::queue& q, const std::string& model_dir, int max_patches, int max_segments = 256);
  ~Qwen4Vision();
  Qwen4Vision(const Qwen4Vision&) = delete;
  Qwen4Vision& operator=(const Qwen4Vision&) = delete;

  // Rows of merged features for the given grids: sum of t * h * w / 4.
  static int64_t merged_rows(const std::vector<std::array<int, 3>>& grid_thw);
  // "" when encode() can run these grids (h, w even, t >= 1, total within max_patches, ...), else why not.
  std::string check(const std::vector<std::array<int, 3>>& grid_thw) const;

  // patches: device [sum t*h*w][1536] bf16 in HF order (64-byte aligned); out: device
  // [merged_rows][2048] bf16 (16-byte aligned). Frames of a video (t > 1) attend within themselves.
  // Asynchronous on q (in order); throws when check() fails. Returns the last kernel's event.
  sycl::event encode(sycl::queue& q, const uint16_t* patches, const std::vector<std::array<int, 3>>& grid_thw,
                     uint16_t* out);

  // Checks: device copies of intermediate [N][1152] bf16 tensors during the next encode() calls:
  // "embed" (input of block 0), "bNN" (output of block NN), "merger.norm". Cleared by passing {}.
  void set_taps(std::vector<std::pair<std::string, uint16_t*>> taps) { taps_ = std::move(taps); }
  // Optional timing of encode (the queue needs enable_profiling; encode then waits for its end): device
  // time of the attention, of every stage kind, and from the first kernel's start to the last's end.
  struct Timing {
    double attention_ms = 0, total_ms = 0;
    std::vector<std::pair<std::string, double>> stages;  // device ms per stage kind, summed over blocks
  };
  void set_timing(Timing* t) { timing_ = t; }

  int max_patches() const { return max_n_; }
  size_t weight_bytes() const { return w_bytes_; }
  size_t workspace_bytes() const { return ws_bytes_; }

 private:
  struct Block {
    const uint16_t *n1w, *n1b, *qkv_w, *qkv_b, *proj_w, *proj_b, *n2w, *n2b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  };
  void tap(sycl::queue& q, const std::string& name, const uint16_t* src, int rows);

  sycl::queue& q_;
  int max_n_, max_seg_, max_wgs_, ld_, max_pos_;
  uint8_t* wmem_ = nullptr;
  size_t w_bytes_ = 0;
  const uint16_t *pe_w_ = nullptr, *pe_b_ = nullptr, *pos_ = nullptr;
  const uint16_t *mn_w_ = nullptr, *mn_b_ = nullptr, *m1_w_ = nullptr, *m1_b_ = nullptr, *m2_w_ = nullptr,
                 *m2_b_ = nullptr;
  std::vector<Block> blocks_;

  uint8_t* ws_ = nullptr;
  size_t ws_bytes_ = 0;
  uint16_t *x_ = nullptr, *h_ = nullptr, *big_ = nullptr, *qkv_ = nullptr, *qh_ = nullptr, *kh_ = nullptr,
           *vt_ = nullptr;
  float *cos_ = nullptr, *sin_ = nullptr, *tab_cos_ = nullptr, *tab_sin_ = nullptr;
  uint8_t* gemm_ws_ = nullptr;
  size_t gemm_ws_bytes_ = 0;
  vision::Segment* segs_dev_ = nullptr;
  vision::AttnWg* wgs_dev_ = nullptr;
  uint8_t* staging_ = nullptr;  // host USM: segments then work-groups
  sycl::event staged_;          // last copy out of staging_

  std::vector<std::pair<std::string, uint16_t*>> taps_;
  Timing* timing_ = nullptr;
};

}  // namespace crocinfer::model
